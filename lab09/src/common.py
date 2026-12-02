import argparse
import csv
import json
import os
import platform
import random
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import yaml

SRC_DIR = Path(__file__).resolve().parent
LAB_DIR = SRC_DIR.parent
FMNIST_MEAN = (0.2860,)
FMNIST_STD = (0.3530,)


def lab_path(path):
    path = Path(path)
    return path if path.is_absolute() else (LAB_DIR / path).resolve()


def results_dir(name):
    path = LAB_DIR / "results" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_config(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    with open(SRC_DIR / "config.yaml", "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if args.quick:
        cfg["protocol"]["repetitions"] = 20
        cfg["comparison"]["rounds"] = 2
        cfg["energy"]["inference_passes"] = 1
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ConvNet(nn.Module):
    def __init__(self, channels, hidden, dropout=0.0, num_classes=10):
        super().__init__()
        self.channels = [int(c) for c in channels]
        self.hidden = int(hidden)
        self.dropout_p = float(dropout)
        layers = []
        c_in = 1
        for i, c in enumerate(self.channels):
            layers.append(nn.Conv2d(c_in, c, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            if i < 2:
                layers.append(nn.MaxPool2d(2))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.fc1 = nn.Linear(c_in * 7 * 7, self.hidden)
        self.drop = nn.Dropout(self.dropout_p)
        self.fc2 = nn.Linear(self.hidden, num_classes)

    def forward(self, x):
        x = self.features(x).flatten(1)
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)


def load_model(cfg):
    data = torch.load(lab_path(cfg["model"]["path"]), map_location="cpu")
    model = ConvNet(**data["arch"])
    model.load_state_dict(data["state_dict"])
    return model.eval(), data["arch"]


def fresh_model(cfg):
    data = torch.load(lab_path(cfg["model"]["path"]), map_location="cpu")
    return ConvNet(**data["arch"])


def fmnist_transform():
    transform = T.Compose([T.ToTensor(), T.Normalize(FMNIST_MEAN, FMNIST_STD)])
    return transform


def load_test(cfg):
    root = str(lab_path(cfg["data"]["root"]))
    return torchvision.datasets.FashionMNIST(root=root, train=False, download=True, transform=fmnist_transform())


def load_train(cfg):
    root = str(lab_path(cfg["data"]["root"]))
    return torchvision.datasets.FashionMNIST(root=root, train=True, download=True, transform=fmnist_transform())


def test_images(cfg, n):
    test = load_test(cfg)
    generator = torch.Generator().manual_seed(cfg["seed"])
    idx = torch.randperm(len(test), generator=generator)[:n].tolist()
    return torch.stack([test[i][0] for i in idx])


def cpu_name():
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            import subprocess
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def environment():
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
    }
    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
        freq = psutil.cpu_freq()
        if freq:
            info["cpu_freq_mhz_now"] = round(freq.current)
            info["cpu_freq_mhz_max"] = round(freq.max)
        battery = psutil.sensors_battery()
        info["plugged_in"] = None if battery is None else bool(battery.power_plugged)
        info["battery_percent"] = None if battery is None else battery.percent
        info["cpu_load_percent_before"] = psutil.cpu_percent(interval=1.0)
        info["processes_running"] = len(psutil.pids())
    except ImportError:
        pass
    return info


def save_environment(out):
    info = environment()
    (out / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if info.get("plugged_in") is False:
        print("WARNING: laptop is on battery. The protocol says to plug it in.")
    if (info.get("cpu_load_percent_before") or 0) > 20:
        print(f"WARNING: CPU already {info['cpu_load_percent_before']}% busy. Close other apps.")
    return info


def time_calls(fn, warmup, repetitions, keep_warmup=False):
    times = []
    for i in range(warmup + repetitions):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return times if keep_warmup else times[warmup:]


def stats(times_ms):
    a = np.asarray(times_ms)
    return {
        "n": int(a.size),
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min_ms": float(a.min()),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
    }


def write_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        if value != 0 and abs(value) < 0.001:
            return f"{value:.3e}"
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"
    return str(value)


def markdown_table(rows, columns=None):
    if not rows:
        return "(no rows)\n"
    columns = columns or list(rows[0].keys())
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(c)) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def environment_markdown(info):
    return "Environment: " + ", ".join(f"{k} = {v}" for k, v in info.items()) + "\n\n"
