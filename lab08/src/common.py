import argparse
import copy
import csv
import os
import platform
import random
import time
import warnings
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
from torch.utils.data import DataLoader, Subset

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


def export_dir():
    path = LAB_DIR / "exported"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_config(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    with open(SRC_DIR / "config.yaml", "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if args.quick:
        cfg["latency"]["single_repeats"] = 10
        cfg["latency"]["batch_repeats"] = 5
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def set_backend(cfg):
    supported = torch.backends.quantized.supported_engines
    wanted = cfg.get("backend", "auto")
    if wanted == "auto":
        machine = platform.machine().lower()
        wanted = "qnnpack" if machine in ("arm64", "aarch64") else "fbgemm"
    if wanted not in supported:
        wanted = next(e for e in ("fbgemm", "x86", "qnnpack") if e in supported)
    torch.backends.quantized.engine = wanted
    return wanted


def build_data(cfg):
    d = cfg["data"]
    root = str(lab_path(d["root"]))
    transform = T.Compose([T.ToTensor(), T.Normalize(FMNIST_MEAN, FMNIST_STD)])
    full_train = torchvision.datasets.FashionMNIST(root=root, train=True, download=True, transform=transform)
    test = torchvision.datasets.FashionMNIST(root=root, train=False, download=True, transform=transform)
    generator = torch.Generator().manual_seed(cfg["seed"])
    indices = torch.randperm(len(full_train), generator=generator).tolist()
    train_idx = indices[: len(full_train) - d["val_size"]]
    train_set = Subset(full_train, train_idx)
    test_loader = DataLoader(test, batch_size=d["batch_size"], shuffle=False)
    return train_set, test_loader


def calibration_loader(train_set, cfg):
    c = cfg["calibration"]
    generator = torch.Generator().manual_seed(cfg["seed"])
    picks = torch.randperm(len(train_set), generator=generator)[: c["images"]].tolist()
    return DataLoader(Subset(train_set, picks), batch_size=c["batch_size"], shuffle=False)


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


def load_lab7_model(cfg, key):
    path = lab_path(cfg["models"]["dir"]) / f"{cfg['models'][key]}.pt"
    data = torch.load(path, map_location="cpu")
    model = ConvNet(**data["arch"])
    model.load_state_dict(data["state_dict"])
    return model.eval()


def dynamic_quantize(model):
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


@torch.no_grad()
def static_quantize(model, calib_loader, backend):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    float_model = copy.deepcopy(model).eval()
    example = (torch.randn(1, 1, 28, 28),)
    prepared = prepare_fx(float_model, get_default_qconfig_mapping(backend), example)
    for x, _ in calib_loader:
        prepared(x)
    return convert_fx(prepared)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = 0
    seen = 0
    for x, y in loader:
        correct += (model(x).argmax(1) == y).sum().item()
        seen += y.size(0)
    return correct / seen


def median_ms(fn, repeats, warmup):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


@torch.inference_mode()
def torch_latency(model, cfg):
    lat = cfg["latency"]
    model.eval()
    x1 = torch.randn(1, 1, 28, 28)
    xb = torch.randn(lat["batch_size"], 1, 28, 28)
    return {
        "latency_b1_ms": median_ms(lambda: model(x1), lat["single_repeats"], lat["warmup"]),
        "latency_b128_ms": median_ms(lambda: model(xb), lat["batch_repeats"], lat["warmup"]),
    }


def state_dict_kb(model, name):
    folder = export_dir() / "size_check"
    folder.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() else "_" for ch in name)
    path = folder / f"{safe}.pt"
    torch.save(model.state_dict(), path)
    return path.stat().st_size / 1024


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def describe(model, name, loader, cfg):
    row = {"variant": name, "test_acc": evaluate(model, loader), "size_kb": state_dict_kb(model, name)}
    row.update(torch_latency(model, cfg))
    return row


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
