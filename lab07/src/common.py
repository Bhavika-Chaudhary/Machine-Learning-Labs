import argparse
import copy
import csv
import gzip
import os
import random
import time
import warnings
from pathlib import Path

os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")
warnings.filterwarnings("ignore", category=FutureWarning)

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


def models_dir():
    path = LAB_DIR / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(quick=False):
    with open(SRC_DIR / "config.yaml", "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if quick:
        cfg["data"]["train_subset"] = 2048
        cfg["data"]["val_size"] = 1024
        cfg["baseline"]["epochs"] = 1
        cfg["student"]["epochs"] = 1
        cfg["pruning"]["finetune_epochs"] = 1
        cfg["latency"]["single_repeats"] = 10
        cfg["latency"]["batch_repeats"] = 5
        cfg["energy"]["inference_passes"] = 1
    return cfg


def get_config(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    return load_config(args.quick)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(cfg):
    d = cfg["data"]
    root = str(lab_path(d["root"]))
    transform = T.Compose([T.ToTensor(), T.Normalize(FMNIST_MEAN, FMNIST_STD)])

    full_train = torchvision.datasets.FashionMNIST(root=root, train=True, download=True, transform=transform)
    test = torchvision.datasets.FashionMNIST(root=root, train=False, download=True, transform=transform)

    generator = torch.Generator().manual_seed(cfg["seed"])
    indices = torch.randperm(len(full_train), generator=generator).tolist()
    train_size = len(full_train) - d["val_size"]
    train_idx, val_idx = indices[:train_size], indices[train_size:]
    if d.get("train_subset"):
        train_idx = train_idx[: d["train_subset"]]

    loader_gen = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(Subset(full_train, train_idx), batch_size=d["batch_size"], shuffle=True,
                              generator=loader_gen, num_workers=d["num_workers"])
    val_loader = DataLoader(Subset(full_train, val_idx), batch_size=512, shuffle=False,
                            num_workers=d["num_workers"])
    test_loader = DataLoader(test, batch_size=512, shuffle=False, num_workers=d["num_workers"])
    return train_loader, val_loader, test_loader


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

    def arch(self):
        return {"channels": self.channels, "hidden": self.hidden, "dropout": self.dropout_p}


def build_baseline(cfg):
    b = cfg["baseline"]
    return ConvNet(b["channels"], b["hidden"], b["dropout"])


def build_student(cfg):
    s = cfg["student"]
    return ConvNet(s["channels"], s["hidden"], s["dropout"])


def conv_layers(model):
    return [m for m in model.features if isinstance(m, nn.Conv2d)]


def prunable_layers(model):
    return [(name, m) for name, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def save_model(model, path):
    torch.save({"arch": model.arch(), "state_dict": model.state_dict()}, path)


def load_model(path):
    data = torch.load(path, map_location="cpu")
    model = ConvNet(**data["arch"])
    model.load_state_dict(data["state_dict"])
    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_nonzero(model):
    return int(sum((p != 0).sum().item() for p in model.parameters()))


def weight_sparsity(model):
    total = 0
    zeros = 0
    for _, m in prunable_layers(model):
        total += m.weight.numel()
        zeros += (m.weight == 0).sum().item()
    return zeros / total


def layer_sparsity(model):
    return {name: (m.weight == 0).float().mean().item() for name, m in prunable_layers(model)}


def magnitude_masks(model, sparsity, mode):
    layers = prunable_layers(model)
    if sparsity <= 0:
        return {name: torch.ones_like(m.weight) for name, m in layers}
    masks = {}
    if mode == "global":
        all_abs = torch.cat([m.weight.detach().abs().flatten() for _, m in layers])
        k = max(1, int(sparsity * all_abs.numel()))
        threshold = torch.kthvalue(all_abs, k).values
        for name, m in layers:
            masks[name] = (m.weight.detach().abs() > threshold).float()
    elif mode == "layer":
        for name, m in layers:
            w = m.weight.detach().abs().flatten()
            k = max(1, int(sparsity * w.numel()))
            threshold = torch.kthvalue(w, k).values
            masks[name] = (m.weight.detach().abs() > threshold).float()
    else:
        raise ValueError(f"Unknown pruning mode: {mode}")
    return masks


@torch.no_grad()
def apply_masks(model, masks):
    for name, m in prunable_layers(model):
        m.weight.mul_(masks[name])


@torch.no_grad()
def prune_filters(model, fraction):
    convs = conv_layers(model)
    keep = []
    for conv in convs:
        n_keep = max(1, int(round(conv.out_channels * (1 - fraction))))
        norms = conv.weight.flatten(1).norm(p=2, dim=1)
        idx = torch.argsort(norms, descending=True)[:n_keep]
        keep.append(torch.sort(idx).values)

    new = ConvNet([len(k) for k in keep], model.hidden, model.dropout_p)
    prev = torch.arange(1)
    for old, nw, idx in zip(convs, conv_layers(new), keep):
        nw.weight.copy_(old.weight[idx][:, prev])
        nw.bias.copy_(old.bias[idx])
        prev = idx

    cols = (keep[-1].unsqueeze(1) * 49 + torch.arange(49).unsqueeze(0)).flatten()
    new.fc1.weight.copy_(model.fc1.weight[:, cols])
    new.fc1.bias.copy_(model.fc1.bias)
    new.fc2.weight.copy_(model.fc2.weight)
    new.fc2.bias.copy_(model.fc2.bias)
    return new


def distillation_loss(student_logits, teacher_logits, labels, temperature, alpha):
    ce = F.cross_entropy(student_logits, labels)
    kl = F.kl_div(F.log_softmax(student_logits / temperature, dim=1),
                  F.softmax(teacher_logits / temperature, dim=1),
                  reduction="batchmean")
    return alpha * ce + (1 - alpha) * temperature ** 2 * kl


def train_epoch(model, loader, optimizer, masks=None, teacher=None, temperature=4.0, alpha=0.5):
    model.train()
    loss_sum = 0.0
    correct = 0
    seen = 0
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        if teacher is None:
            loss = F.cross_entropy(logits, y)
        else:
            with torch.no_grad():
                teacher_logits = teacher(x)
            loss = distillation_loss(logits, teacher_logits, y, temperature, alpha)
        loss.backward()
        optimizer.step()
        if masks is not None:
            apply_masks(model, masks)
        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        seen += y.size(0)
    return loss_sum / seen, correct / seen


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    loss_sum = 0.0
    correct = 0
    seen = 0
    for x, y in loader:
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        seen += y.size(0)
    return loss_sum / seen, correct / seen


def fit(model, train_loader, val_loader, epochs, lr, masks=None, teacher=None,
        temperature=4.0, alpha=0.5, label=""):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if teacher is not None:
        teacher.eval()
    history = []
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, masks, teacher, temperature, alpha)
        elapsed = time.perf_counter() - start
        val_loss, val_acc = evaluate(model, val_loader)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "epoch_time_s": elapsed})
        print(f"{label} epoch {epoch}/{epochs} | loss {train_loss:.4f} | val acc {val_acc:.4f} | {elapsed:.1f}s")
    return history


class EnergyMeter:
    def __init__(self, cfg):
        self.country = cfg["energy"]["country"]
        self.watts = cfg["energy"]["fallback_cpu_watts"]
        self.tracker = None
        self.wh = 0.0
        self.seconds = 0.0
        self.method = ""

    def __enter__(self):
        try:
            from codecarbon import OfflineEmissionsTracker
            self.tracker = OfflineEmissionsTracker(country_iso_code=self.country, save_to_file=False,
                                                   log_level="error", measure_power_secs=1)
            self.tracker.start()
        except Exception:
            self.tracker = None
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start
        kwh = None
        if self.tracker is not None:
            try:
                self.tracker.stop()
                kwh = float(self.tracker.final_emissions_data.energy_consumed)
            except Exception:
                kwh = None
        if kwh is not None and kwh > 0:
            self.wh = kwh * 1000
            self.method = "codecarbon"
        else:
            self.wh = self.watts * self.seconds / 3600
            self.method = f"estimate ({self.watts} W x time)"
        return False


@torch.inference_mode()
def latency_ms(model, batch_size, repeats, warmup):
    model.eval()
    x = torch.randn(batch_size, 1, 28, 28)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def measure_latency(model, cfg):
    lat = cfg["latency"]
    return {
        "latency_b1_ms": latency_ms(model, 1, lat["single_repeats"], lat["warmup"]),
        "latency_b128_ms": latency_ms(model, lat["batch_size"], lat["batch_repeats"], lat["warmup"]),
    }


def disk_sizes(model, name):
    folder = models_dir() / "size_check"
    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    dense_path = folder / f"{name}_dense.pt"
    torch.save(state, dense_path)
    dense = dense_path.stat().st_size

    sparse_state = {k: (v.to_sparse() if v.dim() > 1 else v) for k, v in state.items()}
    sparse_path = folder / f"{name}_sparse_coo.pt"
    torch.save(sparse_state, sparse_path)
    sparse = sparse_path.stat().st_size

    zipped = len(gzip.compress(dense_path.read_bytes()))
    return {"size_dense_kb": dense / 1024, "size_sparse_coo_kb": sparse / 1024, "size_gzip_kb": zipped / 1024}


def count_macs(model):
    totals = {"dense": 0.0, "effective": 0.0}

    def hook(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            kh, kw = module.kernel_size
            macs = output.numel() * (module.in_channels // module.groups) * kh * kw
        else:
            macs = module.in_features * module.out_features
        density = (module.weight != 0).float().mean().item()
        totals["dense"] += macs
        totals["effective"] += macs * density

    handles = [m.register_forward_hook(hook) for _, m in prunable_layers(model)]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 1, 28, 28))
    for h in handles:
        h.remove()
    return {"macs_dense": int(totals["dense"]), "macs_effective": int(totals["effective"])}


def write_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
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


def clone(model):
    return copy.deepcopy(model)
