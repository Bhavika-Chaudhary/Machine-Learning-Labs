import argparse
import copy
import csv
import os
import random
import time
from pathlib import Path

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import yaml
import mlflow

from torch.optim.lr_scheduler import (
    StepLR,
    CosineAnnealingLR,
    ReduceLROnPlateau
)
from torch.profiler import record_function
from torch.utils.data import DataLoader, Subset

from models import build_model


SRC_DIR = Path(__file__).resolve().parent
LAB_DIR = SRC_DIR.parent
REPO_ROOT = LAB_DIR.parent

PHASES = (
    "data_loading",
    "forward",
    "backward",
    "optimizer_step"
)

FMNIST_MEAN = (0.2860,)
FMNIST_STD = (0.3530,)


def lab_path(path):
    path = Path(path)
    return path if path.is_absolute() else (LAB_DIR / path).resolve()


def parse_value(value):
    result = yaml.safe_load(value)

    if isinstance(result, str):
        try:
            result = float(result)
        except ValueError:
            pass

    return result


def set_by_path(cfg, dotted_key, value):
    parts = dotted_key.split(".")
    node = cfg

    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            raise KeyError(f"Unknown configuration section: {part}")
        node = node[part]

    if parts[-1] not in node:
        raise KeyError(f"Unknown configuration key: {dotted_key}")

    node[parts[-1]] = value


def load_config(path=SRC_DIR / "config.yaml", overrides=None, quick=False):
    with open(path, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    if quick:
        cfg["data"]["train_subset"] = 2048
        cfg["data"]["val_size"] = 1024
        cfg["train"]["epochs"] = 2
        cfg["studies"]["workers_epochs"] = 2
        cfg["studies"]["batch_epochs"] = 2
        cfg["studies"]["sched_epochs"] = 2
        cfg["studies"]["accum_epochs"] = 2
        cfg["studies"]["resume_total_epochs"] = 3
        cfg["studies"]["warmup_steps"] = 2

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Invalid override: {item}")

        key, value = item.split("=", 1)
        set_by_path(cfg, key.strip(), parse_value(value.strip()))

    return cfg


def get_parser(description):
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument(
        "--config",
        default=str(SRC_DIR / "config.yaml")
    )

    parser.add_argument(
        "--set",
        nargs="*",
        default=[]
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    return parser


def config_from_args(args):
    return load_config(args.config, args.set, args.quick)


def flatten(data, prefix=""):
    result = {}

    for key, value in data.items():
        name = f"{prefix}{key}"

        if isinstance(value, dict):
            result.update(flatten(value, name + "."))
        else:
            result[name] = value

    return result


def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def cuda_works():
    if not torch.cuda.is_available():
        return False

    try:
        x = torch.ones(8, 1, 4, 4, device="cuda")
        w = torch.ones(2, 1, 3, 3, device="cuda")
        F.conv2d(x, w).sum().item()
        return True

    except RuntimeError as error:
        print(f"CUDA unavailable for this PyTorch build: {error}")
        return False


def get_device(name="auto"):
    if name == "auto":
        if cuda_works():
            return torch.device("cuda")

        if (
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")

        return torch.device("cpu")

    return torch.device(name)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()

    elif device.type == "mps":
        torch.mps.synchronize()


def capture_rng(loader_gen):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "loader": loader_gen.get_state()
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng(state, loader_gen):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    loader_gen.set_state(state["loader"])

    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def build_datasets(cfg):
    data_cfg = cfg["data"]
    root = str(lab_path(data_cfg["root"]))

    eval_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(FMNIST_MEAN, FMNIST_STD)
    ])

    if data_cfg.get("augment", False):
        train_transform = T.Compose([
            T.RandomCrop(28, padding=2),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(FMNIST_MEAN, FMNIST_STD)
        ])
    else:
        train_transform = eval_transform

    dataset = torchvision.datasets.FashionMNIST

    train_aug = dataset(
        root=root,
        train=True,
        download=True,
        transform=train_transform
    )

    train_clean = dataset(
        root=root,
        train=True,
        download=True,
        transform=eval_transform
    )

    test = dataset(
        root=root,
        train=False,
        download=True,
        transform=eval_transform
    )

    generator = torch.Generator().manual_seed(
        data_cfg.get("split_seed", 42)
    )

    indices = torch.randperm(
        len(train_aug),
        generator=generator
    ).tolist()

    train_size = len(train_aug) - data_cfg["val_size"]

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    if data_cfg.get("train_subset"):
        train_indices = train_indices[:data_cfg["train_subset"]]

    return (
        Subset(train_aug, train_indices),
        Subset(train_clean, val_indices),
        test
    )


def build_loaders(cfg, device):
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]

    train_ds, val_ds, test_ds = build_datasets(cfg)

    workers = int(data_cfg["num_workers"])
    pin = data_cfg.get("pin_memory", True) and device.type == "cuda"

    loader_gen = torch.Generator()
    loader_gen.manual_seed(cfg["seed"])

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        generator=loader_gen,
        num_workers=workers,
        pin_memory=pin,
        worker_init_fn=seed_worker,
        persistent_workers=(
            workers > 0
            and data_cfg.get("persistent_workers", False)
        )
    )

    eval_workers = min(workers, 2)

    eval_options = {
        "batch_size": max(256, train_cfg["batch_size"]),
        "shuffle": False,
        "num_workers": eval_workers,
        "pin_memory": pin,
        "worker_init_fn": seed_worker
    }

    val_loader = DataLoader(val_ds, **eval_options)
    test_loader = DataLoader(test_ds, **eval_options)

    return train_loader, val_loader, test_loader, loader_gen


def build_optimizer(model, train_cfg):
    name = train_cfg["optimizer"].lower()

    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=train_cfg["lr"],
            momentum=train_cfg["momentum"],
            weight_decay=train_cfg["weight_decay"]
        )

    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=train_cfg["lr"],
            weight_decay=train_cfg.get("adam_weight_decay", 0.0)
        )

    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(optimizer, train_cfg):
    name = train_cfg.get("scheduler", "none").lower()

    if name == "none":
        return None

    if name == "step":
        return StepLR(
            optimizer,
            step_size=train_cfg["step_size"],
            gamma=train_cfg["gamma"]
        )

    if name == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max=train_cfg["epochs"]
        )

    if name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=train_cfg["plateau_factor"],
            patience=train_cfg["plateau_patience"]
        )

    raise ValueError(f"Unknown scheduler: {name}")


def scheduler_step(scheduler, val_acc):
    if scheduler is None:
        return

    if isinstance(scheduler, ReduceLROnPlateau):
        scheduler.step(val_acc)
    else:
        scheduler.step()


def build_everything(cfg):
    set_seed(cfg["seed"], cfg.get("deterministic", True))

    device = get_device(cfg.get("device", "auto"))

    train_loader, val_loader, test_loader, loader_gen = (
        build_loaders(cfg, device)
    )

    model = build_model(cfg["model"]).to(device)
    optimizer = build_optimizer(model, cfg["train"])
    scheduler = build_scheduler(optimizer, cfg["train"])

    return {
        "device": device,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "loader_gen": loader_gen,
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler
    }


class PeakMemory:
    def __init__(self, device):
        self.device = device

        try:
            import psutil
            self.process = psutil.Process()
        except ImportError:
            self.process = None

        self.reset()

    @property
    def kind(self):
        if self.device.type == "cuda":
            return "GPU max_memory_allocated"

        return "process RSS (RAM)"

    def rss(self):
        if self.process is None:
            return 0

        return self.process.memory_info().rss

    def reset(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

        self.cpu_peak = self.rss()

    def update(self):
        if self.device.type != "cuda":
            self.cpu_peak = max(self.cpu_peak, self.rss())

    def peak_mb(self):
        if self.device.type == "cuda":
            return (
                torch.cuda.max_memory_allocated(self.device)
                / (1024 ** 2)
            )

        return self.cpu_peak / (1024 ** 2)


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    accum_steps=1,
    max_steps=None,
    memory=None,
    profiler=None
):
    model.train()

    times = dict.fromkeys(PHASES, 0.0)

    n_batches = len(loader)

    if max_steps is not None:
        n_batches = min(n_batches, max_steps)

    loss_sum = 0.0
    correct = 0
    seen = 0
    opt_steps = 0

    optimizer.zero_grad(set_to_none=True)

    sync(device)
    start = time.perf_counter()

    batches = iter(loader)

    for i in range(n_batches):
        t0 = time.perf_counter()

        with record_function("data_loading"):
            x, y = next(batches)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            sync(device)

        t1 = time.perf_counter()

        group_start = (i // accum_steps) * accum_steps
        group_end = min(group_start + accum_steps, n_batches)

        group_samples = min(
            accum_steps * loader.batch_size,
            len(loader.dataset) - group_start * loader.batch_size
        )

        with record_function("forward"):
            logits = model(x)
            raw_loss = F.cross_entropy(
                logits,
                y,
                reduction="sum"
            )
            loss = raw_loss / group_samples
            sync(device)

        t2 = time.perf_counter()

        with record_function("backward"):
            loss.backward()
            sync(device)

        t3 = time.perf_counter()

        if (i + 1) % accum_steps == 0 or (i + 1) == n_batches:
            with record_function("optimizer_step"):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                sync(device)

            opt_steps += 1

        t4 = time.perf_counter()

        times["data_loading"] += t1 - t0
        times["forward"] += t2 - t1
        times["backward"] += t3 - t2
        times["optimizer_step"] += t4 - t3

        bs = y.size(0)

        loss_sum += raw_loss.item()
        correct += (logits.argmax(1) == y).sum().item()
        seen += bs

        if memory is not None and i % 20 == 0:
            memory.update()

        if profiler is not None:
            profiler.step()

    del batches

    sync(device)
    elapsed = time.perf_counter() - start

    result = {
        "loss": loss_sum / seen,
        "acc": correct / seen,
        "samples": seen,
        "time": elapsed,
        "throughput": seen / elapsed,
        "opt_steps": opt_steps
    }

    for phase in PHASES:
        result[f"time_{phase}"] = times[phase]

    return result


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    loss_sum = 0.0
    correct = 0
    seen = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)

        loss_sum += F.cross_entropy(
            logits,
            y,
            reduction="sum"
        ).item()

        correct += (logits.argmax(1) == y).sum().item()
        seen += y.size(0)

    return {
        "loss": loss_sum / seen,
        "acc": correct / seen
    }


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(".tmp")
    torch.save(state, temp_path)
    os.replace(temp_path, path)


def load_checkpoint(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )


def init_mlflow(cfg, experiment_name=None):
    if mlflow.active_run() is not None:
        return

    runs_dir = lab_path(cfg["mlflow"]["dir"]) / "mlruns"
    runs_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(runs_dir.as_uri())
    mlflow.set_experiment(experiment_name or cfg["experiment_name"])


def config_params(cfg):
    return {
        key: value
        for key, value in flatten(cfg).items()
        if not key.startswith("studies.")
    }


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def format_value(value):
    if value is None:
        return ""

    if isinstance(value, float):
        return f"{value:.4g}"

    return str(value)


def markdown_table(rows, columns=None):
    if not rows:
        return "(no rows)\n"

    columns = columns or list(rows[0].keys())

    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns)
    ]

    for row in rows:
        values = [
            format_value(row.get(column))
            for column in columns
        ]

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines) + "\n"


def mlflow_ui_command(cfg):
    runs_dir = lab_path(cfg["mlflow"]["dir"]) / "mlruns"
    return f'mlflow ui --backend-store-uri "{runs_dir.as_uri()}"'


def median(values):
    return float(np.median(list(values)))


def warmup(cfg, steps=None):
    steps = steps or cfg["studies"].get("warmup_steps", 20)

    parts = build_everything(copy.deepcopy(cfg))

    train_one_epoch(
        parts["model"],
        parts["train_loader"],
        parts["optimizer"],
        parts["device"],
        max_steps=steps
    )

    print(f"Warm-up completed on {parts['device']}")


def results_dir(name):
    path = LAB_DIR / "results" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_training(
    cfg,
    run_name=None,
    resume_from=None,
    nested=False,
    tags=None,
    verbose=True
):
    cfg = copy.deepcopy(cfg)

    train_cfg = cfg["train"]
    run_name = run_name or cfg["run_name"]

    checkpoint_dir = (
        lab_path(cfg["checkpoint"]["dir"]) / run_name
    )

    parts = build_everything(cfg)

    device = parts["device"]
    model = parts["model"]
    optimizer = parts["optimizer"]
    scheduler = parts["scheduler"]

    train_loader = parts["train_loader"]
    val_loader = parts["val_loader"]
    test_loader = parts["test_loader"]
    loader_gen = parts["loader_gen"]

    num_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    start_epoch = 1
    history = []
    best_val = -1.0
    mlflow_run_id = None

    if resume_from:
        checkpoint = load_checkpoint(resume_from)

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

        if scheduler is not None and checkpoint["scheduler"] is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])

        restore_rng(checkpoint["rng"], loader_gen)

        start_epoch = checkpoint["epoch"] + 1
        history = checkpoint["history"]
        best_val = checkpoint["best_val_acc"]
        mlflow_run_id = checkpoint.get("mlflow_run_id")

        print(f"Resuming from epoch {start_epoch}")

    init_mlflow(cfg)

    memory = PeakMemory(device)

    stop_after = train_cfg.get("stop_after_epoch")
    interrupted = False
    test_acc = None

    accum = int(train_cfg.get("grad_accum_steps", 1))

    if accum < 1:
        raise ValueError("grad_accum_steps must be at least 1")

    if verbose:
        print(
            f"\nRun: {run_name} | Device: {device} | "
            f"Batch: {train_cfg['batch_size']} x {accum} | "
            f"Optimizer: {train_cfg['optimizer']}"
        )

    with mlflow.start_run(
        run_id=mlflow_run_id,
        run_name=None if mlflow_run_id else run_name,
        nested=nested
    ) as run:

        if mlflow_run_id is None:
            mlflow.log_params(config_params(cfg))

            mlflow.log_params({
                "device_used": str(device),
                "num_params": num_params,
                "memory_metric": memory.kind
            })

            mlflow.set_tags(tags or {})

            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            config_path = checkpoint_dir / "config.yaml"

            with open(config_path, "w", encoding="utf-8") as file:
                yaml.safe_dump(cfg, file, sort_keys=False)

            mlflow.log_artifact(str(config_path))

        else:
            mlflow.set_tag("resumed_at_epoch", start_epoch)

        for epoch in range(start_epoch, train_cfg["epochs"] + 1):
            lr = optimizer.param_groups[0]["lr"]

            train_result = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                accum_steps=accum,
                memory=memory
            )

            val_result = evaluate(model, val_loader, device)

            scheduler_step(scheduler, val_result["acc"])

            row = {
                "epoch": epoch,
                "train_loss": train_result["loss"],
                "train_acc": train_result["acc"],
                "val_loss": val_result["loss"],
                "val_acc": val_result["acc"],
                "lr": lr,
                "epoch_time_s": train_result["time"],
                "throughput": train_result["throughput"],
                "opt_steps": train_result["opt_steps"],
                "peak_mem_mb": memory.peak_mb()
            }

            for phase in PHASES:
                row[f"time_{phase}_s"] = train_result[f"time_{phase}"]

            history.append(row)

            mlflow.log_metrics(
                {
                    key: float(value)
                    for key, value in row.items()
                    if key != "epoch"
                },
                step=epoch
            )

            if verbose:
                print(
                    f"Epoch {epoch}/{train_cfg['epochs']} | "
                    f"Loss: {train_result['loss']:.4f} | "
                    f"Val Acc: {val_result['acc']:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"Speed: {train_result['throughput']:.0f} img/s"
                )

            is_best = val_result["acc"] > best_val
            best_val = max(best_val, val_result["acc"])

            state = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": (
                    scheduler.state_dict()
                    if scheduler is not None else None
                ),
                "rng": capture_rng(loader_gen),
                "history": history,
                "best_val_acc": best_val,
                "mlflow_run_id": run.info.run_id,
                "config": cfg
            }

            save_checkpoint(checkpoint_dir / "last.pt", state)

            if is_best:
                save_checkpoint(checkpoint_dir / "best.pt", state)

            if stop_after is not None and epoch == stop_after:
                mlflow.set_tag("interrupted_after_epoch", epoch)
                interrupted = True
                print(f"Training intentionally stopped after epoch {epoch}")
                break

        write_csv(history, checkpoint_dir / "history.csv")

        mlflow.log_artifact(
            str(checkpoint_dir / "history.csv")
        )

        if not interrupted:
            test_result = evaluate(model, test_loader, device)
            test_acc = test_result["acc"]

            mlflow.log_metrics({
                "test_acc": test_acc,
                "best_val_acc": best_val
            })

            if verbose:
                print(f"Test accuracy: {test_acc:.4f}")

            if cfg["mlflow"].get("log_checkpoints", True):
                for name in ("best.pt", "last.pt"):
                    path = checkpoint_dir / name

                    if path.exists():
                        mlflow.log_artifact(
                            str(path),
                            artifact_path="checkpoints"
                        )

        run_id = run.info.run_id

    return {
        "run_id": run_id,
        "run_name": run_name,
        "history": history,
        "test_acc": test_acc,
        "best_val_acc": best_val,
        "interrupted": interrupted,
        "peak_mem_mb": max(
            (row["peak_mem_mb"] for row in history),
            default=0.0
        ),
        "memory_kind": memory.kind,
        "num_params": num_params,
        "device": str(device),
        "checkpoint_dir": checkpoint_dir
    }