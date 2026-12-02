import torch
from torch.utils.data import DataLoader, TensorDataset

from common import (FMNIST_MEAN, FMNIST_STD, build_data, calibration_loader, describe, evaluate, get_config,
                    load_lab7_model, markdown_table, results_dir, set_backend, set_seed, static_quantize,
                    write_csv)


def noise_loader(cfg):
    n = cfg["calibration"]["images"]
    generator = torch.Generator().manual_seed(cfg["seed"])
    x = torch.randn(n, 1, 28, 28, generator=generator)
    return DataLoader(TensorDataset(x, torch.zeros(n, dtype=torch.long)), batch_size=cfg["calibration"]["batch_size"])


def single_class_loader(train_set, cfg, label=0):
    n = cfg["calibration"]["images"]
    images = []
    for i in range(len(train_set)):
        x, y = train_set[i]
        if y == label:
            images.append(x)
            if len(images) == n:
                break
    x = torch.stack(images)
    return DataLoader(TensorDataset(x, torch.full((n,), label)), batch_size=cfg["calibration"]["batch_size"])


def blank_loader(cfg):
    n = cfg["calibration"]["images"]
    value = (0 - FMNIST_MEAN[0]) / FMNIST_STD[0]
    x = torch.full((n, 1, 28, 28), value)
    return DataLoader(TensorDataset(x, torch.zeros(n, dtype=torch.long)), batch_size=cfg["calibration"]["batch_size"])


def main():
    cfg = get_config("Lab 8 Task 3: static quantization")
    out = results_dir("task3_static")
    set_seed(cfg["seed"])
    backend = set_backend(cfg)
    print(f"Quantization backend: {backend}")
    train_set, test_loader = build_data(cfg)
    model = load_lab7_model(cfg, "baseline")

    real = calibration_loader(train_set, cfg)
    quantized = static_quantize(model, real, backend)

    rows = [describe(model, "baseline_fp32", test_loader, cfg),
            describe(quantized, "baseline_static_int8", test_loader, cfg)]
    for row in rows:
        row["backend"] = backend
        row["calibration"] = "" if row["variant"] == "baseline_fp32" else "500 random training images"

    calib_rows = []
    experiments = [
        ("500 random training images", real),
        ("500 images of one class (T-shirt/top)", single_class_loader(train_set, cfg)),
        ("500 random-noise images", noise_loader(cfg)),
        ("500 blank (all-black) images", blank_loader(cfg)),
    ]
    for label, loader in experiments:
        q = static_quantize(model, loader, backend)
        acc = evaluate(q, test_loader)
        calib_rows.append({"calibration_data": label, "test_acc": acc, "change_vs_fp32": acc - rows[0]["test_acc"]})
        print(f"Calibration on {label}: test acc {acc:.4f}")

    write_csv(rows, out / "static_quant.csv")
    write_csv(calib_rows, out / "calibration_experiment.csv")

    base, quant = rows
    notes = (f"Backend: {backend}. Graph-mode (FX) post-training static quantization: conv, linear and ReLU "
             f"layers run in int8; weights per-channel, activations per-tensor with ranges from calibration.\n\n"
             f"Accuracy change: {quant['test_acc'] - base['test_acc']:+.4f}. "
             f"Size: {base['size_kb']:.0f} KB -> {quant['size_kb']:.0f} KB "
             f"({base['size_kb'] / quant['size_kb']:.2f}x smaller). "
             f"Latency batch 1: {base['latency_b1_ms']:.3f} -> {quant['latency_b1_ms']:.3f} ms, "
             f"batch 128: {base['latency_b128_ms']:.2f} -> {quant['latency_b128_ms']:.2f} ms.\n")
    summary = ("## Task 3 - Static quantization\n\n" + markdown_table(rows) + "\n" + notes
               + "\n### Calibration data experiment\n\n" + markdown_table(calib_rows))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
