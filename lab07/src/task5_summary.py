import torch

from common import (EnergyMeter, build_loaders, get_config, load_model, markdown_table, models_dir, read_csv,
                    results_dir, set_seed, write_csv)


@torch.inference_mode()
def inference_energy(model, loader, cfg):
    model.eval()
    passes = cfg["energy"]["inference_passes"]
    images = 0
    with EnergyMeter(cfg) as energy:
        for _ in range(passes):
            for x, _ in loader:
                model(x)
                images += x.size(0)
    return energy.wh / images * 10000, energy.method


def main():
    cfg = get_config("Lab 7 Task 5: efficiency summary")
    out = results_dir("task5_summary")
    sm = cfg["summary"]
    set_seed(cfg["seed"])
    _, _, test_loader = build_loaders(cfg)

    base = read_csv(results_dir("task1_baseline") / "baseline.csv")[0]
    pruning = {r["model"]: r for r in read_csv(results_dir("task2_pruning") / "pruning_results.csv")}
    measured = {r["model"]: r for r in read_csv(results_dir("task3_latency_size") / "latency_size.csv")}
    distill = {r["model"]: r for r in read_csv(results_dir("task4_distillation") / "distillation.csv")}

    base_images = int(base["train_images"])
    base_energy = float(base["train_energy_wh"])
    finetune_images = cfg["pruning"]["finetune_epochs"] * (base_images // int(base["epochs"]))

    picks = [
        ("Baseline (dense)", "baseline", None),
        (f"Global unstructured {sm['global_sparsity']:.0%}", f"global_{sm['global_sparsity']:.2f}", "prune"),
        (f"Layer-wise unstructured {sm['layer_sparsity']:.0%}", f"layer_{sm['layer_sparsity']:.2f}", "prune"),
        (f"Structured, {sm['filter_fraction']:.0%} filters removed", f"structured_{sm['filter_fraction']:.2f}", "prune"),
        ("Student, no teacher", "student_plain", "student"),
        ("Student, distilled", "student_distilled", "student"),
    ]

    rows = []
    for label, name, kind in picks:
        model = load_model(models_dir() / f"{name}.pt")
        energy_10k, method = inference_energy(model, test_loader, cfg)

        if kind is None:
            m = measured[name]
            data_images = base_images
            labels = "hard labels"
            train_wh = base_energy
        elif kind == "prune":
            m = measured[name]
            data_images = base_images + finetune_images
            labels = "hard labels (baseline + fine-tune)"
            train_wh = base_energy + float(pruning[name]["finetune_energy_wh"])
        else:
            m = distill[name]
            data_images = int(m["train_images"])
            if name == "student_distilled":
                labels = "hard + teacher soft labels (needs trained teacher)"
            else:
                labels = "hard labels"
            train_wh = float(m["train_energy_wh"])

        rows.append({
            "model": label,
            "test_acc": float(m["test_acc"]),
            "data_train_images": data_images,
            "data_label_source": labels,
            "model_params": int(m["params"]),
            "model_nonzero_params": int(m.get("nonzero_params") or m["params"]),
            "model_size_dense_kb": float(m["size_dense_kb"]),
            "model_size_gzip_kb": float(m["size_gzip_kb"]),
            "compute_macs_dense": int(m["macs_dense"]),
            "compute_macs_effective": int(m["macs_effective"]),
            "compute_latency_b1_ms": float(m["latency_b1_ms"]),
            "compute_latency_b128_ms": float(m["latency_b128_ms"]),
            "energy_train_wh": train_wh,
            "energy_infer_wh_per_10k": energy_10k,
            "energy_method": method,
        })
        print(f"{label}: inference energy {energy_10k:.4f} Wh per 10k images ({method})")

    write_csv(rows, out / "efficiency_summary.csv")

    groups = {
        "Data": ["model", "data_train_images", "data_label_source"],
        "Model": ["model", "test_acc", "model_params", "model_nonzero_params", "model_size_dense_kb",
                  "model_size_gzip_kb"],
        "Compute": ["model", "compute_macs_dense", "compute_macs_effective", "compute_latency_b1_ms",
                    "compute_latency_b128_ms"],
        "Energy": ["model", "energy_train_wh", "energy_infer_wh_per_10k", "energy_method"],
    }
    summary = "## Task 5 - Efficiency summary\n\n"
    for title, columns in groups.items():
        summary += f"### {title}\n\n" + markdown_table(rows, columns) + "\n"
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
