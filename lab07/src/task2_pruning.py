import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (EnergyMeter, apply_masks, build_loaders, clone, count_nonzero, count_params,
                    evaluate, fit, get_config, layer_sparsity, load_model, magnitude_masks,
                    markdown_table, models_dir, prune_filters, results_dir, save_model, set_seed,
                    weight_sparsity, write_csv)


def finetune(model, cfg, masks, label):
    set_seed(cfg["seed"])
    train_loader, val_loader, test_loader = build_loaders(cfg)
    p = cfg["pruning"]
    _, acc_before = evaluate(model, test_loader)
    with EnergyMeter(cfg) as energy:
        fit(model, train_loader, val_loader, p["finetune_epochs"], p["finetune_lr"], masks=masks, label=label)
    _, acc_after = evaluate(model, test_loader)
    return acc_before, acc_after, energy


def main():
    cfg = get_config("Lab 7 Task 2: magnitude pruning")
    out = results_dir("task2_pruning")
    p = cfg["pruning"]

    set_seed(cfg["seed"])
    loaders = build_loaders(cfg)
    baseline = load_model(models_dir() / "baseline.pt")
    base_params = count_params(baseline)
    _, base_acc = evaluate(baseline, loaders[2])
    print(f"Baseline test accuracy: {base_acc:.4f}")

    rows = []
    layer_rows = []
    zero_result = None

    for mode in ["global", "layer"]:
        for sparsity in p["sparsities"]:
            name = f"{mode}_{sparsity:.2f}"
            if sparsity == 0 and zero_result is not None:
                rows.append({**zero_result, "method": mode, "model": name})
                save_model(load_model(models_dir() / "global_0.00.pt"), models_dir() / f"{name}.pt")
                continue

            model = clone(baseline)
            masks = magnitude_masks(model, sparsity, mode)
            apply_masks(model, masks)
            acc_before, acc_after, energy = finetune(model, cfg, masks, name)
            save_model(model, models_dir() / f"{name}.pt")

            row = {
                "method": mode,
                "model": name,
                "target": sparsity,
                "weight_sparsity": weight_sparsity(model),
                "params": count_params(model),
                "nonzero_params": count_nonzero(model),
                "acc_before_finetune": acc_before,
                "test_acc": acc_after,
                "acc_change_vs_baseline": acc_after - base_acc,
                "finetune_time_s": energy.seconds,
                "finetune_energy_wh": energy.wh,
            }
            rows.append(row)
            if sparsity == 0:
                zero_result = row

            if sparsity in (0.9, 0.95):
                for layer, value in layer_sparsity(model).items():
                    layer_rows.append({"model": name, "layer": layer, "sparsity": value})

    for fraction in p["filter_fractions"]:
        name = f"structured_{fraction:.2f}"
        model = prune_filters(baseline, fraction)
        acc_before, acc_after, energy = finetune(model, cfg, None, name)
        save_model(model, models_dir() / f"{name}.pt")
        params = count_params(model)
        rows.append({
            "method": "structured",
            "model": name,
            "target": fraction,
            "weight_sparsity": 1 - params / base_params,
            "params": params,
            "nonzero_params": count_nonzero(model),
            "acc_before_finetune": acc_before,
            "test_acc": acc_after,
            "acc_change_vs_baseline": acc_after - base_acc,
            "finetune_time_s": energy.seconds,
            "finetune_energy_wh": energy.wh,
        })
        print(f"{name}: channels {model.channels}, params {params:,}")

    write_csv(rows, out / "pruning_results.csv")
    write_csv(layer_rows, out / "layer_sparsity.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    styles = {"global": ("#4C72B0", "o"), "layer": ("#C44E52", "s")}
    for mode, (color, marker) in styles.items():
        sub = [r for r in rows if r["method"] == mode]
        xs = [r["target"] for r in sub]
        axes[0].plot(xs, [r["test_acc"] for r in sub], marker=marker, color=color, label=f"{mode}, fine-tuned")
        axes[0].plot(xs, [r["acc_before_finetune"] for r in sub], marker=marker, color=color,
                     linestyle=":", alpha=0.6, label=f"{mode}, before fine-tune")
    axes[0].axhline(base_acc, color="gray", linestyle="--", label="baseline")
    axes[0].set_xlabel("Sparsity (fraction of weights set to zero)")
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_title("Unstructured magnitude pruning")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    sub = [r for r in rows if r["method"] == "structured"]
    xs = [0.0] + [r["target"] for r in sub]
    axes[1].plot(xs, [base_acc] + [r["test_acc"] for r in sub], "o-", color="#55A868", label="fine-tuned")
    axes[1].plot(xs, [base_acc] + [r["acc_before_finetune"] for r in sub], "o:", color="#55A868",
                 alpha=0.6, label="before fine-tune")
    for r in sub:
        axes[1].annotate(f"{r['params'] / 1000:.0f}k params", (r["target"], r["test_acc"]),
                         xytext=(5, 5), textcoords="offset points", fontsize=8)
    axes[1].set_xlabel("Fraction of filters removed in every conv layer (L2 norm)")
    axes[1].set_ylabel("Test accuracy")
    axes[1].set_title("Structured filter pruning")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_sparsity.png", dpi=150)
    plt.close(fig)

    columns = ["model", "weight_sparsity", "params", "nonzero_params", "acc_before_finetune", "test_acc",
               "acc_change_vs_baseline"]
    summary = (f"## Task 2 - Pruning\n\nBaseline test accuracy: {base_acc:.4f}\n\n"
               + markdown_table(rows, columns) + "\n### Per-layer sparsity\n\n" + markdown_table(layer_rows))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
