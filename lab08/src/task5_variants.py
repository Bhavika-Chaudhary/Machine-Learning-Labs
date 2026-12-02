import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (build_data, calibration_loader, count_params, describe, dynamic_quantize, get_config,
                    load_lab7_model, markdown_table, results_dir, set_backend, set_seed, static_quantize,
                    write_csv)


def main():
    cfg = get_config("Lab 8 Task 5: compression + quantization variants")
    out = results_dir("task5_variants")
    set_seed(cfg["seed"])
    backend = set_backend(cfg)
    train_set, test_loader = build_data(cfg)
    calib = calibration_loader(train_set, cfg)

    baseline = load_lab7_model(cfg, "baseline")
    pruned = load_lab7_model(cfg, "pruned")
    pruned_u = load_lab7_model(cfg, "pruned_unstructured")
    distilled = load_lab7_model(cfg, "distilled")

    variants = [
        ("Baseline FP32", "baseline", "none", baseline, baseline),
        ("Pruned FP32 (50% filters)", "pruned", "none", pruned, pruned),
        ("Pruned FP32 (90% unstructured)", "pruned", "none", pruned_u, pruned_u),
        ("Distilled FP32", "distilled", "none", distilled, distilled),
        ("Baseline + dynamic int8", "quant", "dynamic", dynamic_quantize(baseline), baseline),
        ("Baseline + static int8", "quant", "static", static_quantize(baseline, calib, backend), baseline),
        ("Pruned (50% filters) + static int8", "pruned+quant", "static", static_quantize(pruned, calib, backend),
         pruned),
        ("Pruned (90% unstructured) + static int8", "pruned+quant", "static",
         static_quantize(pruned_u, calib, backend), pruned_u),
        ("Distilled + dynamic int8", "distilled+quant", "dynamic", dynamic_quantize(distilled), distilled),
        ("Distilled + static int8", "distilled+quant", "static", static_quantize(distilled, calib, backend),
         distilled),
    ]

    rows = []
    for label, group, quant, model, float_model in variants:
        row = describe(model, label, test_loader, cfg)
        row["group"] = group
        row["quantization"] = quant
        row["params"] = count_params(float_model)
        row["backend"] = backend if quant != "none" else ""
        rows.append(row)
        print(f"{label}: acc {row['test_acc']:.4f} | {row['size_kb']:.0f} KB | "
              f"b1 {row['latency_b1_ms']:.3f} ms | b128 {row['latency_b128_ms']:.2f} ms")

    write_csv(rows, out / "variants.csv")

    colors = {"baseline": "black", "pruned": "#55A868", "distilled": "#C44E52", "quant": "#4C72B0",
              "pruned+quant": "#8172B2", "distilled+quant": "#DD8452"}
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for ax, key, xlabel in ((axes[0], "latency_b1_ms", "Median latency, batch 1 (ms)"),
                            (axes[1], "latency_b128_ms", "Median latency, batch 128 (ms)"),
                            (axes[2], "size_kb", "Saved state dict (KB, log scale)")):
        for r in rows:
            marker = "o" if r["quantization"] == "none" else ("s" if r["quantization"] == "static" else "^")
            ax.scatter(r[key], r["test_acc"], color=colors[r["group"]], marker=marker, s=70)
            ax.annotate(r["variant"], (r[key], r["test_acc"]), xytext=(4, 4), textcoords="offset points",
                        fontsize=6.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test accuracy")
        ax.grid(alpha=0.3)
    axes[2].set_xscale("log")
    axes[0].set_title("Accuracy vs latency (batch 1)")
    axes[1].set_title("Accuracy vs latency (batch 128)")
    axes[2].set_title("Accuracy vs size")
    fig.suptitle(f"Deployment variants (circle = FP32, triangle = dynamic int8, square = static int8, "
                 f"backend {backend})")
    fig.tight_layout()
    fig.savefig(out / "variants.png", dpi=150)
    plt.close(fig)

    columns = ["variant", "params", "quantization", "test_acc", "size_kb", "latency_b1_ms", "latency_b128_ms"]
    summary = f"## Task 5 - Variant comparison\n\nBackend: {backend}\n\n" + markdown_table(rows, columns)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
