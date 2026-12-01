import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (count_macs, count_nonzero, count_params, disk_sizes, get_config, load_model,
                    markdown_table, measure_latency, models_dir, read_csv, results_dir, set_seed, write_csv)


def time_ms(fn, repeats, warmup=10):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


@torch.inference_mode()
def sparse_matmul_benchmark(baseline, sparsities, cfg):
    weight = baseline.fc1.weight.detach().clone()
    rows = []
    for sparsity in sparsities:
        w = weight.clone()
        if sparsity > 0:
            k = max(1, int(sparsity * w.numel()))
            threshold = torch.kthvalue(w.abs().flatten(), k).values
            w[w.abs() <= threshold] = 0
        w_csr = w.to_sparse_csr()
        w_coo = w.to_sparse()
        for batch in (1, cfg["latency"]["batch_size"]):
            x = torch.randn(w.shape[1], batch)
            repeats = cfg["latency"]["single_repeats"] if batch == 1 else cfg["latency"]["batch_repeats"]
            dense_ms = time_ms(lambda: torch.mm(w, x), repeats)
            try:
                sparse_ms = time_ms(lambda: torch.mm(w_csr, x), repeats)
                kind = "CSR"
            except RuntimeError:
                sparse_ms = time_ms(lambda: torch.sparse.mm(w_coo, x), repeats)
                kind = "COO"
            rows.append({"sparsity": sparsity, "batch": batch, "format": kind, "dense_ms": dense_ms,
                         "sparse_ms": sparse_ms, "sparse_vs_dense": sparse_ms / dense_ms})
    return rows


def main():
    cfg = get_config("Lab 7 Task 3: latency and on-disk size")
    out = results_dir("task3_latency_size")
    set_seed(cfg["seed"])
    torch.set_grad_enabled(False)

    accuracy = {r["model"]: float(r["test_acc"]) for r in read_csv(results_dir("task2_pruning") / "pruning_results.csv")}
    accuracy["baseline"] = float(read_csv(results_dir("task1_baseline") / "baseline.csv")[0]["test_acc"])

    names = ["baseline"]
    names += [f"global_{s:.2f}" for s in cfg["pruning"]["sparsities"]]
    names += [f"layer_{s:.2f}" for s in cfg["pruning"]["sparsities"]]
    names += [f"structured_{f:.2f}" for f in cfg["pruning"]["filter_fractions"]]

    baseline = load_model(models_dir() / "baseline.pt")
    base_params = count_params(baseline)

    rows = []
    for name in names:
        model = load_model(models_dir() / f"{name}.pt")
        method = name.split("_")[0]
        params = count_params(model)
        nonzero = count_nonzero(model)
        row = {
            "model": name,
            "method": method,
            "weights_removed": 1 - nonzero / base_params,
            "params": params,
            "nonzero_params": nonzero,
            "test_acc": accuracy.get(name),
        }
        row.update(measure_latency(model, cfg))
        row.update(disk_sizes(model, name))
        row.update(count_macs(model))
        rows.append(row)
        print(f"{name}: b1 {row['latency_b1_ms']:.3f} ms | b128 {row['latency_b128_ms']:.2f} ms | "
              f"dense {row['size_dense_kb']:.0f} KB | COO {row['size_sparse_coo_kb']:.0f} KB")

    bench = sparse_matmul_benchmark(baseline, [0.0, 0.5, 0.75, 0.9, 0.95, 0.99], cfg)

    write_csv(rows, out / "latency_size.csv")
    write_csv(bench, out / "sparse_matmul_benchmark.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    styles = {"global": ("#4C72B0", "o"), "layer": ("#C44E52", "s"), "structured": ("#55A868", "^")}
    base_row = rows[0]
    for method, (color, marker) in styles.items():
        sub = [base_row] + [r for r in rows if r["method"] == method]
        xs = [r["weights_removed"] for r in sub]
        axes[0].plot(xs, [r["latency_b128_ms"] for r in sub], marker=marker, color=color, label=method)
    axes[0].set_xlabel("Fraction of weights removed / zero")
    axes[0].set_ylabel("Median latency, batch 128 (ms)")
    axes[0].set_title("Latency")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    sub = [base_row] + [r for r in rows if r["method"] == "global"]
    xs = [r["weights_removed"] for r in sub]
    axes[1].plot(xs, [r["size_dense_kb"] for r in sub], "o-", label="dense .pt")
    axes[1].plot(xs, [r["size_sparse_coo_kb"] for r in sub], "s-", label="sparse COO .pt")
    axes[1].plot(xs, [r["size_gzip_kb"] for r in sub], "^-", label="dense .pt + gzip")
    sub = [base_row] + [r for r in rows if r["method"] == "structured"]
    axes[1].plot([r["weights_removed"] for r in sub], [r["size_dense_kb"] for r in sub], "^--",
                 color="#55A868", label="structured (dense .pt)")
    axes[1].set_xlabel("Fraction of weights removed / zero (global pruning)")
    axes[1].set_ylabel("File size (KB)")
    axes[1].set_title("On-disk size")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    for batch, marker in ((1, "o"), (cfg["latency"]["batch_size"], "s")):
        sub = [r for r in bench if r["batch"] == batch]
        axes[2].plot([r["sparsity"] for r in sub], [r["sparse_vs_dense"] for r in sub], marker=marker,
                     label=f"batch {batch}")
    axes[2].axhline(1.0, color="gray", linestyle="--")
    axes[2].set_xlabel("Sparsity of fc1 weight")
    axes[2].set_ylabel("Sparse kernel time / dense kernel time")
    axes[2].set_title("fc1 matmul: sparse kernel vs dense kernel")
    axes[2].grid(alpha=0.3)
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out / "latency_size.png", dpi=150)
    plt.close(fig)

    columns = ["model", "weights_removed", "nonzero_params", "test_acc", "latency_b1_ms", "latency_b128_ms",
               "size_dense_kb", "size_sparse_coo_kb", "size_gzip_kb", "macs_dense", "macs_effective"]
    summary = ("## Task 3 - Latency and size\n\n" + markdown_table(rows, columns)
               + "\n### fc1 sparse vs dense matmul\n\n" + markdown_table(bench))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
