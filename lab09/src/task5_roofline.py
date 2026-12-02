import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from common import (environment_markdown, get_config, load_model, markdown_table, results_dir, save_environment,
                    set_seed, stats, test_images, time_calls, write_csv)


def cnn_workload(model, batch):
    totals = {"flops": 0.0, "act_bytes": 0.0}

    def hook(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            kh, kw = module.kernel_size
            totals["flops"] += 2 * output.numel() * module.in_channels * kh * kw
        elif isinstance(module, nn.Linear):
            totals["flops"] += 2 * output.numel() * module.in_features
        totals["act_bytes"] += 4 * (inputs[0].numel() + output.numel())

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear, nn.ReLU, nn.MaxPool2d))]
    with torch.no_grad():
        model(torch.zeros(batch, 1, 28, 28))
    for h in handles:
        h.remove()
    weight_bytes = 4 * sum(p.numel() for p in model.parameters())
    return totals["flops"], weight_bytes + totals["act_bytes"]


def main():
    cfg = get_config("Lab 9 Task 5: roofline")
    out = results_dir("task5_roofline")
    env = save_environment(out)
    set_seed(cfg["seed"])
    r = cfg["roofline"]
    warmup = cfg["protocol"]["warmup"]
    reps = cfg["protocol"]["repetitions"]
    peak = r["peak_gflops"]
    bandwidth = r["peak_bandwidth_gbs"]
    ridge = peak / bandwidth

    rows = []
    with torch.inference_mode():
        for n in r["matmul_sizes"]:
            a = torch.randn(n, n)
            b = torch.randn(n, n)
            c = torch.empty(n, n)
            s = stats(time_calls(lambda: torch.mm(a, b, out=c), warmup, reps))
            flops = 2 * n ** 3
            bytes_moved = 3 * 4 * n * n
            rows.append({"workload": f"matmul n={n}", "kind": "matmul", "size": n, "p50_ms": s["p50_ms"],
                         "flops": flops, "bytes": bytes_moved, "intensity_flop_per_byte": flops / bytes_moved,
                         "achieved_gflops": flops / (s["p50_ms"] / 1000) / 1e9,
                         "achieved_gbs": bytes_moved / (s["p50_ms"] / 1000) / 1e9})
            print(f"matmul {n}: {rows[-1]['achieved_gflops']:.1f} GFLOP/s")

        for n in r["add_sizes"]:
            a = torch.randn(n)
            b = torch.randn(n)
            c = torch.empty(n)
            s = stats(time_calls(lambda: torch.add(a, b, out=c), warmup, reps))
            bytes_moved = 3 * 4 * n
            rows.append({"workload": f"add N={n:,}", "kind": "add", "size": n, "p50_ms": s["p50_ms"],
                         "flops": n, "bytes": bytes_moved, "intensity_flop_per_byte": n / bytes_moved,
                         "achieved_gflops": n / (s["p50_ms"] / 1000) / 1e9,
                         "achieved_gbs": bytes_moved / (s["p50_ms"] / 1000) / 1e9})
            print(f"add {n:,}: {rows[-1]['achieved_gbs']:.1f} GB/s ({bytes_moved / 2**20:.0f} MB moved)")

        model, _ = load_model(cfg)
        images = test_images(cfg, 128)
        for batch in (1, 128):
            x = images[:batch]
            s = stats(time_calls(lambda: model(x), warmup, reps))
            flops, bytes_moved = cnn_workload(model, batch)
            rows.append({"workload": f"CNN inference, batch {batch}", "kind": "cnn", "size": batch,
                         "p50_ms": s["p50_ms"], "flops": flops, "bytes": bytes_moved,
                         "intensity_flop_per_byte": flops / bytes_moved,
                         "achieved_gflops": flops / (s["p50_ms"] / 1000) / 1e9,
                         "achieved_gbs": bytes_moved / (s["p50_ms"] / 1000) / 1e9})

    for row in rows:
        roof = min(peak, row["intensity_flop_per_byte"] * bandwidth)
        row["roof_gflops"] = roof
        row["percent_of_roof"] = 100 * row["achieved_gflops"] / roof
        row["roofline_class"] = "compute-bound" if row["intensity_flop_per_byte"] >= ridge else "memory-bound"

    write_csv(rows, out / "roofline.csv")

    fig, ax = plt.subplots(figsize=(9, 6))
    ai = np.logspace(-2, 3, 400)
    ax.plot(ai, np.minimum(peak, ai * bandwidth), "k-", linewidth=2,
            label=f"roof: {peak:.0f} GFLOP/s, {bandwidth:.1f} GB/s")
    ax.axvline(ridge, color="gray", linestyle=":", label=f"ridge point = {ridge:.1f} FLOP/byte")
    markers = {"matmul": ("o", "#4C72B0"), "add": ("s", "#C44E52"), "cnn": ("^", "#55A868")}
    for kind, (marker, color) in markers.items():
        sub = [row for row in rows if row["kind"] == kind]
        ax.scatter([row["intensity_flop_per_byte"] for row in sub], [row["achieved_gflops"] for row in sub],
                   marker=marker, color=color, s=60, label=kind, zorder=3)
        for row in sub:
            ax.annotate(row["workload"].replace("inference, ", ""), (row["intensity_flop_per_byte"],
                        row["achieved_gflops"]), xytext=(5, -10), textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP per byte moved)")
    ax.set_ylabel("Achieved performance (GFLOP/s)")
    ax.set_title(f"Roofline: {r['cpu_name']}")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "roofline.png", dpi=150)
    plt.close(fig)

    columns = ["workload", "p50_ms", "intensity_flop_per_byte", "achieved_gflops", "achieved_gbs", "roof_gflops",
               "percent_of_roof", "roofline_class"]
    summary = ("## Task 5 - Roofline\n\n" + environment_markdown(env)
               + f"Published / derived peaks: {peak} GFLOP/s ({r['peak_gflops_note']}); "
               f"{bandwidth} GB/s ({r['peak_bandwidth_note']}). Ridge point {ridge:.1f} FLOP/byte.\n\n"
               + markdown_table(rows, columns))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
