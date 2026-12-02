import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (environment_markdown, get_config, load_model, markdown_table, results_dir, save_environment,
                    set_seed, stats, test_images, time_calls, write_csv)


def thread_counts(cfg):
    max_threads = os.cpu_count()
    counts = []
    for c in cfg["threads"]["counts"]:
        n = max_threads if c == "max" else int(c)
        if n <= max_threads and n not in counts:
            counts.append(n)
    return counts


def main():
    cfg = get_config("Lab 9 Task 4: thread scaling")
    out = results_dir("task4_threads")
    env = save_environment(out)
    set_seed(cfg["seed"])
    model, _ = load_model(cfg)
    default_threads = torch.get_num_threads()
    counts = thread_counts(cfg)
    images = test_images(cfg, max(cfg["threads"]["batch_sizes"]))

    rows = []
    with torch.inference_mode():
        for bs in cfg["threads"]["batch_sizes"]:
            x = images[:bs]
            for n in counts:
                torch.set_num_threads(n)
                s = stats(time_calls(lambda: model(x), cfg["protocol"]["warmup"], cfg["protocol"]["repetitions"]))
                rows.append({"batch_size": bs, "threads": n, **s, "throughput_img_per_s": bs * 1000 / s["p50_ms"]})
                print(f"batch {bs}, {n} threads: p50 {s['p50_ms']:.3f} ms")
    torch.set_num_threads(default_threads)

    for bs in cfg["threads"]["batch_sizes"]:
        sub = [r for r in rows if r["batch_size"] == bs]
        one = sub[0]["p50_ms"]
        for r in sub:
            r["speedup"] = one / r["p50_ms"]
            r["ideal_speedup"] = r["threads"] / sub[0]["threads"]
            r["parallel_efficiency"] = r["speedup"] / r["ideal_speedup"]

    write_csv(rows, out / "threads.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for bs, marker in zip(cfg["threads"]["batch_sizes"], ["o", "s"]):
        sub = [r for r in rows if r["batch_size"] == bs]
        axes[0].plot(counts, [r["speedup"] for r in sub], marker=marker, label=f"batch {bs}")
        axes[1].plot(counts, [r["p50_ms"] for r in sub], marker=marker, label=f"batch {bs}")
    axes[0].plot(counts, [c / counts[0] for c in counts], "k--", label="ideal (linear)")
    axes[0].set_ylabel("Speedup vs 1 thread (p50)")
    axes[0].set_title("Thread scaling")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("p50 latency (ms, log scale)")
    axes[1].set_title("Latency vs threads")
    for ax in axes:
        ax.set_xticks(counts)
        ax.set_xlabel("CPU threads (torch.set_num_threads)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"{env['cpu']}: {env.get('physical_cores')} physical cores, {env['logical_cpus']} logical CPUs")
    fig.tight_layout()
    fig.savefig(out / "threads.png", dpi=150)
    plt.close(fig)

    columns = ["batch_size", "threads", "p50_ms", "p95_ms", "speedup", "ideal_speedup", "parallel_efficiency",
               "throughput_img_per_s"]
    summary = ("## Task 4 - Thread scaling\n\n" + environment_markdown(env)
               + f"Default torch threads: {default_threads}\n\n" + markdown_table(rows, columns))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
