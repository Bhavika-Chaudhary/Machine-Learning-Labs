import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (environment_markdown, get_config, load_model, markdown_table, results_dir, save_environment,
                    set_seed, stats, test_images, write_csv)


def main():
    cfg = get_config("Lab 9 Task 2: single-sample latency")
    out = results_dir("task2_latency")
    env = save_environment(out)
    set_seed(cfg["seed"])
    warmup = cfg["protocol"]["warmup"]
    reps = cfg["protocol"]["repetitions"]

    load_start = time.perf_counter()
    model, arch = load_model(cfg)
    load_ms = (time.perf_counter() - load_start) * 1000
    images = test_images(cfg, warmup + reps)

    times = []
    with torch.inference_mode():
        for i in range(warmup + reps):
            x = images[i: i + 1]
            start = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - start) * 1000)

    measured = times[warmup:]
    s = stats(measured)
    s["throughput_img_per_s"] = 1000 / s["p50_ms"]
    cold = {
        "model_load_ms": load_ms,
        "first_call_ms": times[0],
        "warmup_mean_ms": float(np.mean(times[:warmup])),
        "warmup_calls_2_to_10_mean_ms": float(np.mean(times[1:warmup])),
        "steady_p50_ms": s["p50_ms"],
        "first_call_vs_p50": times[0] / s["p50_ms"],
    }

    write_csv([{"call": i + 1, "phase": "warm-up" if i < warmup else "measured", "latency_ms": t}
               for i, t in enumerate(times)], out / "latency_calls.csv")
    write_csv([s], out / "latency_stats.csv")
    write_csv([cold], out / "cold_start.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].hist(measured, bins=40, color="#4C72B0", alpha=0.85)
    for key, color in (("p50_ms", "black"), ("p95_ms", "#DD8452"), ("p99_ms", "#C44E52")):
        axes[0].axvline(s[key], color=color, linestyle="--", label=f"{key[:3]} = {s[key]:.3f} ms")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"Single-sample latency, {reps} measured calls")
    axes[0].legend()

    calls = np.arange(1, warmup + reps + 1)
    axes[1].plot(calls[:warmup], times[:warmup], "o", color="#C44E52", label="warm-up calls")
    axes[1].plot(calls[warmup:], measured, ".", color="#4C72B0", label="measured calls")
    axes[1].axhline(s["p50_ms"], color="black", linestyle="--", label="p50")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Call number")
    axes[1].set_ylabel("Latency (ms, log scale)")
    axes[1].set_title("Every call in order (cold start on the left)")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "latency.png", dpi=150)
    plt.close(fig)

    summary = ("## Task 2 - Single-sample latency\n\n" + environment_markdown(env)
               + f"Model: {arch}. Warm-up {warmup}, repetitions {reps}, batch 1, seed {cfg['seed']}.\n\n"
               + markdown_table([s]) + "\n### Cold start\n\n" + markdown_table([cold]))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
