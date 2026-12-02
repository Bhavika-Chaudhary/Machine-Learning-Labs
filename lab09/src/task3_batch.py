import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (environment_markdown, get_config, load_model, markdown_table, results_dir, save_environment,
                    set_seed, stats, test_images, time_calls, write_csv)


def main():
    cfg = get_config("Lab 9 Task 3: throughput vs batch size")
    out = results_dir("task3_batch")
    env = save_environment(out)
    set_seed(cfg["seed"])
    model, _ = load_model(cfg)
    sizes = cfg["throughput"]["batch_sizes"]
    images = test_images(cfg, max(sizes))

    rows = []
    with torch.inference_mode():
        for bs in sizes:
            x = images[:bs]
            s = stats(time_calls(lambda: model(x), cfg["protocol"]["warmup"], cfg["protocol"]["repetitions"]))
            rows.append({"batch_size": bs, **s,
                         "throughput_img_per_s": bs * 1000 / s["p50_ms"],
                         "latency_per_image_ms": s["p50_ms"] / bs})
            print(f"batch {bs:4d}: p50 {s['p50_ms']:.3f} ms -> {rows[-1]['throughput_img_per_s']:,.0f} img/s")

    for prev, row in zip(rows, rows[1:]):
        row["gain_vs_previous"] = row["throughput_img_per_s"] / prev["throughput_img_per_s"] - 1
    rows[0]["gain_vs_previous"] = None

    stop = next((r for r in rows[1:] if r["gain_vs_previous"] < cfg["throughput"]["stop_gain"]), None)
    best = max(rows, key=lambda r: r["throughput_img_per_s"])
    if stop is None:
        stop_text = "Throughput was still improving by more than 10 % at the largest batch size."
    else:
        stop_text = (f"Throughput stops improving at batch {stop['batch_size']}: doubling the batch from "
                     f"{stop['batch_size'] // 2} gave only {stop['gain_vs_previous']:+.1%}.")
    notes = (f"{stop_text} Highest throughput: {best['throughput_img_per_s']:,.0f} img/s at batch "
             f"{best['batch_size']} ({best['throughput_img_per_s'] / rows[0]['throughput_img_per_s']:.1f}x batch 1).\n")

    write_csv(rows, out / "throughput.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    bs = [r["batch_size"] for r in rows]
    axes[0].plot(bs, [r["throughput_img_per_s"] for r in rows], "o-", label="throughput (from p50)")
    if stop is not None:
        axes[0].axvline(stop["batch_size"], color="#C44E52", linestyle="--", label="gain < 10 % from here")
    axes[0].set_ylabel("Images per second")
    axes[0].set_title("Throughput vs batch size")
    axes[0].legend()
    axes[1].plot(bs, [r["p50_ms"] for r in rows], "o-", label="p50")
    axes[1].plot(bs, [r["p99_ms"] for r in rows], "s--", label="p99")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Latency per batch (ms, log scale)")
    axes[1].set_title("Batch latency")
    axes[1].legend()
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(bs, [str(b) for b in bs])
        ax.set_xlabel("Batch size")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "throughput.png", dpi=150)
    plt.close(fig)

    columns = ["batch_size", "p50_ms", "p95_ms", "p99_ms", "throughput_img_per_s", "latency_per_image_ms",
               "gain_vs_previous"]
    summary = ("## Task 3 - Throughput vs batch size\n\n" + environment_markdown(env)
               + markdown_table(rows, columns) + "\n" + notes)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
