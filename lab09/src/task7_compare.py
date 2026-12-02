import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
from scipy.stats import mannwhitneyu

from common import (LAB_DIR, environment_markdown, get_config, load_model, markdown_table, results_dir,
                    save_environment, set_seed, stats, test_images, time_calls, write_csv)


def export_onnx(model):
    folder = LAB_DIR / "exported"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.onnx"
    torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(path), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    onnx.checker.check_model(onnx.load(str(path)))
    return path


def bootstrap_median_diff(a, b, seed, n_boot=5000):
    rng = np.random.default_rng(seed)
    a = np.asarray(a)
    b = np.asarray(b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = np.median(rng.choice(a, a.size)) - np.median(rng.choice(b, b.size))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    cfg = get_config("Lab 9 Task 7: PyTorch vs ONNX Runtime")
    out = results_dir("task7_compare")
    env = save_environment(out)
    set_seed(cfg["seed"])
    warmup = cfg["protocol"]["warmup"]
    reps = cfg["protocol"]["repetitions"]
    rounds = cfg["comparison"]["rounds"]

    model, _ = load_model(cfg)
    path = export_onnx(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    images = test_images(cfg, max(cfg["comparison"]["batch_sizes"]))

    with torch.inference_mode():
        check = images[:128]
        max_diff = float(np.abs(model(check).numpy() - session.run(None, {"image": check.numpy()})[0]).max())

    round_rows = []
    samples = {}
    summary_rows = []
    for bs in cfg["comparison"]["batch_sizes"]:
        x_t = images[:bs]
        x_n = x_t.numpy()
        runners = {
            "PyTorch": lambda: model(x_t),
            "ONNX Runtime": lambda: session.run(None, {"image": x_n}),
        }
        pooled = {"PyTorch": [], "ONNX Runtime": []}
        with torch.inference_mode():
            for rnd in range(1, rounds + 1):
                order = list(runners) if rnd % 2 == 1 else list(reversed(runners))
                for name in order:
                    t = time_calls(runners[name], warmup, reps)
                    pooled[name].extend(t)
                    round_rows.append({"batch_size": bs, "round": rnd, "runtime": name, **stats(t)})
        samples[bs] = pooled

        medians = {name: [r["p50_ms"] for r in round_rows if r["batch_size"] == bs and r["runtime"] == name]
                   for name in runners}
        p_t = float(np.median(pooled["PyTorch"]))
        p_o = float(np.median(pooled["ONNX Runtime"]))
        diff = p_t - p_o
        spread = max(max(m) - min(m) for m in medians.values())
        low, high = bootstrap_median_diff(pooled["PyTorch"], pooled["ONNX Runtime"], cfg["seed"])
        p_value = float(mannwhitneyu(pooled["PyTorch"], pooled["ONNX Runtime"], alternative="two-sided").pvalue)
        faster = "ONNX Runtime" if diff > 0 else "PyTorch"
        significant = abs(diff) > spread and (low > 0 or high < 0)
        summary_rows.append({
            "batch_size": bs,
            "pytorch_p50_ms": p_t,
            "ort_p50_ms": p_o,
            "pytorch_p95_ms": float(np.percentile(pooled["PyTorch"], 95)),
            "ort_p95_ms": float(np.percentile(pooled["ONNX Runtime"], 95)),
            "difference_ms": diff,
            "faster": faster,
            "speedup": max(p_t, p_o) / min(p_t, p_o),
            "pytorch_round_medians": ", ".join(f"{m:.3f}" for m in medians["PyTorch"]),
            "ort_round_medians": ", ".join(f"{m:.3f}" for m in medians["ONNX Runtime"]),
            "run_to_run_spread_ms": spread,
            "bootstrap_95ci_diff_ms": f"[{low:.4f}, {high:.4f}]",
            "mann_whitney_p": p_value,
            "exceeds_run_to_run_variation": significant,
        })
        print(f"batch {bs}: PyTorch {p_t:.3f} ms vs ORT {p_o:.3f} ms, diff {diff:+.3f} ms, "
              f"run-to-run spread {spread:.3f} ms -> exceeds: {significant}")

    write_csv(round_rows, out / "rounds.csv")
    write_csv(summary_rows, out / "comparison.csv")

    batch_sizes = cfg["comparison"]["batch_sizes"]
    fig, axes = plt.subplots(1, len(batch_sizes), figsize=(6.5 * len(batch_sizes), 4.5))
    axes = np.atleast_1d(axes)
    for ax, bs in zip(axes, batch_sizes):
        data = [samples[bs]["PyTorch"], samples[bs]["ONNX Runtime"]]
        ax.boxplot(data, labels=["PyTorch", "ONNX Runtime"], showfliers=True)
        for i, name in enumerate(["PyTorch", "ONNX Runtime"], start=1):
            meds = [r["p50_ms"] for r in round_rows if r["batch_size"] == bs and r["runtime"] == name]
            ax.scatter([i + 0.25] * len(meds), meds, color="#C44E52", s=18, zorder=3,
                       label="round medians" if i == 1 else None)
        ax.set_ylabel("Latency (ms)")
        ax.set_title(f"Batch {bs}: {rounds} rounds x {reps} calls each")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "compare.png", dpi=150)
    plt.close(fig)

    columns = ["batch_size", "pytorch_p50_ms", "ort_p50_ms", "difference_ms", "faster", "speedup",
               "run_to_run_spread_ms", "bootstrap_95ci_diff_ms", "mann_whitney_p", "exceeds_run_to_run_variation"]
    summary = ("## Task 7 - PyTorch vs ONNX Runtime\n\n" + environment_markdown(env)
               + f"onnxruntime {ort.__version__}, {torch.get_num_threads()} threads for both, rounds alternate the "
               f"order. Max |output difference| on 128 images: {max_diff:.2e}.\n\n"
               + markdown_table(summary_rows, columns) + "\n### Per round\n\n"
               + markdown_table(round_rows, ["batch_size", "round", "runtime", "p50_ms", "p95_ms", "p99_ms"]))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
