
import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import (
    config_from_args,
    get_parser,
    init_mlflow,
    markdown_table,
    median,
    results_dir,
    run_training,
    warmup,
    write_csv
)


def main():
    args = get_parser("Lab 6 Task 6: Gradient accumulation").parse_args()
    base = config_from_args(args)

    base["mlflow"]["log_checkpoints"] = False

    studies = base["studies"]
    out = results_dir("task6_grad_accum")

    setups = [
        ("true-256", 256, 1),
        ("accum-64x4", 64, 4)
    ]

    if studies.get("accum_include_plain64", True):
        setups.append(("plain-64", 64, 1))

    warmup(base)
    init_mlflow(base, "lab6-task6-grad-accum")

    import mlflow

    rows = []
    curves = {}

    with mlflow.start_run(run_name="grad-accum-study"):

        for name, batch_size, accumulation in setups:
            cfg = copy.deepcopy(base)

            cfg["train"]["batch_size"] = batch_size
            cfg["train"]["grad_accum_steps"] = accumulation
            cfg["train"]["epochs"] = studies["accum_epochs"]

            result = run_training(
                cfg,
                run_name=name,
                nested=True,
                tags={
                    "task": "6-grad-accum",
                    "batch_size": batch_size,
                    "accumulation": accumulation
                }
            )

            history = result["history"]
            curves[name] = history

            rows.append({
                "run": name,
                "batch_size": batch_size,
                "accum_steps": accumulation,
                "effective_batch": batch_size * accumulation,
                "opt_steps_per_epoch": history[-1]["opt_steps"],
                "final_train_loss": history[-1]["train_loss"],
                "final_val_acc": history[-1]["val_acc"],
                "test_acc": result["test_acc"],
                "img_per_s": median(
                    row["throughput"] for row in history
                ),
                "peak_mem_mb": result["peak_mem_mb"]
            })

        reference = curves["true-256"]
        accumulated = curves["accum-64x4"]

        max_loss_gap = max(
            abs(a["train_loss"] - b["train_loss"])
            for a, b in zip(reference, accumulated)
        )

        max_acc_gap = max(
            abs(a["val_acc"] - b["val_acc"])
            for a, b in zip(reference, accumulated)
        )

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        styles = {
            "true-256": ("#4C72B0", "-"),
            "accum-64x4": ("#C44E52", "--"),
            "plain-64": ("#999999", ":")
        }

        for name, history in curves.items():
            color, linestyle = styles[name]

            epochs = [row["epoch"] for row in history]

            axes[0].plot(
                epochs,
                [row["train_loss"] for row in history],
                color=color,
                linestyle=linestyle,
                marker="o",
                label=name
            )

            axes[1].plot(
                epochs,
                [row["val_acc"] for row in history],
                color=color,
                linestyle=linestyle,
                marker="o",
                label=name
            )

        axes[0].set_title("Training loss")
        axes[1].set_title("Validation accuracy")

        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.3)
            ax.legend()

        fig.suptitle("Gradient accumulation comparison")
        fig.tight_layout()
        fig.savefig(out / "grad_accum.png", dpi=150)
        plt.close(fig)

        notes = (
            f"Maximum training loss difference between true batch 256 "
            f"and accumulated batch 64x4: **{max_loss_gap:.6f}**.\n\n"
            f"Maximum validation accuracy difference: **{max_acc_gap:.6f}**.\n\n"
            "Gradient accumulation performs multiple backward passes "
            "before updating the optimizer. It can reduce memory usage "
            "while maintaining a similar effective batch size.\n\n"
            "Small differences can occur because of floating-point "
            "rounding and the order of operations.\n"
        )

        write_csv(rows, out / "grad_accum.csv")

        summary = (
            "## Task 6 — Gradient accumulation\n\n"
            + markdown_table(rows)
            + "\n" + notes
            + "\n![Gradient accumulation](grad_accum.png)\n"
        )

        (out / "summary.md").write_text(
            summary,
            encoding="utf-8"
        )

        mlflow.log_metrics({
            "max_train_loss_gap": max_loss_gap,
            "max_val_acc_gap": max_acc_gap
        })

        mlflow.log_artifacts(str(out))

    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
