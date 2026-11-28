
import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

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
    args = get_parser("Lab 6 Task 4: Batch-size study").parse_args()
    base = config_from_args(args)

    base["mlflow"]["log_checkpoints"] = False

    studies = base["studies"]
    out = results_dir("task4_batch_size")

    warmup(base)
    init_mlflow(base, "lab6-task4-batch-size")

    import mlflow

    rows = []
    memory_kind = "Not available"

    with mlflow.start_run(run_name="batch-size-study"):
        for batch_size in studies["batch_sizes"]:
            cfg = copy.deepcopy(base)

            cfg["train"]["batch_size"] = batch_size
            cfg["train"]["epochs"] = studies["batch_epochs"]

            if studies.get("batch_scale_lr", False):
                cfg["train"]["lr"] = (
                    base["train"]["lr"] * batch_size / 128
                )

            try:
                result = run_training(
                    cfg,
                    run_name=f"batch-{batch_size}",
                    nested=True,
                    tags={
                        "task": "4-batch-size",
                        "batch_size": batch_size
                    }
                )

            except RuntimeError as error:
                if "out of memory" not in str(error).lower():
                    raise

                print(f"Batch size {batch_size}: OOM")

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                rows.append({
                    "batch_size": batch_size,
                    "lr": cfg["train"]["lr"],
                    "img_per_s": None,
                    "peak_mem_mb": "OOM",
                    "final_val_acc": None,
                    "test_acc": None,
                    "total_train_time_s": None
                })

                continue

            history = result["history"]

            rows.append({
                "batch_size": batch_size,
                "lr": cfg["train"]["lr"],
                "img_per_s": median(
                    item["throughput"] for item in history
                ),
                "peak_mem_mb": result["peak_mem_mb"],
                "final_val_acc": history[-1]["val_acc"],
                "test_acc": result["test_acc"],
                "total_train_time_s": sum(
                    item["epoch_time_s"] for item in history
                )
            })

            memory_kind = result["memory_kind"]

        valid = [
            row for row in rows
            if row["img_per_s"] is not None
        ]

        if not valid:
            raise RuntimeError("All batch-size experiments failed.")

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

        batch_sizes = [
            row["batch_size"] for row in valid
        ]

        metrics = [
            ("img_per_s", "Throughput (images/s)"),
            ("peak_mem_mb", f"Peak memory (MB): {memory_kind}"),
            ("final_val_acc", "Final validation accuracy")
        ]

        for ax, (key, title) in zip(axes, metrics):
            values = [row[key] for row in valid]

            ax.plot(batch_sizes, values, "o-")
            ax.set_xscale("log", base=2)
            ax.set_xticks(batch_sizes)
            ax.set_xticklabels(batch_sizes)
            ax.set_xlabel("Batch size")
            ax.set_title(title)
            ax.grid(alpha=0.3)

        lr_note = (
            "Linear LR scaling enabled"
            if studies.get("batch_scale_lr")
            else "Same learning rate for all batches"
        )

        fig.suptitle("Batch-size comparison")
        fig.tight_layout()
        fig.savefig(out / "batch_size_study.png", dpi=150)
        plt.close(fig)

        fastest = max(
            valid,
            key=lambda row: row["img_per_s"]
        )

        best_accuracy = max(
            valid,
            key=lambda row: row["final_val_acc"]
        )

        notes = (
            f"Fastest batch size: **{fastest['batch_size']}**, "
            f"with {fastest['img_per_s']:.2f} images/second.\n\n"
            f"Best validation accuracy: **{best_accuracy['batch_size']}**, "
            f"with {best_accuracy['final_val_acc']:.4f}.\n\n"
            f"{lr_note}.\n"
        )

        write_csv(rows, out / "batch_size_study.csv")

        summary = (
            "## Task 4 — Batch-size study\n\n"
            f"Memory measurement: {memory_kind}.\n\n"
            f"Throughput uses the median of {studies['batch_epochs']} epochs.\n\n"
            + markdown_table(rows)
            + "\n" + notes
            + "\n![Batch size study](batch_size_study.png)\n"
        )

        (out / "summary.md").write_text(
            summary,
            encoding="utf-8"
        )

        mlflow.log_artifacts(str(out))

    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
