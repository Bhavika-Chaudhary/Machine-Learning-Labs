
import copy
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import (
    PHASES,
    build_loaders,
    config_from_args,
    get_device,
    get_parser,
    init_mlflow,
    markdown_table,
    median,
    results_dir,
    run_training,
    warmup,
    write_csv
)


def loader_only_throughput(loader):
    start = time.perf_counter()
    samples = 0

    for x, _ in loader:
        samples += x.size(0)

    elapsed = time.perf_counter() - start

    return samples / elapsed


def main():
    args = get_parser("Lab 6 Task 3: DataLoader workers").parse_args()
    base = config_from_args(args)

    base["mlflow"]["log_checkpoints"] = False

    studies = base["studies"]
    out = results_dir("task3_workers")
    device = get_device(base["device"])

    warmup(base)
    init_mlflow(base, "lab6-task3-workers")

    import mlflow

    rows = []

    with mlflow.start_run(run_name="workers-study"):
        mlflow.log_param("cpu_count", os.cpu_count())

        for workers in studies["workers"]:
            cfg = copy.deepcopy(base)

            cfg["data"]["num_workers"] = workers
            cfg["train"]["epochs"] = studies["workers_epochs"]

            result = run_training(
                cfg,
                run_name=f"workers-{workers}",
                nested=True,
                tags={
                    "task": "3-workers",
                    "num_workers": workers
                }
            )

            history = result["history"]

            train_loader = build_loaders(cfg, device)[0]

            loader_speed = median(
                loader_only_throughput(train_loader)
                for _ in range(studies["workers_epochs"])
            )

            row = {
                "num_workers": workers,
                "train_img_per_s": median(
                    item["throughput"] for item in history
                ),
                "loader_only_img_per_s": loader_speed,
                "epoch_time_s": median(
                    item["epoch_time_s"] for item in history
                ),
                "repeats": len(history)
            }

            for phase in PHASES:
                row[f"{phase}_%"] = median(
                    100 * item[f"time_{phase}_s"]
                    / item["epoch_time_s"]
                    for item in history
                )

            row["bottleneck"] = (
                "Data loading"
                if row["data_loading_%"] > 30
                else "Compute"
            )

            rows.append(row)

            print(
                f"Workers: {workers} | "
                f"Training: {row['train_img_per_s']:.2f} img/s | "
                f"DataLoader: {loader_speed:.2f} img/s"
            )

        fastest = max(
            rows,
            key=lambda row: row["train_img_per_s"]
        )

        first_good = next(
            (
                row for row in rows
                if row["train_img_per_s"]
                >= 0.95 * fastest["train_img_per_s"]
            ),
            fastest
        )

        conclusion = (
            f"Fastest setting: **{fastest['num_workers']} workers**, "
            f"with {fastest['train_img_per_s']:.2f} images/second.\n\n"
            f"The first setting within 5% of the fastest is "
            f"{first_good['num_workers']} workers.\n\n"
            f"With zero workers, data loading accounts for "
            f"{rows[0]['data_loading_%']:.2f}% of the epoch.\n\n"
            f"Logical CPU cores: {os.cpu_count()}.\n"
        )

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        x = list(range(len(rows)))
        worker_values = [row["num_workers"] for row in rows]

        axes[0].plot(
            x,
            [row["train_img_per_s"] for row in rows],
            "o-",
            label="Training"
        )

        axes[0].plot(
            x,
            [row["loader_only_img_per_s"] for row in rows],
            "s--",
            label="DataLoader only"
        )

        axes[0].set_xticks(x, worker_values)
        axes[0].set_xlabel("Number of workers")
        axes[0].set_ylabel("Images per second")
        axes[0].set_title("Throughput")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        bottom = [0.0] * len(rows)

        for phase in PHASES:
            values = [
                row[f"{phase}_%"]
                for row in rows
            ]

            axes[1].bar(
                x,
                values,
                bottom=bottom,
                label=phase
            )

            bottom = [
                a + b for a, b in zip(bottom, values)
            ]

        axes[1].set_xticks(x, worker_values)
        axes[1].set_xlabel("Number of workers")
        axes[1].set_ylabel("Epoch time (%)")
        axes[1].set_title("Time distribution")
        axes[1].legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(out / "workers_study.png", dpi=150)
        plt.close(fig)

        write_csv(rows, out / "workers_study.csv")

        summary = (
            "## Task 3 — DataLoader worker study\n\n"
            f"Median of {studies['workers_epochs']} epochs per setting.\n\n"
            + markdown_table(rows)
            + "\n" + conclusion
            + "\n![Worker study](workers_study.png)\n"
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
