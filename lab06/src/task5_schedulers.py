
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


SCHED_NAMES = {
    "step": "StepLR",
    "cosine": "CosineAnnealingLR",
    "plateau": "ReduceLROnPlateau"
}

COLORS = {
    "step": "#4C72B0",
    "cosine": "#55A868",
    "plateau": "#C44E52"
}

STYLES = {
    "sgd": "-",
    "adam": "--"
}


def main():
    args = get_parser("Lab 6 Task 5: Optimizer study").parse_args()
    base = config_from_args(args)

    base["mlflow"]["log_checkpoints"] = False

    studies = base["studies"]
    out = results_dir("task5_schedulers")

    warmup(base)
    init_mlflow(base, "lab6-task5-schedulers")

    import mlflow

    rows = []
    curves = {}

    with mlflow.start_run(run_name="scheduler-optimizer-study"):

        for optimizer_name in studies["optimizers"]:
            for scheduler_name in studies["schedulers"]:

                cfg = copy.deepcopy(base)
                train_cfg = cfg["train"]

                train_cfg["optimizer"] = optimizer_name
                train_cfg["scheduler"] = scheduler_name
                train_cfg["epochs"] = studies["sched_epochs"]

                train_cfg["lr"] = (
                    studies["adam_lr"]
                    if optimizer_name == "adam"
                    else studies["sgd_lr"]
                )

                run_name = f"{optimizer_name}-{scheduler_name}"

                result = run_training(
                    cfg,
                    run_name=run_name,
                    nested=True,
                    tags={
                        "task": "5-schedulers",
                        "optimizer": optimizer_name,
                        "scheduler": scheduler_name
                    }
                )

                history = result["history"]
                curves[(optimizer_name, scheduler_name)] = history

                best = max(
                    history,
                    key=lambda row: row["val_acc"]
                )

                rows.append({
                    "optimizer": optimizer_name,
                    "scheduler": SCHED_NAMES[scheduler_name],
                    "start_lr": train_cfg["lr"],
                    "final_lr": history[-1]["lr"],
                    "final_train_loss": history[-1]["train_loss"],
                    "final_val_acc": history[-1]["val_acc"],
                    "best_val_acc": best["val_acc"],
                    "best_epoch": best["epoch"],
                    "test_acc": result["test_acc"],
                    "median_epoch_time_s": median(
                        row["epoch_time_s"] for row in history
                    )
                })

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

        for (optimizer_name, scheduler_name), history in curves.items():
            epochs = [row["epoch"] for row in history]

            label = (
                f"{optimizer_name.upper()} + "
                f"{SCHED_NAMES[scheduler_name]}"
            )

            style = {
                "color": COLORS[scheduler_name],
                "linestyle": STYLES[optimizer_name],
                "marker": "o",
                "markersize": 3,
                "label": label
            }

            axes[0].plot(
                epochs,
                [row["val_acc"] for row in history],
                **style
            )

            axes[1].plot(
                epochs,
                [row["train_loss"] for row in history],
                **style
            )

            axes[2].plot(
                epochs,
                [row["lr"] for row in history],
                **style
            )

        titles = [
            "Validation accuracy",
            "Training loss",
            "Learning rate"
        ]

        for ax, title in zip(axes, titles):
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.3)

        axes[2].set_yscale("log")
        axes[0].legend(fontsize=7)

        fig.suptitle("Optimizer and scheduler comparison")
        fig.tight_layout()
        fig.savefig(out / "schedulers_study.png", dpi=150)
        plt.close(fig)

        winner = max(
            rows,
            key=lambda row: row["test_acc"]
        )

        notes = (
            f"Best combination: **{winner['optimizer']} + "
            f"{winner['scheduler']}**.\n\n"
            f"Test accuracy: {winner['test_acc']:.4f}.\n\n"
            "All combinations used the same epoch budget.\n"
        )

        write_csv(rows, out / "schedulers_study.csv")

        summary = (
            "## Task 5 — Optimizer and scheduler comparison\n\n"
            f"Epoch budget: {studies['sched_epochs']}.\n\n"
            + markdown_table(rows)
            + "\n" + notes
            + "\n![Scheduler comparison](schedulers_study.png)\n"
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
