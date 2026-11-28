
import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import (
    config_from_args,
    get_parser,
    init_mlflow,
    markdown_table,
    results_dir,
    run_training,
    write_csv
)


def main():
    args = get_parser("Lab 6 Task 7: Resume training").parse_args()
    base = config_from_args(args)

    base["mlflow"]["log_checkpoints"] = False

    studies = base["studies"]
    out = results_dir("task7_resume")

    stop_epoch = studies["resume_interrupt_epoch"]
    total_epochs = studies["resume_total_epochs"]

    cfg = copy.deepcopy(base)
    cfg["train"]["epochs"] = total_epochs
    cfg["experiment_name"] = "lab6-task7-resume"

    init_mlflow(cfg)

    print("\n1. Training reference model")

    reference = run_training(
        cfg,
        run_name="resume-reference",
        tags={
            "task": "7-resume",
            "role": "reference"
        }
    )

    print(f"\n2. Interrupting after epoch {stop_epoch}")

    interrupted_cfg = copy.deepcopy(cfg)
    interrupted_cfg["train"]["stop_after_epoch"] = stop_epoch

    run_training(
        interrupted_cfg,
        run_name="resume-interrupted",
        tags={
            "task": "7-resume",
            "role": "interrupted"
        }
    )

    checkpoint = (
        interrupted_cfg["checkpoint"]["dir"]
    )

    from pipeline import lab_path

    checkpoint_path = (
        lab_path(checkpoint)
        / "resume-interrupted"
        / "last.pt"
    )

    print(f"\n3. Resuming from {checkpoint_path}")

    resumed = run_training(
        cfg,
        run_name="resume-interrupted",
        resume_from=checkpoint_path
    )

    reference_history = reference["history"]
    resumed_history = resumed["history"]

    rows = []

    for ref, res in zip(reference_history, resumed_history):
        rows.append({
            "epoch": ref["epoch"],
            "segment": (
                "Before interruption"
                if ref["epoch"] <= stop_epoch
                else "After resume"
            ),
            "ref_train_loss": ref["train_loss"],
            "resumed_train_loss": res["train_loss"],
            "ref_val_acc": ref["val_acc"],
            "resumed_val_acc": res["val_acc"],
            "abs_diff_val_acc": abs(
                ref["val_acc"] - res["val_acc"]
            ),
            "ref_lr": ref["lr"],
            "resumed_lr": res["lr"]
        })

    max_diff = max(
        row["abs_diff_val_acc"]
        for row in rows
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    metrics = [
        ("train_loss", "Training loss"),
        ("val_acc", "Validation accuracy"),
        ("lr", "Learning rate")
    ]

    for ax, (key, title) in zip(axes, metrics):
        epochs = [
            row["epoch"] for row in reference_history
        ]

        ax.plot(
            epochs,
            [row[key] for row in reference_history],
            "o-",
            label="Reference"
        )

        ax.plot(
            epochs,
            [row[key] for row in resumed_history],
            "s--",
            label="Interrupted and resumed"
        )

        ax.axvline(
            stop_epoch,
            color="black",
            linestyle=":"
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Checkpoint and resume comparison")
    fig.tight_layout()
    fig.savefig(out / "resume_curves.png", dpi=150)
    plt.close(fig)

    notes = (
        f"Training was interrupted after epoch {stop_epoch} "
        f"and resumed from the saved checkpoint.\n\n"
        f"Maximum validation accuracy difference between "
        f"the reference and resumed runs: **{max_diff:.6f}**.\n\n"
        "The checkpoint stores model weights, optimizer state, "
        "scheduler state, epoch number, training history and "
        "random-number generator states.\n"
    )

    write_csv(rows, out / "resume_comparison.csv")

    summary = (
        "## Task 7 — Interrupt and resume\n\n"
        + markdown_table(rows)
        + "\n" + notes
        + "\n![Resume curves](resume_curves.png)\n"
    )

    (out / "summary.md").write_text(
        summary,
        encoding="utf-8"
    )

    import mlflow

    with mlflow.start_run(run_id=resumed["run_id"]):
        mlflow.log_metric(
            "max_abs_diff_val_acc_vs_reference",
            max_diff
        )

        mlflow.log_artifacts(
            str(out),
            artifact_path="comparison"
        )

    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
