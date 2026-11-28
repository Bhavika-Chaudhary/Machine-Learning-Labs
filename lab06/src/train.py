
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import (
    config_from_args,
    get_parser,
    load_checkpoint,
    markdown_table,
    mlflow_ui_command,
    results_dir,
    run_training,
    write_csv
)


def save_results(result):
    out = results_dir("task1_train")

    history = result["history"]
    name = result["run_name"]

    write_csv(history, out / f"{name}_history.csv")

    epochs = [row["epoch"] for row in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(
        epochs,
        [row["train_loss"] for row in history],
        "o-",
        label="Train"
    )
    axes[0].plot(
        epochs,
        [row["val_loss"] for row in history],
        "s-",
        label="Validation"
    )
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(
        epochs,
        [row["train_acc"] for row in history],
        "o-",
        label="Train"
    )
    axes[1].plot(
        epochs,
        [row["val_acc"] for row in history],
        "s-",
        label="Validation"
    )
    axes[1].set_title("Accuracy")
    axes[1].legend()

    axes[2].plot(
        epochs,
        [row["lr"] for row in history],
        "o-"
    )
    axes[2].set_title("Learning rate")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)

    fig.suptitle(f"Training results: {name}")
    fig.tight_layout()
    fig.savefig(out / f"{name}_curves.png", dpi=150)
    plt.close(fig)

    columns = [
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "lr",
        "throughput",
        "epoch_time_s"
    ]

    test_acc = (
        f"{result['test_acc']:.4f}"
        if result["test_acc"] is not None
        else "Not completed"
    )

    summary = (
        f"## Task 1 — Training pipeline\n\n"
        f"Run: `{name}`\n\n"
        f"Device: `{result['device']}`\n\n"
        f"Parameters: {result['num_params']:,}\n\n"
        f"Test accuracy: **{test_acc}**\n\n"
        f"Best validation accuracy: **{result['best_val_acc']:.4f}**\n\n"
        + markdown_table(
            [
                {column: row[column] for column in columns}
                for row in history
            ]
        )
        + f"\n![Training curves]({name}_curves.png)\n"
    )

    if name == "baseline" or not (out / "summary.md").exists():
        (out / "summary.md").write_text(
            summary,
            encoding="utf-8"
        )


def main():
    parser = get_parser("Lab 6 Task 1")
    parser.add_argument("--resume", default=None)

    args = parser.parse_args()

    if args.resume:
        cfg = load_checkpoint(args.resume)["config"]
        cfg["train"]["stop_after_epoch"] = None
    else:
        cfg = config_from_args(args)

    result = run_training(
        cfg,
        resume_from=args.resume,
        tags={"task": "1-train"}
    )

    save_results(result)

    print(f"\nMLflow run ID: {result['run_id']}")
    print(f"Checkpoints: {result['checkpoint_dir']}")
    print(f"\nMLflow UI command:\n{mlflow_ui_command(cfg)}")


if __name__ == "__main__":
    main()
