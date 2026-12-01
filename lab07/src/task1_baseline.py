import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (EnergyMeter, build_baseline, build_loaders, count_macs, count_params, disk_sizes,
                    evaluate, fit, get_config, markdown_table, measure_latency, models_dir,
                    results_dir, save_model, set_seed, write_csv)


def main():
    cfg = get_config("Lab 7 Task 1: oversized baseline CNN")
    out = results_dir("task1_baseline")
    b = cfg["baseline"]

    set_seed(cfg["seed"])
    train_loader, val_loader, test_loader = build_loaders(cfg)
    model = build_baseline(cfg)
    print(f"Baseline parameters: {count_params(model):,}")

    with EnergyMeter(cfg) as energy:
        history = fit(model, train_loader, val_loader, b["epochs"], b["lr"], label="baseline")

    _, test_acc = evaluate(model, test_loader)
    save_model(model, models_dir() / "baseline.pt")

    row = {
        "model": "baseline",
        "channels": "-".join(str(c) for c in model.channels),
        "hidden": model.hidden,
        "params": count_params(model),
        "test_acc": test_acc,
        "best_val_acc": max(h["val_acc"] for h in history),
        "epochs": b["epochs"],
        "train_images": b["epochs"] * len(train_loader.dataset),
        "train_time_s": energy.seconds,
        "train_energy_wh": energy.wh,
        "energy_method": energy.method,
    }
    row.update(disk_sizes(model, "baseline"))
    row.update(measure_latency(model, cfg))
    row.update(count_macs(model))

    write_csv(history, out / "history.csv")
    write_csv([row], out / "baseline.csv")

    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], "o-", label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], "s-", label="validation")
    axes[0].set_title("Loss")
    axes[1].plot(epochs, [h["train_acc"] for h in history], "o-", label="train")
    axes[1].plot(epochs, [h["val_acc"] for h in history], "s-", label="validation")
    axes[1].set_title("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"Oversized baseline CNN ({row['params']:,} parameters)")
    fig.tight_layout()
    fig.savefig(out / "baseline_curves.png", dpi=150)
    plt.close(fig)

    summary = "## Task 1 - Oversized baseline\n\n" + markdown_table([row]) + "\n" + markdown_table(history)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
