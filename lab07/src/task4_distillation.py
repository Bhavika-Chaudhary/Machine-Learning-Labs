import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (EnergyMeter, build_loaders, build_student, count_macs, count_params, disk_sizes,
                    evaluate, fit, get_config, load_model, markdown_table, measure_latency, models_dir,
                    read_csv, results_dir, save_model, set_seed, write_csv)


def main():
    cfg = get_config("Lab 7 Task 4: knowledge distillation")
    out = results_dir("task4_distillation")
    s = cfg["student"]
    d = cfg["distillation"]

    set_seed(cfg["seed"])
    train_loader, val_loader, test_loader = build_loaders(cfg)
    teacher = load_model(models_dir() / "baseline.pt")
    teacher.eval()
    _, teacher_acc = evaluate(teacher, test_loader)

    runs = {}
    rows = []
    for name, use_teacher in [("student_plain", False), ("student_distilled", True)]:
        set_seed(cfg["seed"])
        train_loader, val_loader, test_loader = build_loaders(cfg)
        student = build_student(cfg)
        with EnergyMeter(cfg) as energy:
            history = fit(student, train_loader, val_loader, s["epochs"], s["lr"],
                          teacher=teacher if use_teacher else None,
                          temperature=d["temperature"], alpha=d["alpha"], label=name)
        _, test_acc = evaluate(student, test_loader)
        save_model(student, models_dir() / f"{name}.pt")
        runs[name] = history

        row = {
            "model": name,
            "teacher_used": use_teacher,
            "params": count_params(student),
            "test_acc": test_acc,
            "best_val_acc": max(h["val_acc"] for h in history),
            "epochs": s["epochs"],
            "train_images": s["epochs"] * len(train_loader.dataset),
            "train_time_s": energy.seconds,
            "train_energy_wh": energy.wh,
        }
        row.update(disk_sizes(student, name))
        row.update(measure_latency(student, cfg))
        row.update(count_macs(student))
        rows.append(row)

    base = read_csv(results_dir("task1_baseline") / "baseline.csv")[0]
    teacher_row = {
        "model": "teacher (baseline)",
        "teacher_used": "",
        "params": int(base["params"]),
        "test_acc": teacher_acc,
        "best_val_acc": float(base["best_val_acc"]),
        "epochs": int(base["epochs"]),
        "train_images": int(base["train_images"]),
        "train_time_s": float(base["train_time_s"]),
        "train_energy_wh": float(base["train_energy_wh"]),
        "size_dense_kb": float(base["size_dense_kb"]),
        "size_sparse_coo_kb": float(base["size_sparse_coo_kb"]),
        "size_gzip_kb": float(base["size_gzip_kb"]),
        "latency_b1_ms": float(base["latency_b1_ms"]),
        "latency_b128_ms": float(base["latency_b128_ms"]),
        "macs_dense": int(base["macs_dense"]),
        "macs_effective": int(base["macs_effective"]),
    }
    rows = [teacher_row] + rows

    history_rows = []
    for name, history in runs.items():
        for h in history:
            history_rows.append({"model": name, **h})
    write_csv(rows, out / "distillation.csv")
    write_csv(history_rows, out / "history.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, history in runs.items():
        epochs = [h["epoch"] for h in history]
        axes[0].plot(epochs, [h["val_acc"] for h in history], "o-", label=name)
    axes[0].axhline(teacher_acc, color="gray", linestyle="--", label="teacher (test)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation accuracy")
    axes[0].set_title("Student training")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    labels = [r["model"] for r in rows]
    axes[1].bar(labels, [r["test_acc"] for r in rows], color=["gray", "#4C72B0", "#C44E52"])
    axes[1].set_ylim(min(r["test_acc"] for r in rows) - 0.02, max(r["test_acc"] for r in rows) + 0.01)
    axes[1].set_title("Test accuracy")
    axes[2].bar(labels, [r["params"] / 1000 for r in rows], color=["gray", "#4C72B0", "#C44E52"])
    axes[2].set_title("Parameters (thousands)")
    for ax in axes[1:]:
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Knowledge distillation (T={d['temperature']}, alpha={d['alpha']})")
    fig.tight_layout()
    fig.savefig(out / "distillation.png", dpi=150)
    plt.close(fig)

    columns = ["model", "params", "test_acc", "best_val_acc", "size_dense_kb", "latency_b1_ms",
               "latency_b128_ms", "macs_dense", "train_time_s", "train_energy_wh"]
    summary = "## Task 4 - Distillation\n\n" + markdown_table(rows, columns)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
