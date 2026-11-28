
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.profiler import ProfilerActivity, profile

from pipeline import (
    PHASES,
    build_everything,
    config_params,
    config_from_args,
    get_parser,
    init_mlflow,
    markdown_table,
    results_dir,
    train_one_epoch,
    write_csv
)


LABELS = {
    "data_loading": "Data loading",
    "forward": "Forward pass",
    "backward": "Backward pass",
    "optimizer_step": "Optimizer step"
}


def main():
    args = get_parser("Lab 6 Task 2: Profiling").parse_args()
    cfg = config_from_args(args)

    out = results_dir("task2_profile")
    parts = build_everything(cfg)

    device = parts["device"]
    model = parts["model"]
    optimizer = parts["optimizer"]
    loader = parts["train_loader"]

    warmup_steps = cfg["studies"]["warmup_steps"]

    if warmup_steps:
        train_one_epoch(
            model,
            loader,
            optimizer,
            device,
            max_steps=warmup_steps
        )

    activities = [ProfilerActivity.CPU]

    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    print(f"Profiling one epoch on {device}")

    with profile(
        activities=activities,
        record_shapes=False,
        profile_memory=False
    ) as prof:
        stats = train_one_epoch(
            model,
            loader,
            optimizer,
            device,
            profiler=prof
        )

    profiler_times = dict.fromkeys(PHASES, 0.0)

    for event in prof.key_averages():
        if event.key in profiler_times:
            profiler_times[event.key] = event.cpu_time_total / 1000

    epoch_ms = stats["time"] * 1000

    rows = []

    for phase in PHASES:
        timer_ms = stats[f"time_{phase}"] * 1000

        rows.append({
            "phase": LABELS[phase],
            "profiler_ms": profiler_times[phase],
            "timer_ms": timer_ms,
            "share_of_epoch_%": 100 * timer_ms / epoch_ms
        })

    other_ms = epoch_ms - sum(
        stats[f"time_{phase}"] * 1000
        for phase in PHASES
    )

    rows.append({
        "phase": "Other",
        "profiler_ms": None,
        "timer_ms": other_ms,
        "share_of_epoch_%": 100 * other_ms / epoch_ms
    })

    rows.append({
        "phase": "TOTAL",
        "profiler_ms": None,
        "timer_ms": epoch_ms,
        "share_of_epoch_%": 100.0
    })

    write_csv(rows, out / "profile_breakdown.csv")

    sort_keys = (
        ["cuda_time_total", "cpu_time_total"]
        if device.type == "cuda"
        else ["cpu_time_total"]
    )

    profiler_table = None

    for key in sort_keys:
        try:
            profiler_table = prof.key_averages().table(
                sort_by=key,
                row_limit=40
            )
            break
        except (ValueError, KeyError):
            continue

    (out / "profiler_top_ops.txt").write_text(
        profiler_table or "",
        encoding="utf-8"
    )

    if cfg["studies"].get("profile_export_trace", False):
        prof.export_chrome_trace(str(out / "trace.json"))

    fig, ax = plt.subplots(figsize=(8, 4))

    names = [row["phase"] for row in rows[:5]]
    values = [row["share_of_epoch_%"] for row in rows[:5]]

    bars = ax.barh(names, values)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)

    ax.set_xlabel("Share of epoch time (%)")
    ax.set_title("Training time breakdown")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out / "profile_breakdown.png", dpi=150)
    plt.close(fig)

    biggest = max(
        rows[:4],
        key=lambda row: row["share_of_epoch_%"]
    )

    summary = (
        "## Task 2 — Training profiler\n\n"
        f"Device: `{device}`\n\n"
        f"Batch size: {cfg['train']['batch_size']}\n\n"
        f"Workers: {cfg['data']['num_workers']}\n\n"
        f"Epoch time: {stats['time']:.2f} seconds\n\n"
        f"Throughput: {stats['throughput']:.2f} images/second\n\n"
        + markdown_table(rows)
        + f"\nLargest time share: **{biggest['phase']}** "
        f"({biggest['share_of_epoch_%']:.2f}%).\n\n"
        "![Profile breakdown](profile_breakdown.png)\n"
    )

    (out / "summary.md").write_text(
        summary,
        encoding="utf-8"
    )

    init_mlflow(cfg, "lab6-task2-profile")

    import mlflow

    with mlflow.start_run(run_name="profile-one-epoch"):
        mlflow.log_params(config_params(cfg))

        mlflow.log_metrics({
            f"share_{phase}_pct": row["share_of_epoch_%"]
            for phase, row in zip(PHASES, rows)
        })

        mlflow.log_metrics({
            "epoch_time_s": stats["time"],
            "throughput": stats["throughput"]
        })

        mlflow.log_artifacts(str(out))

    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
