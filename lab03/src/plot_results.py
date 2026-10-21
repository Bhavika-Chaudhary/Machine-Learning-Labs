
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS = Path("lab03/results")

training = pd.read_csv(RESULTS / "training_results.csv")
profiling = pd.read_csv(RESULTS / "profiling_results.csv")

# Combine training accuracy and parameter counts.
results = training.merge(
    profiling,
    on="model",
    suffixes=("_train", "_profile")
)

# Plot 1: Accuracy against parameter count.
plt.figure(figsize=(8, 5))

for _, row in results.iterrows():
    plt.scatter(row["parameters_profile"], row["test_accuracy"],
                s=90, label=row["model"])
    plt.annotate(
        row["model"],
        (row["parameters_profile"], row["test_accuracy"]),
        xytext=(6, 6),
        textcoords="offset points"
    )

plt.xlabel("Trainable parameters")
plt.ylabel("Test accuracy (%)")
plt.title("Fashion-MNIST: Accuracy vs. Model Size")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS / "accuracy_vs_parameters.png", dpi=200)
plt.close()

# Plot 2: Accuracy against single-image inference latency.
plt.figure(figsize=(8, 5))

for _, row in results.iterrows():
    latency = row["median_latency_batch1_ms"]
    plt.scatter(latency, row["test_accuracy"], s=90, label=row["model"])
    plt.annotate(
        row["model"],
        (latency, row["test_accuracy"]),
        xytext=(6, 6),
        textcoords="offset points"
    )

plt.xlabel("Median inference latency, batch size 1 (ms)")
plt.ylabel("Test accuracy (%)")
plt.title("Fashion-MNIST: Accuracy vs. Inference Latency")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS / "accuracy_vs_latency.png", dpi=200)
plt.close()

# Save a compact comparison table.
comparison = results[[
    "model",
    "parameters_profile",
    "hand_flops_per_image",
    "thop_reported_operations",
    "median_latency_batch1_ms",
    "median_latency_batch128_ms",
    "test_accuracy",
    "training_seconds"
]].rename(columns={"parameters_profile": "parameters"})

comparison.to_csv(RESULTS / "comparison.csv", index=False)

print("Plots and comparison table saved:")
print(RESULTS / "accuracy_vs_parameters.png")
print(RESULTS / "accuracy_vs_latency.png")
print(RESULTS / "comparison.csv")
print(comparison.to_string(index=False))
