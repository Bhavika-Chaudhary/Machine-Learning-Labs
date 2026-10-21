
import csv
import time
from pathlib import Path

import torch
from thop import profile
from torchinfo import summary

from lab03.src.models import MLP, CNN, AttentionModel


DEVICE = torch.device("cpu")
RESULTS_DIR = Path("lab03/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)

MODELS = {
    "MLP": MLP,
    "CNN": CNN,
    "Attention": AttentionModel,
}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def hand_calculated_flops():
    # MLP: three linear layers.
    mlp = (
        2 * 784 * 256
        + 2 * 256 * 128
        + 2 * 128 * 10
    )

    # CNN: two convolutional layers and one linear layer.
    cnn_conv1 = 2 * 3 * 3 * 1 * 16 * 28 * 28
    cnn_conv2 = 2 * 3 * 3 * 16 * 32 * 14 * 14
    cnn_linear = 2 * (32 * 7 * 7) * 10
    cnn = cnn_conv1 + cnn_conv2 + cnn_linear

    # Attention: 16 patches, embedding dimension 64.
    seq_len = 16
    d_model = 64
    ff_dim = 128

    patch_projection = 2 * seq_len * 49 * d_model
    qkv_projection = 2 * seq_len * d_model * 3 * d_model
    attention_output_projection = 2 * seq_len * d_model * d_model

    # QK^T and attention-weighted values.
    attention_matrices = 2 * (2 * seq_len**2 * d_model)

    # Two feed-forward linear layers in each encoder layer.
    feed_forward = (
        2 * seq_len * d_model * ff_dim
        + 2 * seq_len * ff_dim * d_model
    )

    encoder_layer = (
        qkv_projection
        + attention_output_projection
        + attention_matrices
        + feed_forward
    )

    attention_classifier = 2 * d_model * 10

    attention = (
        patch_projection
        + 2 * encoder_layer
        + attention_classifier
    )

    return {
        "MLP": mlp,
        "CNN": cnn,
        "Attention": attention,
    }


def measure_latency(model, batch_size, warmup=10, runs=None):
    if runs is None:
        runs = 100 if batch_size == 1 else 20

    model.eval()
    inputs = torch.randn(batch_size, 1, 28, 28, device=DEVICE)

    with torch.inference_mode():
        # Warm-up runs are excluded from timing.
        for _ in range(warmup):
            model(inputs)

        timings_ms = []

        for _ in range(runs):
            start = time.perf_counter()
            model(inputs)
            end = time.perf_counter()

            timings_ms.append((end - start) * 1000)

    timings_ms.sort()
    median_ms = timings_ms[len(timings_ms) // 2]

    return median_ms


def main():
    manual_flops = hand_calculated_flops()
    rows = []

    for name, model_class in MODELS.items():
        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        model = model_class().to(DEVICE).eval()

        # Required parameter summary.
        summary(
            model,
            input_size=(1, 1, 28, 28),
            device="cpu",
            verbose=1,
        )

        params = count_parameters(model)

        # THOP reports its operation estimate; commonly interpreted
        # as MACs for these layers, so compare using a consistent
        # convention when discussing FLOPs.
        macs, thop_params = profile(
            model,
            inputs=(torch.randn(1, 1, 28, 28),),
            verbose=False,
        )

        print(f"Parameter count: {params:,}")
        print(f"THOP parameters: {int(thop_params):,}")
        print(f"Hand-calculated FLOPs per image: {manual_flops[name]:,}")
        print(f"THOP operations (reported): {macs:,.0f}")
        print(f"Approx. 2 x THOP operations: {2 * macs:,.0f}")

        latency_1 = measure_latency(model, batch_size=1)
        latency_128 = measure_latency(model, batch_size=128)

        print(f"Median latency, batch 1: {latency_1:.4f} ms")
        print(f"Median latency, batch 128: {latency_128:.4f} ms")

        rows.append({
            "model": name,
            "parameters": params,
            "hand_flops_per_image": manual_flops[name],
            "thop_reported_operations": int(macs),
            "median_latency_batch1_ms": round(latency_1, 4),
            "median_latency_batch128_ms": round(latency_128, 4),
        })

    output_file = RESULTS_DIR / "profiling_results.csv"

    with output_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
