import os
import time
import statistics

import torch
import torch.nn as nn


SEED = 42
WARMUP_RUNS = 20
TIMING_RUNS = 5
ITERATIONS = 200


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


def benchmark(function, iterations=ITERATIONS):
    times = []

    for _ in range(TIMING_RUNS):
        start = time.perf_counter()

        for _ in range(iterations):
            function()

        elapsed = time.perf_counter() - start
        times.append(elapsed / iterations)

    return statistics.median(times)


def inspect_computation_graph(model, sample):
    print("\n" + "=" * 60)
    print("1. COMPUTATION GRAPH INSPECTION")
    print("=" * 60)

    output = model(sample)

    print("Output:", output)
    print("Output grad_fn:", output.grad_fn)

    print("\nAutograd graph nodes:")

    node = output.grad_fn
    visited = set()

    def traverse(current, depth=0):
        if current is None or current in visited:
            return

        visited.add(current)

        print(
            "  " * depth
            + current.__class__.__name__
        )

        for next_node, _ in current.next_functions:
            traverse(next_node, depth + 1)

    traverse(node)


def compare_eager_and_traced(model, sample):
    print("\n" + "=" * 60)
    print("2. EAGER VS TRACED EXECUTION")
    print("=" * 60)

    model.eval()

    traced_model = torch.jit.trace(
        model,
        sample
    )

    with torch.no_grad():
        # Warm-up
        for _ in range(WARMUP_RUNS):
            model(sample)
            traced_model(sample)

        eager_time = benchmark(
            lambda: model(sample)
        )

        traced_time = benchmark(
            lambda: traced_model(sample)
        )

    print(f"Eager median per call:  {eager_time * 1000:.6f} ms")
    print(f"Traced median per call: {traced_time * 1000:.6f} ms")

    if traced_time < eager_time:
        print("Traced execution was faster in this measurement.")
    else:
        print("Eager execution was faster in this measurement.")

    print(
        "Note: tracing overhead is excluded; "
        "the model is warmed up before timing."
    )

    return eager_time, traced_time


def inspect_tensor_properties():
    print("\n" + "=" * 60)
    print("3. TENSOR PROPERTIES")
    print("=" * 60)

    tensor = torch.randn(4, 6)
    transposed = tensor.t()

    tensors = {
        "Original": tensor,
        "Transposed view": transposed
    }

    for name, value in tensors.items():
        print(f"\n{name}:")
        print("Shape:", value.shape)
        print("Dtype:", value.dtype)
        print("Device:", value.device)
        print("Contiguous:", value.is_contiguous())
        print("Stride:", value.stride())


def compare_contiguous_performance():
    print("\n" + "=" * 60)
    print("4. CONTIGUOUS VS NON-CONTIGUOUS PERFORMANCE")
    print("=" * 60)

    base = torch.randn(512, 512)

    contiguous = base.contiguous()
    non_contiguous = base.t()

    print("Contiguous tensor:", contiguous.is_contiguous())
    print("Non-contiguous tensor:", non_contiguous.is_contiguous())

    # Same mathematical operation on both layouts.
    with torch.no_grad():
        for _ in range(WARMUP_RUNS):
            contiguous * 2.0
            non_contiguous * 2.0

        contiguous_time = benchmark(
            lambda: contiguous * 2.0
        )

        non_contiguous_time = benchmark(
            lambda: non_contiguous * 2.0
        )

    print(
        f"Contiguous median: "
        f"{contiguous_time * 1000:.6f} ms"
    )

    print(
        f"Non-contiguous median: "
        f"{non_contiguous_time * 1000:.6f} ms"
    )

    print(
        f"Non-contiguous / contiguous ratio: "
        f"{non_contiguous_time / contiguous_time:.3f}x"
    )

    return contiguous_time, non_contiguous_time


def main():
    torch.manual_seed(SEED)

    print("PyTorch version:", torch.__version__)
    print("Device: CPU")

    model = SmallModel()

    sample = torch.randn(1, 2)

    inspect_computation_graph(model, sample)

    eager_time, traced_time = compare_eager_and_traced(
        model,
        sample
    )

    inspect_tensor_properties()

    contiguous_time, non_contiguous_time = (
        compare_contiguous_performance()
    )

    os.makedirs("lab05/results", exist_ok=True)

    with open(
        "lab05/results/pytorch_analysis.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("Lab 5 - PyTorch Framework Analysis\n")
        file.write(f"PyTorch version: {torch.__version__}\n")
        file.write(f"Eager median: {eager_time:.10f} seconds\n")
        file.write(f"Traced median: {traced_time:.10f} seconds\n")
        file.write(
            f"Contiguous median: {contiguous_time:.10f} seconds\n"
        )
        file.write(
            f"Non-contiguous median: "
            f"{non_contiguous_time:.10f} seconds\n"
        )

    print("\nAnalysis results saved to lab05/results/")


if __name__ == "__main__":
    main()
