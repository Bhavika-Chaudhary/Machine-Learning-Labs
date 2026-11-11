import os
import sys
import time
import statistics

import numpy as np
import torch
import torch.nn as nn

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(
    0,
    os.path.dirname(os.path.abspath(__file__))
)

from autograd_engine import Value


# Reproducibility
SEED = 42
RUNS = 5
EPOCHS = 15
LEARNING_RATE = 0.03
SAMPLES = 160


def prepare_data():
    X, y = make_moons(
        n_samples=SAMPLES,
        noise=0.20,
        random_state=SEED
    )

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    return X_train, y_train


def initialize_custom_parameters():
    rng = np.random.default_rng(SEED)

    # First layer: 2 inputs -> 8 neurons
    W1 = [
        [
            Value(rng.normal(0, 0.5))
            for _ in range(2)
        ]
        for _ in range(8)
    ]

    b1 = [Value(0.0) for _ in range(8)]

    # Second layer: 8 neurons -> 1 output
    W2 = [
        Value(rng.normal(0, 0.5))
        for _ in range(8)
    ]

    b2 = Value(0.0)

    return W1, b1, W2, b2


def custom_forward(x, W1, b1, W2, b2):
    hidden = []

    for neuron in range(8):
        activation = b1[neuron]

        for feature in range(2):
            activation = (
                activation + W1[neuron][feature] * x[feature]
            )

        hidden.append(activation.sigmoid())

    output = b2

    for neuron in range(8):
        output = output + W2[neuron] * hidden[neuron]

    return output.sigmoid()


def custom_training(X, y):
    W1, b1, W2, b2 = initialize_custom_parameters()

    parameters = (
        [p for row in W1 for p in row]
        + b1
        + W2
        + [b2]
    )

    start = time.perf_counter()

    for epoch in range(EPOCHS):
        total_loss = 0.0

        for x, target in zip(X, y):
            prediction = custom_forward(
                x, W1, b1, W2, b2
            )

            # Binary cross-entropy.
            # Sigmoid keeps prediction between 0 and 1.
            eps = 1e-7
            p = prediction * (1 - 2 * eps) + eps

            loss = -(
                target * p.log()
                + (1 - target) * (1 - p).log()
            )

            # Backpropagate this sample's loss.
            loss.backward()

            total_loss += loss.data

            # Stochastic gradient descent update.
            with_dummy = None
            for parameter in parameters:
                parameter.data -= (
                    LEARNING_RATE * parameter.grad
                )

        # Gradients are reset by backward() for each sample.
        if (epoch + 1) % 5 == 0:
            print(
                f"Custom epoch {epoch + 1:02d}: "
                f"loss={total_loss / len(X):.4f}"
            )

    elapsed = time.perf_counter() - start

    return elapsed


class TorchMoonModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 8),
            nn.Sigmoid(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


def pytorch_training(X, y):
    torch.manual_seed(SEED)

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y.reshape(-1, 1),
        dtype=torch.float32
    )

    model = TorchMoonModel()

    criterion = nn.BCELoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE
    )

    start = time.perf_counter()

    for epoch in range(EPOCHS):
        total_loss = 0.0

        for i in range(len(X_tensor)):
            prediction = model(X_tensor[i:i + 1])
            loss = criterion(
                prediction,
                y_tensor[i:i + 1]
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 5 == 0:
            print(
                f"PyTorch epoch {epoch + 1:02d}: "
                f"loss={total_loss / len(X_tensor):.4f}"
            )

    elapsed = time.perf_counter() - start

    return elapsed


def main():
    X, y = prepare_data()

    custom_times = []
    torch_times = []

    print("=" * 60)
    print("LAB 5 - make_moons TRAINING")
    print("=" * 60)

    print(f"Training samples: {len(X)}")
    print(f"Architecture: 2 -> 8 -> 1")
    print(f"Epochs: {EPOCHS}")
    print(f"Runs: {RUNS}")

    for run in range(RUNS):
        print(f"\nRun {run + 1}/{RUNS}")

        custom_time = custom_training(X, y)
        torch_time = pytorch_training(X, y)

        custom_times.append(custom_time)
        torch_times.append(torch_time)

        print(f"Custom engine: {custom_time:.4f} seconds")
        print(f"PyTorch:       {torch_time:.4f} seconds")

    custom_median = statistics.median(custom_times)
    torch_median = statistics.median(torch_times)

    print("\n" + "=" * 60)
    print("FINAL TIMING RESULTS")
    print("=" * 60)

    print(f"Custom engine median: {custom_median:.4f} seconds")
    print(f"PyTorch median:       {torch_median:.4f} seconds")

    if custom_median > torch_median:
        print(
            f"PyTorch was {custom_median / torch_median:.2f}x faster."
        )
    else:
        print(
            f"Custom engine was {torch_median / custom_median:.2f}x faster."
        )

    os.makedirs("lab05/results", exist_ok=True)

    with open(
        "lab05/results/training_timings.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("Lab 5 - Training Timing Results\n")
        file.write(f"Custom times: {custom_times}\n")
        file.write(f"PyTorch times: {torch_times}\n")
        file.write(f"Custom median: {custom_median:.6f}\n")
        file.write(f"PyTorch median: {torch_median:.6f}\n")


if __name__ == "__main__":
    main()
