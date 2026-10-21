
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam

from lab03.src.data import get_data_loaders
from lab03.src.models import MLP, CNN, AttentionModel


SEED = 42
EPOCHS = 5
LEARNING_RATE = 1e-3
DEVICE = torch.device("cpu")

RESULTS_DIR = Path("lab03/results")
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


def train_model(name, model_class, train_loader, val_loader, test_loader):
    # Reset the seed before initializing each model.
    torch.manual_seed(SEED)

    model = model_class().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_accuracy = -1.0
    best_state = None
    history = []

    print(f"\n{'=' * 55}")
    print(f"Training {name}")
    print(f"{'=' * 55}")

    start_time = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        train_loss = running_loss / total
        val_loss, val_accuracy = evaluate(
            model, val_loader, criterion
        )

        history.append({
            "model": name,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val accuracy: {val_accuracy:.2f}%"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    training_seconds = time.perf_counter() - start_time

    # Evaluate the best validation checkpoint on the test set.
    model.load_state_dict(best_state)
    test_loss, test_accuracy = evaluate(
        model, test_loader, criterion
    )

    checkpoint_path = CHECKPOINT_DIR / f"{name.lower()}_best.pt"
    torch.save(model.state_dict(), checkpoint_path)

    print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")
    print(f"Training time: {training_seconds:.1f} seconds")
    print(f"Checkpoint saved: {checkpoint_path}")

    result = {
        "model": name,
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "best_val_accuracy": best_val_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "training_seconds": training_seconds,
    }

    return history, result


def main():
    torch.manual_seed(SEED)

    train_loader, val_loader, test_loader = get_data_loaders()

    models = [
        ("MLP", MLP),
        ("CNN", CNN),
        ("Attention", AttentionModel),
    ]

    all_history = []
    all_results = []

    for name, model_class in models:
        history, result = train_model(
            name,
            model_class,
            train_loader,
            val_loader,
            test_loader,
        )

        all_history.extend(history)
        all_results.append(result)

    history_path = RESULTS_DIR / "training_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_history[0].keys(),
        )
        writer.writeheader()
        writer.writerows(all_history)

    results_path = RESULTS_DIR / "training_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(all_results)

    print("\nTraining complete.")
    print(f"History: {history_path}")
    print(f"Summary: {results_path}")


if __name__ == "__main__":
    main()
