
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


BATCH_SIZE = 128
SEED = 42


def get_data_loaders(data_dir="data"):
    # Convert images to tensors and normalize them.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    # Download/load the official Fashion-MNIST training dataset.
    full_train = datasets.FashionMNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )

    # Load the official test dataset separately.
    test_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )

    # Split the 60,000 training examples into 55,000 and 5,000.
    generator = torch.Generator().manual_seed(SEED)

    train_dataset, val_dataset = random_split(
        full_train,
        [55000, 5000],
        generator=generator
    )

    # Use a seeded generator to make training shuffling reproducible.
    train_generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_data_loaders()

    images, labels = next(iter(train_loader))

    print("Training examples:", len(train_loader.dataset))
    print("Validation examples:", len(val_loader.dataset))
    print("Test examples:", len(test_loader.dataset))
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
