
import torch
import torch.nn as nn


class MLP(nn.Module):
    """Flattened-image multilayer perceptron."""

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


class CNN(nn.Module):
    """Two convolutional blocks followed by a classifier."""

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.classifier = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)


class AttentionModel(nn.Module):
    """Image patches processed by a Transformer encoder."""

    def __init__(self):
        super().__init__()

        self.patch_projection = nn.Linear(7 * 7, 64)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        # [B, 1, 28, 28] -> [B, 1, 4, 4, 7, 7]
        patches = x.unfold(2, 7, 7).unfold(3, 7, 7)

        # Rearrange into 16 patches, each containing 49 pixels.
        patches = patches.permute(0, 2, 3, 1, 4, 5)
        patches = patches.reshape(x.shape[0], 16, 49)

        # Project each patch to a 64-dimensional embedding.
        x = self.patch_projection(patches)

        # Process the sequence of patches with the Transformer.
        x = self.encoder(x)

        # Mean-pool the 16 patch representations.
        x = x.mean(dim=1)

        return self.classifier(x)


if __name__ == "__main__":
    models = {
        "MLP": MLP(),
        "CNN": CNN(),
        "Attention": AttentionModel()
    }

    for name, model in models.items():
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )

        output = model(torch.randn(2, 1, 28, 28))

        print(f"{name}:")
        print(f"  Output shape: {tuple(output.shape)}")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
