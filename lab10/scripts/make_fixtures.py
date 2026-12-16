import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config

from torchvision.datasets import FashionMNIST


def main():
    data_dir = config.ROOT.parent / "data"
    train = FashionMNIST(str(data_dir), train=True, download=True)
    test = FashionMNIST(str(data_dir), train=False, download=True)

    rng = np.random.default_rng(42)
    test_idx = np.sort(rng.choice(len(test), 1000, replace=False))
    x_test = test.data.numpy()[test_idx].astype(np.uint8)
    y_test = test.targets.numpy()[test_idx].astype(np.int64)
    config.FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.FIXTURES_DIR / "test_1000.npz", x=x_test, y=y_test, idx=test_idx)

    train_idx = rng.choice(len(train), 10000, replace=False)
    ref = train.data.numpy()[train_idx].astype(np.float32) / 255.0
    config.REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.REFERENCE_DIR / "reference_mean_pixel.npy", ref.mean(axis=(1, 2)))

    print("saved", config.FIXTURES_DIR / "test_1000.npz", x_test.shape, np.bincount(y_test))
    print("saved", config.REFERENCE_DIR / "reference_mean_pixel.npy", "mean", ref.mean())


if __name__ == "__main__":
    main()
