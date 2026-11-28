
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "torch",
    "torchvision",
    "mlflow",
    "psutil",
    "PyYAML"
]


def main():
    lines = [
        f"Python version: {sys.version.split()[0]}",
        f"Platform: {platform.platform()}"
    ]

    for package in PACKAGES:
        try:
            lines.append(
                f"{package}: {version(package)}"
            )
        except PackageNotFoundError:
            lines.append(
                f"{package}: NOT INSTALLED"
            )

    try:
        import torch

        lines.append(
            f"CUDA available: {torch.cuda.is_available()}"
        )

        if torch.cuda.is_available():
            lines.append(
                f"GPU: {torch.cuda.get_device_name(0)}"
            )

        lines.append(
            f"CPU threads: {torch.get_num_threads()}"
        )

    except ImportError:
        pass

    output = "\n".join(lines)

    print(output)

    path = (
        Path(__file__).resolve().parent.parent
        / "results"
        / "versions.txt"
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output + "\n", encoding="utf-8")

    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
