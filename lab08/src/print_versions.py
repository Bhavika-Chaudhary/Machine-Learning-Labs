import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGES = [
    "numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn", "torch", "torchvision",
    "torchinfo", "thop", "onnx", "onnxruntime", "mlflow", "memory-profiler", "psutil", "codecarbon",
    "fastapi", "uvicorn", "pytest", "httpx", "locust", "requests", "pyarrow", "joblib", "tqdm",
    "PyYAML",
]


def main():
    lines = [f"Python {sys.version.split()[0]} ({platform.platform()})"]
    for pkg in PACKAGES:
        try:
            lines.append(f"{pkg}=={version(pkg)}")
        except PackageNotFoundError:
            lines.append(f"{pkg}: NOT INSTALLED")
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        lines.append(f"torch CUDA available: {torch.cuda.is_available()} (GPU: {gpu})")
        lines.append(f"torch CPU threads: {torch.get_num_threads()}")
    except ImportError:
        pass
    text = "\n".join(lines)
    print(text)
    out = Path(__file__).resolve().parent.parent / "results" / "versions.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
