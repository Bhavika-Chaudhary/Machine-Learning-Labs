import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REFERENCE_DIR = ROOT / "reference"
FIXTURES_DIR = ROOT / "tests" / "fixtures"
RESULTS_DIR = ROOT / "results"
LOG_DIR = Path(os.getenv("LAB10_LOG_DIR", ROOT / "logs"))
REQUEST_LOG = LOG_DIR / "requests.jsonl"
ALERT_LOG = LOG_DIR / "alerts.jsonl"
MONITOR_LOG = LOG_DIR / "monitor.log"


def find_model_path():
    if os.getenv("MODEL_PATH"):
        return Path(os.environ["MODEL_PATH"])
    for name in ["final_model.onnx", "final_model.pt", "final_model.pth"]:
        candidate = MODELS_DIR / name
        if candidate.exists():
            return candidate
    return MODELS_DIR / "final_model.pt"


MODEL_PATH = find_model_path()

IMG_SIZE = 28
NUM_CLASSES = 10
CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

NORMALIZE = os.getenv("NORMALIZE", "1") == "1"
MEAN = 0.2860
STD = 0.3530

LAB8_ACCURACY = float(os.getenv("LAB8_ACCURACY", "0.9240"))
ACCURACY_THRESHOLD = LAB8_ACCURACY - 0.02

KS_P_THRESHOLD = 0.01
PSI_THRESHOLD = 0.2
DRIFT_WINDOW = 300
RETRAIN_DRIFT_DAYS = 3
RETRAIN_ACCURACY_DROP = 0.05
