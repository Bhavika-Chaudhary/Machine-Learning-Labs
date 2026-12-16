import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config
from monitoring import check_drift, get_logger
from preprocess import uint8_to_float

from fastapi.testclient import TestClient
from app import app


def send(client, images):
    for img in images:
        r = client.post("/predict", json={"image": img.tolist()})
        r.raise_for_status()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=config.DRIFT_WINDOW)
    parser.add_argument("--shift", type=float, default=0.25)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        for f in [config.REQUEST_LOG, config.ALERT_LOG, config.MONITOR_LOG]:
            f.unlink(missing_ok=True)

    logger = get_logger()
    data = np.load(config.FIXTURES_DIR / "test_1000.npz")
    images = uint8_to_float(data["x"])
    rng = np.random.default_rng(0)

    with TestClient(app) as client:
        logger.info("phase 1: sending %d normal test images", args.n)
        send(client, images[rng.choice(len(images), args.n, replace=False)])
        check_drift(args.n, logger=logger)

        logger.info("phase 2: sending %d images shifted by +%.2f brightness", args.n, args.shift)
        shifted = np.clip(images[rng.choice(len(images), args.n, replace=False)] + args.shift, 0.0, 1.0)
        send(client, shifted)
        check_drift(args.n, logger=logger)


if __name__ == "__main__":
    main()
