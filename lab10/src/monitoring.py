import argparse
import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import config


def get_logger():
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("monitor")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for handler in [logging.FileHandler(config.MONITOR_LOG, encoding="utf-8"), logging.StreamHandler()]:
            handler.setFormatter(fmt)
            logger.addHandler(handler)
    return logger


def load_reference():
    return np.load(config.REFERENCE_DIR / "reference_mean_pixel.npy")


def load_requests(path=None):
    path = path or config.REQUEST_LOG
    if not path.exists():
        return pd.DataFrame(columns=["time", "input_hash", "prediction", "confidence", "latency_ms", "mean_pixel"])
    df = pd.read_json(path, lines=True)
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    return df


def psi(reference, recent, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    ref_frac = np.histogram(reference, edges)[0] / len(reference)
    rec_frac = np.histogram(recent, edges)[0] / len(recent)
    eps = 1e-6
    ref_frac = np.clip(ref_frac, eps, None)
    rec_frac = np.clip(rec_frac, eps, None)
    return float(np.sum((rec_frac - ref_frac) * np.log(rec_frac / ref_frac)))


def drift_test(reference, recent):
    ks = ks_2samp(reference, recent)
    psi_value = psi(reference, recent)
    alert = bool(ks.pvalue < config.KS_P_THRESHOLD or psi_value > config.PSI_THRESHOLD)
    return {
        "n_recent": int(len(recent)),
        "ks_stat": round(float(ks.statistic), 4),
        "ks_p": float(ks.pvalue),
        "psi": round(psi_value, 4),
        "alert": alert,
    }


def check_drift(window=config.DRIFT_WINDOW, df=None, reference=None, logger=None):
    logger = logger or get_logger()
    df = load_requests() if df is None else df
    reference = load_reference() if reference is None else reference
    if len(df) == 0:
        logger.info("no requests logged yet")
        return None
    recent = df.tail(window)
    result = drift_test(reference, recent["mean_pixel"].to_numpy())
    result["checked_at"] = datetime.now(timezone.utc).isoformat()
    result["window_start"] = recent["time"].min().isoformat()
    result["window_end"] = recent["time"].max().isoformat()
    result["mean_pixel_recent"] = round(float(recent["mean_pixel"].mean()), 4)
    result["mean_pixel_reference"] = round(float(reference.mean()), 4)
    if result["alert"]:
        logger.warning(
            "DRIFT ALERT ks_p=%.2e (< %.2f) psi=%.3f (> %.1f) n=%d recent_mean=%.3f ref_mean=%.3f",
            result["ks_p"], config.KS_P_THRESHOLD, result["psi"], config.PSI_THRESHOLD,
            result["n_recent"], result["mean_pixel_recent"], result["mean_pixel_reference"],
        )
        with open(config.ALERT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
    else:
        logger.info(
            "no drift ks_p=%.3f psi=%.3f n=%d recent_mean=%.3f ref_mean=%.3f",
            result["ks_p"], result["psi"], result["n_recent"],
            result["mean_pixel_recent"], result["mean_pixel_reference"],
        )
    return result


def daily_drift(df=None, reference=None):
    df = load_requests() if df is None else df
    reference = load_reference() if reference is None else reference
    rows = []
    for day, group in df.groupby(df["time"].dt.date):
        r = drift_test(reference, group["mean_pixel"].to_numpy())
        r["day"] = str(day)
        rows.append(r)
    return pd.DataFrame(rows)


def should_retrain(daily_alerts, current_accuracy=None, baseline_accuracy=config.LAB8_ACCURACY):
    n = config.RETRAIN_DRIFT_DAYS
    if len(daily_alerts) >= n and all(daily_alerts[-n:]):
        return True, f"drift alert on {n} consecutive days"
    if current_accuracy is not None and baseline_accuracy - current_accuracy > config.RETRAIN_ACCURACY_DROP:
        return True, f"accuracy dropped from {baseline_accuracy:.3f} to {current_accuracy:.3f}"
    return False, "no trigger"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=config.DRIFT_WINDOW)
    parser.add_argument("--accuracy", type=float, default=None)
    args = parser.parse_args()
    logger = get_logger()
    check_drift(args.window, logger=logger)
    days = daily_drift()
    if len(days):
        print(days[["day", "n_recent", "ks_p", "psi", "alert"]].to_string(index=False))
        retrain, reason = should_retrain(days["alert"].tolist(), args.accuracy)
        logger.info("retraining decision: %s (%s)", "RETRAIN" if retrain else "keep model", reason)


if __name__ == "__main__":
    main()
