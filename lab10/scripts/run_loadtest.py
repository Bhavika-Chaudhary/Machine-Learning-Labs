import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def run_level(users, duration, host):
    prefix = RESULTS / f"locust_u{users}"
    cmd = [
        sys.executable, "-m", "locust", "-f", str(ROOT / "locustfile.py"),
        "--headless", "-u", str(users), "-r", str(users), "-t", duration,
        "--host", host, "--csv", str(prefix), "--only-summary",
    ]
    subprocess.run(cmd, check=False, cwd=ROOT)
    stats = pd.read_csv(f"{prefix}_stats.csv")
    row = stats[stats["Name"] == "Aggregated"].iloc[0]
    return {
        "users": users,
        "requests": int(row["Request Count"]),
        "failures": int(row["Failure Count"]),
        "rps": round(float(row["Requests/s"]), 1),
        "p50_ms": float(row["50%"]),
        "p95_ms": float(row["95%"]),
        "p99_ms": float(row["99%"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--duration", default="30s")
    parser.add_argument("--users", type=int, nargs="+", default=[1, 10, 50, 100])
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    table = pd.DataFrame([run_level(u, args.duration, args.host) for u in args.users])
    table.to_csv(RESULTS / "loadtest.csv", index=False)
    header = "| " + " | ".join(table.columns) + " |"
    sep = "|" + "---|" * len(table.columns)
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in table.itertuples(index=False)]
    (RESULTS / "loadtest.md").write_text("\n".join([header, sep, *rows]) + "\n", encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
