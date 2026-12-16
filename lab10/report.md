# Lab 10 – Deployment and MLOps

**Name:** Bhavika Chaudhary  **Student ID:** F3368

## 1. Model artifact and schemas

| Item | Value |
|---|---|
| Artifact | `models/final_model.____` (from Lab 8) |
| Size | ____ MB |
| Lab 8 accuracy | ____ |
| Regression threshold | ____ (Lab 8 accuracy − 0.02) |

**Input schema** (`POST /predict`)

```json
{"image": [[0.0, ..., 0.0], ... 28 rows ...]}
```

- The image must be 28×28 grayscale float32, with pixel values in [0, 1].
- The service applies normalization `(x − 0.2860) / 0.3530` inside, so clients send plain [0, 1] pixels.
- The request is rejected with **HTTP 400** in these cases:
  - wrong shape
  - values outside [0, 1]
  - NaN or infinite values
  - ragged rows
  - non-numeric values
  - missing field or invalid JSON

**Output schema**

```json
{"prediction": 9, "label": "Ankle boot", "confidence": 0.97, "probabilities": [10 floats, sum = 1], "latency_ms": 1.8}
```

## 2. REST service

- `src/app.py` uses FastAPI.
- The model is loaded **once**, in the `lifespan` startup hook, and kept in memory.
- `GET /health` returns the model status. It returns 503 if the model is not loaded.
- `POST /predict` validates the input in two layers:
  - Pydantic checks the type and structure.
  - `preprocess.to_array` checks the shape, range and finite values.
- FastAPI's default 422 response is turned into 400, with a clear error message.

## 3. Tests (pytest)

| File | Type | What it checks |
|---|---|---|
| `test_preprocess.py` | Unit | Shape, range, NaN and ragged-row checks; normalization; softmax |
| `test_api.py` | API (TestClient) | `/health`, a valid prediction, every 400 case, request logging |
| `test_regression.py` | Regression | Accuracy on the fixed 1000 test images ≥ threshold; predictions are deterministic |
| `test_monitoring.py` | Unit | KS/PSI on same vs. shifted data; retraining policy |

Regression accuracy on the 1000 images: ____ ≥ ____ ✔

## 4. Load test (Locust, 30 s per level, 1 uvicorn worker)

| Users | Requests | Failures | RPS | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|---|---|---|
| 1 | | | | | | |
| 10 | | | | | | |
| 50 | | | | | | |
| 100 | | | | | | |

**Comparison with Lab 9 offline latency** (batch 1, single image): p50 = ____ ms, p95 = ____ ms.

At one user, the online p50 is the offline time plus HTTP and JSON overhead. The 28×28 list of floats has to be parsed and validated, which adds about ____ ms.

After the server saturates, throughput (RPS) stops growing. Extra users then only wait in a queue. By Little's law, latency ≈ users / throughput, so p50 grows almost linearly from 10 to 100 users even though inference time stays the same.

The online numbers are therefore much larger than the offline benchmark. Offline numbers measure the model alone. Online numbers measure the whole system under load.

## 5. Continuous integration

- `.github/workflows/lab10-ci.yml` runs on every push.
- The steps are: checkout, set up Python 3.11, install dependencies (CPU torch), then run `pytest`.
- The JUnit report is uploaded as an artifact.

| Run | Commit | Result |
|---|---|---|
| Passing | ____ | ✅ all tests passed (screenshot) |
| Deliberately failing | `LAB8_ACCURACY = 1.05` | ❌ `test_accuracy_above_threshold` failed (screenshot) |

## 6. Monitoring

**Request log** (`logs/requests.jsonl`). Each request is one JSON line with these fields:

- `time`
- `input_hash` (the first 16 characters of the SHA-256 of the input)
- `prediction`
- `confidence`
- `latency_ms`
- `mean_pixel`, the image's mean intensity. This is the feature used for drift detection.

**Drift detection** (`src/monitoring.py`)

- The reference is the per-image mean intensity of 10,000 training images.
- It is compared with the last 300 requests using two checks:
  - the KS test (`scipy.stats.ks_2samp`)
  - PSI with 10 quantile bins
- An alert is raised if **p < 0.01 or PSI > 0.2**.
- Alerts are written to `logs/alerts.jsonl` and as a `WARNING` line to `logs/monitor.log`.

**Simulation** (`scripts/simulate_drift.py`)

1. 300 normal test images are sent. Result: KS p = ____, PSI = ____, no alert.
2. 300 images with brightness +0.25 are sent. Result: KS p = ____, PSI = ____, **DRIFT ALERT**.

```
(paste the lines from logs/monitor.log here)
```

**Retraining trigger policy**

Retrain if **either** condition holds:

1. The daily drift check alerts on **3 consecutive days**.
   - One day of drift can be a temporary event, such as a single bad camera batch.
   - Three days in a row means the input distribution has really changed.
2. Accuracy on a labelled audit sample drops by **more than 5 percentage points** compared with the Lab 8 baseline.
   - Production requests have no labels, so a small sample (for example 200 requests per week) has to be labelled by hand.

The decision is made by `should_retrain()` and checked in `test_monitoring.py`. When it triggers, these steps follow:

1. Collect and label the recent data.
2. Retrain using the Lab 6 pipeline.
3. Re-run the Lab 7–8 compression.
4. Deploy only if CI passes, including the regression test.

## 7. Hidden technical debt

1. **Training–serving skew in preprocessing**
   - The normalization constants and the [0, 1] scaling are written in Lab 6's training code **and** again in `config.py` / `preprocess.py` for serving.
   - Nothing connects the two copies.
   - If someone changes the training transform (for example, removes `Normalize`), the service still runs and returns confident but wrong predictions. No error is raised.
   - The regression test catches this only because the test images pass through the serving preprocessing.
   - Fix: save the preprocessing parameters together with the model artifact and load both from one place.

2. **Configuration debt and a weak monitoring signal**
   - Several numbers that control behaviour are hand-set constants, not values learned or checked from data:
     - drift thresholds (0.01, 0.2)
     - window size (300)
     - retrain rules (3 days, 5 %)
     - regression threshold (copied by hand from Lab 8)
   - Drift is measured only on mean pixel intensity. A change in shape or class mix that keeps the same brightness would not raise an alert (for example, more shoes than shirts, or rotated images).
   - Also, the accuracy-drop trigger depends on labels that the system does not collect by itself. Until that labelling process exists, the trigger is a policy on paper only.

Other debt worth naming:

- `requests.jsonl` grows without limit, with no rotation.
- The log file has a single writer, so there would be lock contention with more workers.
- The model file is committed to git, not kept in a model registry.

## 8. Commit / deployment

- Everything is committed in `lab10/`.
- `Dockerfile` (optional) builds a CPU image that runs `uvicorn` on port 8000.
- Individual project milestone (deployed prototype): the same service structure is used for the crochet stitch classifier. Only these need to change:
  - the model file
  - `CLASSES`
  - the image size in `config.py`
