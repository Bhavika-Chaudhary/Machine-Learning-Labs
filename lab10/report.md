# Lab 10 – Deployment and MLOps

**Name:** Bhavika Chaudhary  **Student ID:** F3368

## 1. Model artifact and schemas

| Item | Value |
|---|---|
| Artifact | `models/final_model.onnx` = `lab08/exported/structured_0.50.onnx` (50 % structured-pruned CNN, FP32, ONNX opset 17, dynamic batch) |
| Size | 1.81 MB |
| Lab 8 accuracy | 92.40 % (full 10,000-image test set, identical in PyTorch and ONNX Runtime) |
| Regression threshold | 0.9040 (Lab 8 accuracy − 0.02) |

**Why this model:** in Lab 8 (section 3.6) I chose the 50 % structured-pruned model for cloud deployment, and a REST service is a cloud deployment. The static-int8 version of it (92.35 %) only exists as a PyTorch FX model, which is hard to load outside the script that created it. So I deploy the FP32 ONNX export of the same model and run it with ONNX Runtime, which Lab 8 named as the next step.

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

Result: **33 passed**. Regression accuracy on the 1000 images: ____ ≥ 0.9040 ✔

## 4. Load test (Locust, 30 s per level, 1 uvicorn worker)

| Users | Requests | Failures | RPS | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|---|---|---|
| 1 | 4,542 | 0 | 156.3 | 5 | 12 | 16 |
| 10 | 9,701 | 0 | 333.8 | 22 | 68 | 120 |
| 50 | 10,997 | 0 | 377.0 | 120 | 230 | 270 |
| 100 | 11,388 | 0 | 392.2 | 240 | 330 | 500 |

Hardware: Intel Core 5 210H laptop, 8 threads, Windows 11. Locust and the server ran on the same laptop, so the load generator also used some CPU.

**Bottleneck found and fixed**

The first run (ONNX Runtime with default settings) gave this:

| Users | RPS | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|---|
| 1 | 85.0 | 5 | 32 | 49 |
| 10 | 45.0 | 200 | 360 | 460 |
| 50 | 78.9 | 850 | 1,200 | 2,000 |
| 100 | 46.9 | 2,000 | 3,300 | 7,800 |

- Throughput *fell* from 1 to 10 users (85 → 45 req/s), which should not happen.
- **Cause: thread oversubscription.** By default ONNX Runtime splits every inference across all CPU cores. The server runs requests in parallel threads, so with 10+ users about 10 inferences each tried to use all 8 cores at once. The threads competed for cores instead of doing work.
- **Fix:** `intra_op_num_threads = 1` in `model_loader.py`. Each request now uses one core, and the parallelism comes from running several requests at the same time.
- **Effect:**
  - throughput at 10 users: 4.6× higher (45 → 334 req/s)
  - p99 at 100 users: 7.8 s → 0.5 s
  - throughput now rises and then levels off, as expected
- **Lesson:** a thread setting that is best for one image offline (Lab 9) can be the worst setting for a server handling many requests at once.

**Comparison with offline latency**

- Offline, ONNX Runtime took 0.54 ms per image for this model at batch 1 (Lab 8 Task 4). Lab 9 offline p50 = ____ ms, p95 = ____ ms.
- Online with 1 user, p50 = 5 ms and p95 = 12 ms, about 10× the offline time.
- The extra ~4.5 ms comes from:
  - the HTTP request and response
  - parsing 784 floats from JSON and validating them with Pydantic
  - the preprocessing checks
  - writing the log line
- The model itself is only a small part of the time a user waits.

**Behaviour under load**

- From about 10 users on, the server is saturated at about 330–390 req/s. Throughput barely grows, so extra users only wait in a queue.
- Latency then follows Little's law, latency ≈ users / throughput:
  - 50 / 377 ≈ 133 ms (measured p50: 120 ms)
  - 100 / 392 ≈ 255 ms (measured p50: 240 ms)
- Inference time does not change. The growth is all queueing.
- Offline benchmarks measure the model alone. Online numbers measure the whole system under load, so they are much larger.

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

| Phase | Input | KS p | PSI | Recent mean pixel | Reference mean pixel | Result |
|---|---|---|---|---|---|---|
| 1 | 300 normal test images | 0.258 | 0.046 | 0.292 | 0.285 | no alert |
| 2 | 300 images, brightness +0.25 | 3.0e-124 | 7.236 | 0.517 | 0.285 | **DRIFT ALERT** |

`logs/monitor.log`:

```
2026-12-16 20:01:00,184 INFO phase 1: sending 300 normal test images
2026-12-16 20:01:01,832 INFO no drift ks_p=0.258 psi=0.046 n=300 recent_mean=0.292 ref_mean=0.285
2026-12-16 20:01:01,832 INFO phase 2: sending 300 images shifted by +0.25 brightness
2026-12-16 20:01:03,298 WARNING DRIFT ALERT ks_p=3.00e-124 (< 0.01) psi=7.236 (> 0.2) n=300 recent_mean=0.517 ref_mean=0.285
2026-12-16 20:01:08,766 WARNING DRIFT ALERT ks_p=3.00e-124 (< 0.01) psi=7.236 (> 0.2) n=300 recent_mean=0.517 ref_mean=0.285
2026-12-16 20:01:08,803 INFO retraining decision: keep model (no trigger)
```

- Both checks agree. On normal data p is far above 0.01 and PSI is far below 0.2.
- On shifted data both thresholds are crossed by a wide margin.
- The daily check over all 600 requests of the day also alerted (KS p = 3.8e-55, PSI = 0.647), because half of that day's traffic was shifted.
- The retraining decision is still **"keep model"**. Drift has been seen on only one day, and the policy below needs three consecutive days. This is intended: a single bad batch should not cause a retrain.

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