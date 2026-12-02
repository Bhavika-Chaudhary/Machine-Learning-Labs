# Lab 9 — Benchmark protocol

Written before any measurement was taken. All later results follow this protocol; any deviation is reported in `report.md`.

Structure follows the benchmark components of Reddi §12.4: problem definition, dataset, model, metrics, harness, system, run rules, reporting.

## 1. Problem definition

- **Workload:** single-sample inference (batch size 1) of a Fashion-MNIST image classifier on the laptop CPU. This is the "one user, one request" case.
- **Extra workloads,** measured with the same rules:
  - batch sizes 1–128 (throughput)
  - CPU thread counts
  - matrix multiply and element-wise add (roofline)
  - one training epoch (energy)
  - PyTorch vs ONNX Runtime
- **Question:** how fast, how stable and how efficient is inference, and what limits it: compute or memory?

## 2. Dataset

- **Images:** Fashion-MNIST test images (28 × 28, grayscale), normalized with mean 0.2860 and std 0.3530.
- **Selection:** a fixed random subset chosen with seed 42, so every run uses the same images in the same order.
- **Training run (Task 6):** the 60,000 training images.

## 3. Model

- **Architecture:** the Lab 7 baseline CNN (`lab07/models/baseline.pt`), with 4 conv layers (32-64-128-128), FC 128 and FC 10. It has 1,044,490 parameters and about 15.5 M MACs per image.
- **Precision and mode:** FP32, `model.eval()`, `torch.inference_mode()`.
- **ONNX version:** exported with opset 17 for the runtime comparison.

## 4. Metrics

- **Latency:** milliseconds per call, measured with `time.perf_counter()` around a single forward pass. Reported as p50, p95 and p99 (plus mean, standard deviation, min and max). Not as a single run.
- **Throughput:** images per second = batch size / p50 batch latency.
- **Speedup:** p50 at 1 thread / p50 at *n* threads, compared with the ideal linear speedup *n*.
- **Roofline:**
  - achieved FLOP/s = 2n³ / time for matrix multiply
  - achieved bandwidth = 3 · 4 · N / time for element-wise add
  - arithmetic intensity = FLOP / byte
- **Energy and carbon:** kWh and kg CO₂-eq from CodeCarbon 2.4.2, offline mode, country Lithuania (LTU).

## 5. Harness and run rules

- **Warm-up:** 10 calls, not counted.
- **Repetitions:** 100 timed calls per configuration.
- **Seed:** 42 for Python, NumPy and PyTorch.
- **Cold start:** the 10 warm-up calls are recorded separately (Task 2) to show the cold-start effect. They are never mixed into the percentiles.
- **One configuration at a time:** each configuration is measured separately, in a fresh script run per task.
- **Threads:** default PyTorch thread count unless the task varies it (Task 4). ONNX Runtime gets the same intra-op thread count as PyTorch (Task 7).
- **Runtime comparison (Task 7):** 5 rounds × (10 warm-up + 100 calls) per runtime. The order alternates between rounds (A-B, B-A, …) so slow drift does not favour one runtime. A difference is only claimed if it is larger than the run-to-run spread of the round medians and the bootstrap 95 % confidence interval of the median difference excludes 0.

## 6. System and controlled conditions

- **Hardware:** Acer Nitro V15 laptop, Intel Core 5 210H (4 P-cores + 4 E-cores, 12 threads, 4.8 GHz max turbo, 45 W TDP), 16 GB LPDDR5-4800 soldered memory (128-bit bus assumed, 76.8 GB/s peak).
- **Software:** Windows 11, Python 3.11.8, torch 2.3.1 (CPU), onnxruntime 1.18.0, codecarbon 2.4.2. Full list in `results/versions.txt`.

**Controlled conditions before every task:**

- Laptop plugged in to the charger
- All other apps closed
- No other script running

Each script saves `environment.json` (CPU load before the run, plugged in or not, number of processes) as a check.

**Automatic check:** each script saves `environment.json` (CPU, frequency, plugged in or not, CPU load just before the run, number of processes, thread count). It prints a warning if the laptop is on battery or the CPU is already more than 20 % busy.

## 7. Reporting

- **Measurements** are reported as distributions (percentiles, histograms, box plots), never a single number.
- **Comparisons** state the run-to-run variation next to the difference.
- **Energy and carbon** are labelled as estimates, with the reasons.
- **Deviations** from this protocol (for example a warning in `environment.json`) are listed in the report.