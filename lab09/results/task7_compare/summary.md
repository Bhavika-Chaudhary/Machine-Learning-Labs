## Task 7 - PyTorch vs ONNX Runtime

Environment: timestamp = 2026-12-02T13:46:15, cpu = Intel(R) Core(TM) 5 210H, logical_cpus = 12, platform = Windows-10-10.0.26300-SP0, python = 3.11.8, torch = 2.3.1+cpu, torch_threads = 8, physical_cores = 8, ram_gb = 15.7, cpu_freq_mhz_now = 2200, cpu_freq_mhz_max = 2200, plugged_in = True, battery_percent = 94, cpu_load_percent_before = 27.6, processes_running = 228

onnxruntime 1.18.0, 8 threads for both, rounds alternate the order. Max |output difference| on 128 images: 9.54e-06.

| batch_size | pytorch_p50_ms | ort_p50_ms | difference_ms | faster | speedup | run_to_run_spread_ms | bootstrap_95ci_diff_ms | mann_whitney_p | exceeds_run_to_run_variation |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.099 | 0.1763 | 0.9232 | ONNX Runtime | 6.236 | 0.1541 | [0.9114, 0.9328] | 8.154e-159 | True |
| 128 | 22.84 | 9.329 | 13.51 | ONNX Runtime | 2.449 | 0.694 | [13.3435, 13.6766] | 5.856e-165 | True |

### Per round

| batch_size | round | runtime | p50_ms | p95_ms | p99_ms |
|---|---|---|---|---|---|
| 1 | 1 | PyTorch | 1.205 | 2.937 | 9.94 |
| 1 | 1 | ONNX Runtime | 0.1764 | 0.2256 | 0.2858 |
| 1 | 2 | ONNX Runtime | 0.1751 | 0.3487 | 2.892 |
| 1 | 2 | PyTorch | 1.074 | 1.339 | 1.752 |
| 1 | 3 | PyTorch | 1.058 | 1.523 | 1.826 |
| 1 | 3 | ONNX Runtime | 0.1786 | 0.1977 | 0.3563 |
| 1 | 4 | ONNX Runtime | 0.1751 | 0.2204 | 0.4223 |
| 1 | 4 | PyTorch | 1.126 | 1.729 | 2.266 |
| 1 | 5 | PyTorch | 1.051 | 1.213 | 1.48 |
| 1 | 5 | ONNX Runtime | 0.1747 | 0.1812 | 0.2151 |
| 128 | 1 | PyTorch | 22.62 | 24.04 | 24.57 |
| 128 | 1 | ONNX Runtime | 8.976 | 9.493 | 9.872 |
| 128 | 2 | ONNX Runtime | 9.421 | 10.97 | 11.49 |
| 128 | 2 | PyTorch | 22.59 | 24.17 | 24.64 |
| 128 | 3 | PyTorch | 23.02 | 33.44 | 50.17 |
| 128 | 3 | ONNX Runtime | 9.493 | 10.33 | 10.73 |
| 128 | 4 | ONNX Runtime | 9.282 | 10.24 | 10.65 |
| 128 | 4 | PyTorch | 23.22 | 24.42 | 24.8 |
| 128 | 5 | PyTorch | 23.28 | 24.56 | 24.89 |
| 128 | 5 | ONNX Runtime | 9.608 | 10.49 | 10.84 |
