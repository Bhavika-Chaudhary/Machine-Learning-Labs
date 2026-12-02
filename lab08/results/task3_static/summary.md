## Task 3 - Static quantization

| variant | test_acc | size_kb | latency_b1_ms | latency_b128_ms | backend | calibration |
|---|---|---|---|---|---|---|
| baseline_fp32 | 0.9164 | 4,085 | 1.324 | 24.57 | fbgemm |  |
| baseline_static_int8 | 0.9142 | 1,041 | 0.5328 | 10.56 | fbgemm | 500 random training images |

Backend: fbgemm. Graph-mode (FX) post-training static quantization: conv, linear and ReLU layers run in int8; weights per-channel, activations per-tensor with ranges from calibration.

Accuracy change: -0.0022. Size: 4085 KB -> 1041 KB (3.92x smaller). Latency batch 1: 1.324 -> 0.533 ms, batch 128: 24.57 -> 10.56 ms.

### Calibration data experiment

| calibration_data | test_acc | change_vs_fp32 |
|---|---|---|
| 500 random training images | 0.9142 | -0.0022 |
| 500 images of one class (T-shirt/top) | 0.9146 | -0.0018 |
| 500 random-noise images | 0.915 | -0.0014 |
| 500 blank (all-black) images | 0.8123 | -0.1041 |
