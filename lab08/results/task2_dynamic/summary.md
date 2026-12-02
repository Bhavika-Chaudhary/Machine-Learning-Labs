## Task 2 - Dynamic quantization

| variant | test_acc | size_kb | latency_b1_ms | latency_b128_ms | backend | quantized_layers |
|---|---|---|---|---|---|---|
| baseline_fp32 | 0.9164 | 4,085 | 2.853 | 106.4 | fbgemm | none |
| baseline_dynamic_int8 | 0.9162 | 1,730 | 3.144 | 101.6 | fbgemm | fc1, fc2 (nn.Linear) |

Backend: fbgemm. Supported engines: none, onednn, x86, fbgemm.

Accuracy change: -0.0002. Size: 4085 KB -> 1730 KB (2.36x smaller). Latency batch 1: 2.853 -> 3.144 ms, batch 128: 106.44 -> 101.64 ms.
