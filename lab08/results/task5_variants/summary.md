## Task 5 - Variant comparison

Backend: fbgemm

| variant | params | quantization | test_acc | size_kb | latency_b1_ms | latency_b128_ms |
|---|---|---|---|---|---|---|
| Baseline FP32 | 1044490 | none | 0.9164 | 4,085 | 1.04 | 24.12 |
| Pruned FP32 (50% filters) | 463050 | none | 0.924 | 1,814 | 0.8117 | 10.89 |
| Pruned FP32 (90% unstructured) | 1044490 | none | 0.9255 | 4,085 | 1.014 | 24.82 |
| Distilled FP32 | 98834 | none | 0.9003 | 389.9 | 0.5464 | 7.787 |
| Baseline + dynamic int8 | 1044490 | dynamic | 0.9162 | 1,730 | 1.409 | 26.27 |
| Baseline + static int8 | 1044490 | static | 0.9142 | 1,042 | 0.6581 | 15.22 |
| Pruned (50% filters) + static int8 | 463050 | static | 0.9235 | 471.1 | 0.4439 | 5.949 |
| Pruned (90% unstructured) + static int8 | 1044490 | static | 0.9242 | 1,042 | 0.5669 | 12.96 |
| Distilled + dynamic int8 | 98834 | dynamic | 0.8996 | 170.3 | 0.6548 | 6.964 |
| Distilled + static int8 | 98834 | static | 0.8997 | 110 | 0.3723 | 4.433 |
