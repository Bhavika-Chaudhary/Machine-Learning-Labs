## Task 4 - Distillation

| model | params | test_acc | best_val_acc | size_dense_kb | latency_b1_ms | latency_b128_ms | macs_dense | train_time_s | train_energy_wh |
|---|---|---|---|---|---|---|---|---|---|
| teacher (baseline) | 1044490 | 0.9164 | 0.9264 | 4,084 | 5.929 | 91 | 15480576 | 1,503 | 20.21 |
| student_plain | 98834 | 0.9026 | 0.9076 | 389.7 | 0.5277 | 7.535 | 1994736 | 188.4 | 2.534 |
| student_distilled | 98834 | 0.9003 | 0.9028 | 389.8 | 0.5761 | 7.468 | 1994736 | 666.9 | 8.967 |
