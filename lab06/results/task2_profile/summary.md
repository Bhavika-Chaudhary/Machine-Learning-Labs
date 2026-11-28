## Task 2 — Training profiler

Device: `cpu`

Batch size: 128

Workers: 2

Epoch time: 29.01 seconds

Throughput: 1895.72 images/second

| phase | profiler_ms | timer_ms | share_of_epoch_% |
|---|---|---|---|
| Data loading | 353.9 | 364 | 1.255 |
| Forward pass | 3809 | 3825 | 13.19 |
| Backward pass | 4789 | 4807 | 16.57 |
| Optimizer step | 964.7 | 979.6 | 3.376 |
| Other |  | 1.904e+04 | 65.62 |
| TOTAL |  | 2.901e+04 | 100 |

Largest time share: **Backward pass** (16.57%).

![Profile breakdown](profile_breakdown.png)
