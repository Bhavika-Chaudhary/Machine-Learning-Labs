## Task 3 — DataLoader worker study

Median of 5 epochs per setting.

| num_workers | train_img_per_s | loader_only_img_per_s | epoch_time_s | repeats | data_loading_% | forward_% | backward_% | optimizer_step_% | bottleneck |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 962 | 2108 | 57.17 | 5 | 50.88 | 18.78 | 27.64 | 2.549 | Data loading |
| 1 | 858.3 | 1392 | 64.08 | 5 | 19.09 | 18.52 | 25.9 | 2.154 | Compute |
| 2 | 859.8 | 1337 | 63.97 | 5 | 1 | 21.26 | 25.33 | 1.799 | Compute |
| 4 | 724 | 1427 | 75.96 | 5 | 0.7528 | 16.29 | 19.21 | 1.408 | Compute |
| 8 | 955.1 | 924 | 57.59 | 5 | 0.5083 | 5.613 | 7.262 | 1.177 | Compute |

Fastest setting: **0 workers**, with 961.97 images/second.

The first setting within 5% of the fastest is 0 workers.

With zero workers, data loading accounts for 50.88% of the epoch.

Logical CPU cores: 12.

![Worker study](workers_study.png)
