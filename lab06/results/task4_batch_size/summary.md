## Task 4 — Batch-size study

Memory measurement: process RSS (RAM).

Throughput uses the median of 5 epochs.

| batch_size | lr | img_per_s | peak_mem_mb | final_val_acc | test_acc | total_train_time_s |
|---|---|---|---|---|---|---|
| 32 | 0.001 | 670.4 | 492.1 | 0.9008 | 0.9015 | 367.8 |
| 64 | 0.001 | 1894 | 509.7 | 0.905 | 0.9001 | 146.6 |
| 128 | 0.001 | 2257 | 523.2 | 0.8968 | 0.8923 | 168.5 |
| 256 | 0.001 | 903.4 | 533 | 0.8918 | 0.8879 | 327.4 |
| 512 | 0.001 | 914.4 | 585.7 | 0.8818 | 0.8779 | 304.5 |

Fastest batch size: **128**, with 2256.68 images/second.

Best validation accuracy: **64**, with 0.9050.

Same learning rate for all batches.

![Batch size study](batch_size_study.png)
