## Task 6 — Gradient accumulation

| run | batch_size | accum_steps | effective_batch | opt_steps_per_epoch | final_train_loss | final_val_acc | test_acc | img_per_s | peak_mem_mb |
|---|---|---|---|---|---|---|---|---|---|
| true-256 | 256 | 1 | 256 | 215 | 0.2937 | 0.8918 | 0.8879 | 1846 | 532.4 |
| accum-64x4 | 64 | 4 | 256 | 215 | 0.2937 | 0.8922 | 0.8888 | 1298 | 528.2 |
| plain-64 | 64 | 1 | 64 | 860 | 0.2386 | 0.905 | 0.9001 | 995.3 | 511 |

Maximum training loss difference between true batch 256 and accumulated batch 64x4: **0.000036**.

Maximum validation accuracy difference: **0.000800**.

Gradient accumulation performs multiple backward passes before updating the optimizer. It can reduce memory usage while maintaining a similar effective batch size.

Small differences can occur because of floating-point rounding and the order of operations.

![Gradient accumulation](grad_accum.png)
