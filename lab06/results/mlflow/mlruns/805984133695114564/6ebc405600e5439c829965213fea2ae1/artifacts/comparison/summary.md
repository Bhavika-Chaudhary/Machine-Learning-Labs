## Task 7 — Interrupt and resume

| epoch | segment | ref_train_loss | resumed_train_loss | ref_val_acc | resumed_val_acc | abs_diff_val_acc | ref_lr | resumed_lr |
|---|---|---|---|---|---|---|---|---|
| 1 | Before interruption | 0.5295 | 0.5295 | 0.8476 | 0.8476 | 0 | 0.001 | 0.001 |
| 2 | Before interruption | 0.3511 | 0.3511 | 0.8712 | 0.8712 | 0 | 0.001 | 0.001 |
| 3 | Before interruption | 0.3051 | 0.3051 | 0.8878 | 0.8878 | 0 | 0.001 | 0.001 |
| 4 | After resume | 0.2795 | 0.2795 | 0.8842 | 0.8842 | 0 | 0.001 | 0.001 |
| 5 | After resume | 0.2627 | 0.2627 | 0.8968 | 0.8968 | 0 | 0.001 | 0.001 |
| 6 | After resume | 0.2467 | 0.2467 | 0.903 | 0.903 | 0 | 0.001 | 0.001 |
| 7 | After resume | 0.2352 | 0.2352 | 0.907 | 0.907 | 0 | 0.001 | 0.001 |
| 8 | After resume | 0.225 | 0.225 | 0.9038 | 0.9038 | 0 | 0.001 | 0.001 |

Training was interrupted after epoch 3 and resumed from the saved checkpoint.

Maximum validation accuracy difference between the reference and resumed runs: **0.000000**.

The checkpoint stores model weights, optimizer state, scheduler state, epoch number, training history and random-number generator states.

![Resume curves](resume_curves.png)
