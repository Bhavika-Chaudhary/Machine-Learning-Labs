## Task 5 — Optimizer and scheduler comparison

Epoch budget: 10.

| optimizer | scheduler | start_lr | final_lr | final_train_loss | final_val_acc | best_val_acc | best_epoch | test_acc | median_epoch_time_s |
|---|---|---|---|---|---|---|---|---|---|
| sgd | StepLR | 0.01 | 0.0001 | 0.2455 | 0.8998 | 0.8998 | 9 | 0.8992 | 44.72 |
| sgd | CosineAnnealingLR | 0.01 | 0.0002447 | 0.23 | 0.9046 | 0.9046 | 10 | 0.9029 | 66.01 |
| sgd | ReduceLROnPlateau | 0.01 | 0.01 | 0.2301 | 0.901 | 0.901 | 10 | 0.8992 | 57.6 |
| adam | StepLR | 0.001 | 1e-05 | 0.2308 | 0.9028 | 0.9052 | 9 | 0.8984 | 30.37 |
| adam | CosineAnnealingLR | 0.001 | 2.447e-05 | 0.2137 | 0.9066 | 0.9096 | 9 | 0.9022 | 31.85 |
| adam | ReduceLROnPlateau | 0.001 | 0.001 | 0.2077 | 0.9026 | 0.9072 | 9 | 0.8966 | 17.76 |

Best combination: **sgd + CosineAnnealingLR**.

Test accuracy: 0.9029.

All combinations used the same epoch budget.

![Scheduler comparison](schedulers_study.png)
