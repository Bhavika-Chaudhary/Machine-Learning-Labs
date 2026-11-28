# Lab 6 — Training pipelines

## 1. Goal

Take the best model from Lab 3 (the CNN, 89.08 % test accuracy) and move its training into a reproducible pipeline driven by one YAML config, with seeding, checkpoints and MLflow tracking. Then use this pipeline to measure where the training time goes, and how the number of DataLoader workers, batch size, optimizer, learning-rate schedule, gradient accumulation and checkpoint resume affect speed, memory and accuracy.

## 2. Method

- **Model:** Lab 3 CNN (two conv blocks + linear classifier, 20,490 parameters).
- **Data:** Fashion-MNIST. 55,000 train / 5,000 validation, the same seeded split as Lab 3. 10,000 test images. No augmentation.
- **Baseline settings:** Adam, learning rate 0.001, batch size 128, no scheduler, 10 epochs, 2 DataLoader workers.
- **Reproducibility:** seed 42 for Python, NumPy and PyTorch. All settings are in `src/config.yaml` and are logged to MLflow as parameters.
- **Checkpoints:** saved after every epoch (`last.pt`, plus `best.pt` on a new best validation accuracy). They store the model, optimizer and scheduler states, the epoch, the history and the random-number states.
- **MLflow:** 27 runs in 7 experiments (`lab6`, `lab6-task2-profile` … `lab6-task7-resume`), stored in `results/mlflow/mlruns`. Each run has its parameters, per-epoch metrics and artifacts.
- **Timing:** every training step is split into data loading, forward pass, backward pass and optimizer step. It is timed with `time.perf_counter()` and labelled for `torch.profiler`. Studies use one warm-up, then the median of 5 epochs.
- **Peak memory:** process RAM (RSS), because training ran on the CPU.
- **Hardware:** Intel Core 5 210H laptop CPU, 8 threads, Windows 11. Python 3.11.8, torch 2.3.1, torchvision 0.18.1, mlflow 2.14.1. The pinned torch build has no GPU support on Windows (see `results/versions.txt`).

## 3. Results

### 3.1 Task 1 — YAML-driven pipeline (baseline run)

| epoch | train loss | train acc | val loss | val acc | Lab 3 val acc |
|---|---|---|---|---|---|
| 1 | 0.5295 | 81.31 % | 0.4389 | 84.76 % | 86.26 % |
| 2 | 0.3511 | 87.53 % | 0.3535 | 87.12 % | 87.80 % |
| 3 | 0.3051 | 89.05 % | 0.3243 | 88.78 % | 88.24 % |
| 4 | 0.2795 | 90.04 % | 0.3107 | 88.42 % | 89.04 % |
| 5 | 0.2627 | 90.55 % | 0.2875 | 89.68 % | 89.04 % |
| 6 | 0.2467 | 91.17 % | 0.2703 | 90.30 % | – |
| 7 | 0.2352 | 91.56 % | 0.2669 | 90.70 % | – |
| 8 | 0.2250 | 91.96 % | 0.2600 | 90.38 % | – |
| 9 | 0.2175 | 92.06 % | 0.2524 | 90.72 % | – |
| 10 | 0.2077 | 92.59 % | 0.2600 | 90.26 % | – |

- **Test accuracy:** 89.66 % after 10 epochs, compared with 89.08 % in Lab 3 after 5 epochs.
- **Best validation accuracy:** 90.72 % (epoch 9).
- **Comparison with Lab 3:** the first 5 epochs are close to Lab 3 but not identical. In Lab 3 the MLP was trained first on the same seeded DataLoader, so the CNN saw the batches in a different order.

![Training curves](results/task1_train/baseline_curves.png)

### 3.2 Task 2 — Profile of one epoch (batch 128, 2 workers)

| phase | profiler (ms) | timer (ms) | share of epoch |
|---|---|---|---|
| Data loading | 354 | 364 | 1.3 % |
| Forward pass | 3,809 | 3,825 | 13.2 % |
| Backward pass | 4,789 | 4,807 | 16.6 % |
| Optimizer step | 965 | 980 | 3.4 % |
| Other (not inside the four phases) | – | 19,037 | 65.6 % |
| **Total epoch** | – | **29,013** | 100 % |

- **The two measurements agree:** the profiler and the wall-clock timer are within 1–2 % of each other for every phase.
- **Inside the training step**, the backward pass is the most expensive phase, followed by the forward pass. Data loading is only 1.3 % because the 2 workers have the next batch ready.
- **The "Other" share is large:** most of it is the time to start the 2 worker processes at the beginning of the epoch. On Windows each worker is a new Python process that has to import PyTorch and receive a copy of the dataset. Task 3 confirms this.

![Profile](results/task2_profile/profile_breakdown.png)

### 3.3 Task 3 — num_workers (median of 5 epochs each)

| num_workers | training img/s | DataLoader-only img/s | epoch time (s) | data loading | forward + backward + optimizer | not in the four phases |
|---|---|---|---|---|---|---|
| 0 | 962 | 2,108 | 57.2 | 50.9 % | 49.0 % | 0.1 % |
| 1 | 858 | 1,392 | 64.1 | 19.1 % | 46.6 % | 34.3 % |
| 2 | 860 | 1,337 | 64.0 | 1.0 % | 48.4 % | 50.6 % |
| 4 | 724 | 1,427 | 76.0 | 0.8 % | 36.9 % | 62.3 % |
| 8 | 955 | 924 | 57.6 | 0.5 % | 14.1 % | 85.4 % |

- **With 0 workers, data loading is the bottleneck:** half of every epoch (50.9 %) is spent preparing batches in the main process.
- **Workers remove that waiting time:** from 2 workers on, the data share drops to about 1 %. But training throughput does not improve; 0 workers (962 img/s) and 8 workers (955 img/s) are the fastest.
- **Why there is no speed-up:** the time saved on data loading is replaced by the cost of starting worker processes. That cost (the last column) grows from 0 s to about 49 s per epoch, because the workers are restarted every epoch (`persistent_workers` was off).
- **The DataLoader-only test points the same way:** it is fastest with 0 workers. Fashion-MNIST is small and already in memory, so preparing a batch is cheap. Sending batches between processes costs more than it saves.
- **Other noise:** the compute times also change between rows. The laptop CPU speed was not constant during the runs (see 3.8).

![Workers](results/task3_workers/workers_study.png)

### 3.4 Task 4 — Batch size (5 epochs each, learning rate 0.001 for all)

| batch size | img/s (median) | peak memory (MB) | val acc after 5 epochs | test acc | total training time (s) |
|---|---|---|---|---|---|
| 32 | 670 | 492 | 90.08 % | 90.15 % | 368 |
| 64 | 1,894 | 510 | 90.50 % | 90.01 % | 147 |
| 128 | 2,257 | 523 | 89.68 % | 89.23 % | 169 |
| 256 | 903 | 533 | 89.18 % | 88.79 % | 327 |
| 512 | 914 | 586 | 88.18 % | 87.79 % | 305 |

- **Memory goes up steadily with batch size:** +94 MB from batch 32 to 512. Bigger batches keep more activations in memory at the same time. Most of the ~490 MB is the Python process, PyTorch and the dataset.
- **Accuracy after a fixed 5 epochs goes down for big batches:** from 90.15 % (batch 32) to 87.79 % (batch 512) test accuracy. Batch 512 makes only 108 weight updates per epoch, against 1,719 for batch 32.
- **Throughput:** small batches are slow (670 img/s for batch 32) because of the per-batch overhead. The fastest setting was batch 128. The drop for 256 and 512 is not expected and is probably caused by the CPU slowing down during those runs (see 3.8), so I would not treat that part as reliable.

![Batch size](results/task4_batch_size/batch_size_study.png)

### 3.5 Task 5 — LR schedules and optimizers (10 epochs each)

SGD with momentum 0.9 started from learning rate 0.01; Adam started from 0.001. StepLR multiplies the rate by 0.1 every 4 epochs.

| optimizer | scheduler | final LR | final train loss | final val acc | best val acc (epoch) | test acc |
|---|---|---|---|---|---|---|
| SGD + momentum | StepLR | 1.0e-4 | 0.2455 | 89.98 % | 89.98 % (9) | 89.92 % |
| SGD + momentum | CosineAnnealingLR | 2.4e-4 | 0.2300 | 90.46 % | 90.46 % (10) | **90.29 %** |
| SGD + momentum | ReduceLROnPlateau | 1.0e-2 | 0.2301 | 90.10 % | 90.10 % (10) | 89.92 % |
| Adam | StepLR | 1.0e-5 | 0.2308 | 90.28 % | 90.52 % (9) | 89.84 % |
| Adam | CosineAnnealingLR | 2.4e-5 | 0.2137 | 90.66 % | **90.96 %** (9) | 90.22 % |
| Adam | ReduceLROnPlateau | 1.0e-3 | 0.2077 | 90.26 % | 90.72 % (9) | 89.66 % |

- **Cosine annealing was the best schedule for both optimizers:** 90.29 % test accuracy with SGD and 90.22 % with Adam.
- **SGD vs Adam:** with the same 10-epoch budget the two end up very close (within 0.3 % test accuracy for the same schedule). Adam reaches a lower training loss with every schedule.
- **StepLR had the lowest validation accuracy for both optimizers.** Its learning rate dropped twice, to 1 % of the start value, so the last epochs barely changed the model.
- **ReduceLROnPlateau never lowered the learning rate.** With patience 1 it needs two epochs in a row without improvement, and that did not happen within 10 epochs. So the Adam + ReduceLROnPlateau run is the same as the baseline: its numbers match Task 1 exactly (train loss 0.2077, test 89.66 %), which also shows that the pipeline is reproducible.
- **Epoch times are not compared here** because they varied too much between runs (17–66 s median).

![Schedulers](results/task5_schedulers/schedulers_study.png)

### 3.6 Task 6 — Gradient accumulation (5 epochs)

| run | batch × accumulation | effective batch | optimizer steps / epoch | final train loss | final val acc | test acc | img/s | peak memory (MB) |
|---|---|---|---|---|---|---|---|---|
| true-256 | 256 × 1 | 256 | 215 | 0.29374 | 89.18 % | 88.79 % | 1,846 | 532 |
| accum-64x4 | 64 × 4 | 256 | 215 | 0.29371 | 89.22 % | 88.88 % | 1,298 | 528 |
| plain-64 | 64 × 1 | 64 | 860 | 0.23859 | 90.50 % | 90.01 % | 995 | 511 |

- **Accumulation behaves like a real batch of 256:** both runs make 215 optimizer steps per epoch.
  - **Training loss:** the largest per-epoch difference between them is 0.000036.
  - **Validation accuracy:** the largest difference is 0.08 % (4 images out of 5,000).
  - These small differences come from floating-point rounding, because four gradients of 64 are added up instead of computing one gradient of 256. The CNN has no BatchNorm, so nothing else in the model depends on the batch.
- **Plain batch 64 without accumulation behaves differently:** it makes 4× more weight updates (860 per epoch), so after 5 epochs it reaches a lower loss and higher accuracy. This shows that the accumulation, not the batch of 64 itself, is what makes the accum-64x4 run match true-256.
- **Memory and speed:** accumulation used a little less peak memory than the real batch of 256 (528 vs 532 MB). The gain is small on the CPU because most of the RAM is the process itself. It was also slower (1,298 vs 1,846 img/s), because many small batches are less efficient than one big one.
- **Reproducibility again:** the true-256 run matches the batch-256 run from Task 4 exactly (val 89.18 %, test 88.79 %).

![Gradient accumulation](results/task6_grad_accum/grad_accum.png)

### 3.7 Task 7 — Interrupt and resume (8 epochs)

Training was stopped on purpose after epoch 3 and continued from `last.pt` in the same MLflow run. It was compared with a run that was never interrupted.

| epoch | segment | reference train loss | resumed train loss | reference val acc | resumed val acc | difference |
|---|---|---|---|---|---|---|
| 1 | before stop | 0.5295 | 0.5295 | 84.76 % | 84.76 % | 0 |
| 2 | before stop | 0.3511 | 0.3511 | 87.12 % | 87.12 % | 0 |
| 3 | before stop | 0.3051 | 0.3051 | 88.78 % | 88.78 % | 0 |
| 4 | after resume | 0.2795 | 0.2795 | 88.42 % | 88.42 % | 0 |
| 5 | after resume | 0.2627 | 0.2627 | 89.68 % | 89.68 % | 0 |
| 6 | after resume | 0.2467 | 0.2467 | 90.30 % | 90.30 % | 0 |
| 7 | after resume | 0.2352 | 0.2352 | 90.70 % | 90.70 % | 0 |
| 8 | after resume | 0.2250 | 0.2250 | 90.38 % | 90.38 % | 0 |

- **The resumed run is identical to the uninterrupted one in every epoch,** with no jump in the curves at the restart.
- **Why this works:** the checkpoint holds the weights, the Adam moment estimates, the epoch number and the random-number states, including the one that decides the shuffle order. Without the optimizer state or the shuffle state, the curve after epoch 3 would have been different.

![Resume](results/task7_resume/resume_curves.png)

### 3.8 Note on timing measurements

All runs used the laptop CPU, and its speed was not constant. In the baseline run the same epoch took between 57 s and 73 s (753–959 img/s). Between tasks, the time of a forward + backward pass for the same model changed by up to about 4–5×. This is probably because of power-saving mode, temperature and background programs. I used the median of 5 epochs to reduce the effect, but the throughput numbers should be read as trends, not exact values. The accuracy results are not affected: Tasks 1, 5, 6 and 7 reproduced each other exactly.

## 4. Conclusions

1. Putting all settings in one config file, seeding every random source and saving the full training state makes training fully reproducible. The same configuration gave exactly the same loss and accuracy in four different scripts (Tasks 1, 4, 5 and 6). After stopping at epoch 3 and resuming, the curve continued with zero difference from a run that was never stopped.
2. For this small model on a CPU, the computation is the main cost of a training step, with the backward pass larger than the forward pass. Data loading only matters with 0 workers, where it takes half of the epoch. Adding workers removes that wait, but on Windows the cost of restarting worker processes every epoch cancels the gain, so 0 workers was as fast as 8. More workers are not automatically better; you have to measure.
3. Batch size, optimizer and schedule change the result even with the same number of epochs. Bigger batches use more memory and make fewer updates, so accuracy after 5 epochs dropped from 90.2 % (batch 32) to 87.8 % (batch 512). Cosine annealing gave the best test accuracy with both SGD (90.29 %) and Adam (90.22 %). Gradient accumulation (64 × 4) reproduced the training curve of a real batch of 256 almost exactly, so it is a valid way to get a large effective batch when memory is limited.