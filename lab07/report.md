# Lab 7 — Compression: pruning and distillation

## 1. Goal

Train an oversized CNN on Fashion-MNIST and make it smaller in two ways: pruning (removing weights or whole filters) and knowledge distillation (training a small student to copy the big model). Then compare all versions on accuracy, size, latency, compute and energy, and check whether removing weights actually makes the model faster on a normal CPU.

## 2. Method

- **Data:** Fashion-MNIST with the same split as Labs 3 and 6: 55,000 train, 5,000 validation, 10,000 test. Seed 42 everywhere.
- **Baseline (teacher):** 4 conv layers (32-64-128-128 filters), a fully connected layer with 128 units, and the output layer. 1,044,490 parameters. Adam, learning rate 0.001, batch 128, 10 epochs.
- **Unstructured pruning:** weights of all conv and linear layers ranked by absolute value. The smallest ones are set to zero at sparsity 0, 25, 50, 75, 90 and 95 %. This is done in two ways:
  - **global:** one threshold for the whole network
  - **layer-wise:** the same percentage in every layer

  After pruning, each model is fine-tuned for 3 epochs (Adam, learning rate 0.0005). The mask is re-applied after every step, so pruned weights stay at zero.
- **Structured pruning:** in every conv layer, 10, 25 or 50 % of the filters with the smallest L2 norm are removed. The network is rebuilt with fewer channels, then fine-tuned for 3 epochs.
- **Student:** 3 conv layers (16-32-64), fully connected layer with 24 units, 98,834 parameters. It is trained for 10 epochs in two ways:
  - **plain:** normal cross-entropy
  - **distilled:** `0.5 · CE + 0.5 · T² · KL`, with T = 4 and the teacher's softened outputs as targets
- **Latency:** median of 100 runs for batch 1 and of 20 runs for batch 128, after a warm-up. All models were measured in the same session (Task 3).
- **Size:** state dict saved three ways: dense `.pt`, sparse COO `.pt`, and dense `.pt` compressed with gzip.
- **Compute:** MACs counted per layer with forward hooks. "Effective MACs" multiply each layer's MACs by its fraction of non-zero weights, which is what an ideal sparse kernel would need.
- **Energy:** measured with codecarbon 2.4.2.
- **Hardware:** Intel Core 5 210H laptop CPU, 8 threads, Windows 11, torch 2.3.1 (CPU only). Versions are in `results/versions.txt`.

## 3. Results

### 3.1 Task 1 — Oversized baseline

| params | test acc | best val acc | dense size | latency batch 1 | latency batch 128 | MACs / image |
|---|---|---|---|---|---|---|
| 1,044,490 | 91.64 % | 92.64 % (epoch 8) | 4,084 KB | 1.14 ms | 23.96 ms | 15.5 M |

- **Overfitting:** validation loss is lowest at epoch 7 and rises after that (0.214 → 0.242), while training accuracy keeps going up to 95.3 %. The model is bigger than this task needs, which is what the lab asks for.
- **Latency numbers:** these come from Task 3. The latency measured at the end of Task 1 was about 5× higher, probably because the laptop was under heavier load at that moment (some Task 1 epochs also took 5–10× longer than others), so it is not used.

![Baseline curves](results/task1_baseline/baseline_curves.png)

### 3.2 Task 2 — Pruning

Unstructured pruning (test accuracy after 3 fine-tuning epochs; accuracy straight after pruning in brackets):

| sparsity | non-zero params | global | layer-wise |
|---|---|---|---|
| 0 % | 1,044,490 | 92.83 % (91.64 %) | 92.83 % (91.64 %) |
| 25 % | 783,490 | 92.82 % (91.64 %) | 93.03 % (89.64 %) |
| 50 % | 522,490 | 93.07 % (91.69 %) | 92.91 % (83.39 %) |
| 75 % | 261,490 | 92.90 % (91.15 %) | 92.20 % (43.18 %) |
| 90 % | 104,890 | 92.55 % (83.48 %) | 87.79 % (9.18 %) |
| 95 % | 52,690 | 91.50 % (37.04 %) | 84.34 % (10.01 %) |

Structured filter pruning:

| filters removed per conv layer | params | MACs / image | before fine-tune | after fine-tune |
|---|---|---|---|---|
| 0 % (baseline) | 1,044,490 | 15.5 M | 91.64 % | – |
| 10 % | 917,469 | 12.7 M | 91.04 % | 92.80 % |
| 25 % | 738,794 | 8.9 M | 88.27 % | 92.79 % |
| 50 % | 463,050 | 4.1 M | 74.43 % | 92.40 % |

- **The fair reference is the 0 % row (92.83 %), not the baseline (91.64 %).** With no pruning at all, the 3 extra fine-tuning epochs at a lower learning rate already add 1.2 %.
- **Global pruning holds up very well.** With 90 % of the weights removed, accuracy is only 0.3 % below the 0 % row. At 95 % it is 1.3 % below.
- **Layer-wise pruning breaks down from 90 %.** Straight after pruning it is at chance level (about 10 %), and fine-tuning only brings it back to 87.8 % and 84.3 %.
- **Why the two differ** (per-layer sparsity at 90 %, `results/task2_pruning/layer_sparsity.csv`): global pruning took most weights from the big `fc1` layer (92 % zero) and only 17 % from the first conv layer, which has just 288 weights and is important. Layer-wise pruning forces 90 % on every layer, including that first conv layer and the output layer.
- **Fine-tuning matters.** Without it, global 95 % drops to 37 %. With 3 epochs it recovers to 91.5 %.
- **Structured pruning** removes half of every conv layer's filters for a loss of only 0.4 % against the 0 % row. It needs fine-tuning most of all: 74 % before, 92.4 % after.

![Accuracy vs sparsity](results/task2_pruning/accuracy_vs_sparsity.png)

### 3.3 Task 3 — Latency and on-disk size

| model | non-zero params | latency batch 1 (ms) | latency batch 128 (ms) | dense .pt (KB) | sparse COO .pt (KB) | dense .pt + gzip (KB) | effective MACs |
|---|---|---|---|---|---|---|---|
| Baseline | 1,044,490 | 1.14 | 23.96 | 4,084 | 24,147 | 3,794 | 15.5 M |
| Global 50 % | 522,490 | 1.04 | 23.84 | 4,084 | 12,882 | 2,209 | 11.1 M |
| Global 75 % | 261,490 | 0.91 | 23.21 | 4,084 | 6,570 | 1,311 | 6.3 M |
| Global 90 % | 104,890 | 0.92 | 23.54 | 4,084 | 2,699 | 698 | 2.9 M |
| Global 95 % | 52,690 | 0.91 | 23.99 | 4,084 | 1,378 | 468 | 1.7 M |
| Layer-wise 90 % | 104,892 | 1.04 | 23.65 | 4,084 | 2,422 | 698 | 1.5 M |
| Structured 10 % | 917,469 | 0.86 | 21.07 | 3,588 | 20,957 | 3,329 | 12.7 M |
| Structured 25 % | 738,794 | 0.88 | 16.25 | 2,890 | 16,539 | 2,682 | 8.9 M |
| Structured 50 % | 463,050 | 0.73 | 9.28 | 1,813 | 9,983 | 1,684 | 4.1 M |

Speed test of the `fc1` matrix multiply alone (sparse CSR kernel time ÷ dense kernel time; below 1 means sparse is faster):

| sparsity of fc1 | 0 % | 50 % | 75 % | 90 % | 95 % | 99 % |
|---|---|---|---|---|---|---|
| batch 1 | 4.31 | 2.55 | 2.11 | 1.54 | 1.30 | 1.03 |
| batch 128 | 3.56 | 2.05 | 1.06 | 0.49 | 0.32 | 0.14 |

**Latency:**
- **Unstructured pruning does not make the model faster.** Batch-128 latency stays at 23–24 ms from 0 % to 95 % sparsity, although the effective MACs fall almost 10×.
- **Structured pruning does:** at 50 %, batch-128 latency is 2.6× lower (9.3 ms instead of 24.0 ms), in line with the 3.7× fewer MACs.
- Batch-1 latency is around 1 ms for all models and moves by about ±0.2 ms between runs, so the small differences there are mostly noise.

**Size:**
- **The normal dense `.pt` file is the same 4,084 KB at every sparsity,** because zeros are stored as ordinary 4-byte numbers.
- **The sparse COO format is 5.9× bigger than dense at 0 % sparsity.** It stores the value plus an index for every dimension (64-bit numbers) for each non-zero weight. It only becomes smaller than the dense file somewhere between 75 % and 90 % sparsity. At 95 % it is 3× smaller.
- **Gzip on the dense file works better,** because long runs of zeros compress well: 698 KB at 90 % (5.8× smaller) and 468 KB at 95 % (8.7× smaller).
- **Structured pruning shrinks the plain file directly:** 1,813 KB at 50 %, with no special format.

**Why unstructured sparsity rarely speeds up dense CPU kernels:**
1. **The weights are still stored as a full dense tensor.** `Conv2d` and `Linear` call the same dense routines (oneDNN / BLAS), which multiply every number, including the zeros. Nothing tells them to skip zeros.
2. **Sparse kernels have extra work per weight.** They must read an index for every non-zero value and jump around in memory instead of reading it in order, and they can't use the CPU's vector instructions as well. In the `fc1` test the sparse kernel is 4.3× slower at 0 % sparsity. At batch 1 it is still slower even at 99 % sparsity (1.03×). At batch 128 it only wins from about 75–90 % sparsity.
3. **The zeros are scattered randomly,** so whole blocks of work can't be skipped. Structured pruning removes complete filters, so the remaining tensors are smaller and still dense, and the same fast dense kernels simply have less to do.
4. **In this model most of the compute is in the conv layers (95 % of the MACs), not in `fc1`.** Global pruning removed weights mainly from `fc1`. So even a perfect sparse `fc1` would barely change the total time.

![Latency and size](results/task3_latency_size/latency_size.png)

### 3.4 Task 4 — Distillation

| model | params | test acc | best val acc | dense size (KB) | latency batch 1 (ms) | latency batch 128 (ms) | MACs / image | median epoch time (s) |
|---|---|---|---|---|---|---|---|---|
| Teacher (baseline) | 1,044,490 | 91.64 % | 92.64 % | 4,084 | 1.14 | 23.96 | 15.5 M | – |
| Student, no teacher | 98,834 | **90.26 %** | 90.76 % | 390 | 0.53 | 7.54 | 2.0 M | 17.9 |
| Student, distilled (T = 4, α = 0.5) | 98,834 | 90.03 % | 90.28 % | 390 | 0.58 | 7.47 | 2.0 M | 28.4 |

**The student vs the teacher:** it has 10.6× fewer parameters, a 10.5× smaller file, 7.8× fewer MACs and runs 3.2× faster at batch 128. It loses about 1.4 % test accuracy.

**Distillation did not help in this run:** the distilled student ended 0.23 % below the plain one. Possible reasons:
- **Training was cut short.** The distilled student was still improving at epoch 10 (best validation accuracy at the last epoch). The distillation loss is smoother and takes longer to bring down, so 10 epochs may not be enough.
- **The teacher is not very strong.** At 91.6 % and overfitted, it is only 1.4 % better than the student it is meant to teach, so its soft labels add little information.
- **The soft-label term dominates the loss.** With α = 0.5 and T² = 16, the KL part pulls the student towards the teacher's mistakes as well as its knowledge.

**Cost of distillation:** every training step also runs the teacher, so a distilled epoch took about 1.6× longer (28.4 s vs 17.9 s median). One epoch of the distilled run took 401 s instead of about 28 s, probably because the laptop was busy or asleep, so its total time and energy are inflated.

![Distillation](results/task4_distillation/distillation.png)

### 3.5 Task 5 — Summary by efficiency pillar

| model | test acc | **Data:** training images seen | **Data:** label source | **Model:** non-zero params | **Model:** dense .pt / gzip (KB) | **Compute:** MACs dense / effective | **Compute:** latency batch 128 | **Energy:** inference per 10k images |
|---|---|---|---|---|---|---|---|---|
| Baseline (dense) | 91.64 % | 550 k | hard labels | 1,044,490 | 4,084 / 3,794 | 15.5 M / 15.5 M | 23.96 ms | 0.044 Wh |
| Global unstructured 90 % | 92.55 % | 715 k | hard labels | 104,890 | 4,084 / 698 | 15.5 M / 2.9 M | 23.54 ms | 0.042 Wh |
| Layer-wise unstructured 90 % | 87.79 % | 715 k | hard labels | 104,892 | 4,084 / 698 | 15.5 M / 1.5 M | 23.65 ms | 0.042 Wh |
| Structured, 50 % filters | 92.40 % | 715 k | hard labels | 463,050 | 1,813 / 1,684 | 4.1 M / 4.1 M | 9.28 ms | 0.028 Wh |
| Student, no teacher | 90.26 % | 550 k | hard labels | 98,834 | 390 / 360 | 2.0 M / 2.0 M | 7.54 ms | 0.027 Wh |
| Student, distilled | 90.03 % | 550 k | hard + teacher soft labels | 98,834 | 390 / 360 | 2.0 M / 2.0 M | 7.47 ms | 0.026 Wh |

- **Data:** pruned models need the full baseline training plus 3 more epochs (715 k images). The distilled student also needs an already-trained teacher and a teacher forward pass for every training image. The plain student is the cheapest.
- **Model:** unstructured pruning reduces the number of useful weights, but the saved file only gets smaller if it is compressed or stored in a sparse format. Structured pruning and the student are smaller in any format.
- **Compute:** unstructured pruning only lowers the theoretical (effective) MACs. Structured pruning and the student lower the real MACs, and latency drops with them.
- **Energy:** inference energy follows latency. Unstructured pruning saves almost nothing (0.042 vs 0.044 Wh per 10k images). Structured pruning and the students use about 35–40 % less.
- **Caveat on energy:** codecarbon cannot read the real power use of this laptop CPU on Windows. Its numbers are mainly an estimate based on time. The training energies (baseline 20.2 Wh, student 2.5 Wh) are also inflated by periods when the laptop was busy or idle during training (some epochs took 5–14× longer than normal). So the energy figures are useful for comparing models, not as exact measurements.

## 4. Conclusions

1. Magnitude pruning removes most of the weights with almost no accuracy loss, but only if done well. Global pruning with 3 epochs of fine-tuning kept 92.6 % accuracy at 90 % sparsity, while layer-wise pruning at the same level dropped to 87.8 %. Small but important layers like the first conv layer should not be pruned as hard as the big fully connected layer. Fine-tuning is essential: without it the 95 % model fell to 37 %.
2. Fewer non-zero weights do not mean a faster or smaller model on a normal CPU. Unstructured pruning at 95 % gave the same latency (about 24 ms per batch) and the same 4 MB dense file. The sparse COO format is even 6× larger at low sparsity and only pays off above about 85 %. Real speed-ups came from making the dense tensors smaller: removing 50 % of the filters cut latency 2.6×.
3. A small student with 10× fewer parameters reached 90.3 % (1.4 % below the teacher) and runs 3.2× faster. In this run distillation with T = 4 and α = 0.5 did not beat training the student on its own (90.0 % vs 90.3 %) and made training about 1.6× slower. For this task, the structured-pruned model gave the best balance of accuracy and speed (92.4 % at 2.6× lower latency), and the plain student was the cheapest to train and run.