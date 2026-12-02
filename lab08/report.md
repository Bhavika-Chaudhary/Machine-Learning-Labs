# Lab 8 — Quantization and export

## 1. Goal

Reduce the numerical precision of the Lab 7 models from 32-bit floats to 8-bit (and lower) integers, export them to ONNX, and choose which version to deploy in the cloud, on an edge device, on a phone and on a microcontroller. The choice is based on accuracy, latency and size.

## 2. Method

- **Models:** taken from Lab 7, no retraining.
  - **baseline CNN:** 1,044,490 parameters
  - **structured-pruned model:** 50 % of filters removed, 463,050 parameters
  - **unstructured-pruned model:** 90 % of weights zero
  - **distilled student:** 98,834 parameters
- **Data:** Fashion-MNIST, the same split as Labs 3–7. Accuracy is always measured on the full 10,000-image test set.
- **Manual quantization (Task 1):** symmetric quantization with zero-point 0. The scale is max|W| / q_max, where q_max = 127 / 7 / 1 for 8 / 4 / 2 bits. Weights are rounded to integers, clipped to [−q_max, q_max], and multiplied back by the scale. This was done per tensor (one scale) and per channel (one scale per output channel).
- **Dynamic quantization (Task 2):** `torch.ao.quantization.quantize_dynamic` on the `nn.Linear` layers. Weights are int8; activations are quantized on the fly.
- **Static quantization (Task 3):** FX graph-mode post-training quantization. Conv, linear and ReLU layers all run in int8; weights per channel, activations per tensor. It was calibrated on 500 random training images.
- **Backend:** fbgemm, because the CPU is an Intel x86 (Core 5 210H). qnnpack would be used on Apple Silicon or ARM.
- **ONNX (Task 4):** exported with `torch.onnx.export`, opset 17, dynamic batch size. Checked with `onnx.checker` and run with ONNX Runtime 1.18.0 on the CPU.
- **Latency:** median of 100 single-image runs and of 20 runs at batch 128, after 10 warm-up runs.
- **Size:** the saved state dict (`.pt`) or the `.onnx` file.
- **Hardware:** Intel Core 5 210H laptop, 8 threads, Windows 11, torch 2.3.1 (CPU). Versions are in `results/versions.txt`.

## 3. Results

### 3.1 Task 1 — Manual quantization of one weight tensor

Tensors used:
- `fc1.weight`, 128 × 6,272 (803k values, 77 % of all model weights)
- `features.8.weight`, the last conv layer, 128 × 128 × 3 × 3

Example (8-bit, per tensor, `fc1.weight`):
- max|W| = 0.4436, so scale = 0.4436 / 127 = 0.003493
- the first weight 0.017632 maps to int8 **5** and back to 5 × 0.003493 = **0.017463** (error 0.00017)

| tensor | bits | scaling | levels used | MSE | max abs error | SQNR (dB) | storage (KB) | test acc with this tensor quantized |
|---|---|---|---|---|---|---|---|---|
| fc1 | 32 (FP32) | – | – | 0 | 0 | – | 3,136 | 91.64 % |
| fc1 | 8 | per-tensor | 200 | 1.02e-6 | 0.00175 | 33.2 | 784 | 91.65 % |
| fc1 | 8 | per-channel | 255 | 3.09e-7 | 0.00175 | 38.4 | 785 | 91.63 % |
| fc1 | 4 | per-tensor | 15 | 2.42e-4 | 0.0317 | 9.4 | 392 | 91.62 % |
| fc1 | 4 | per-channel | 15 | 9.86e-5 | 0.0317 | 13.3 | 393 | 91.64 % |
| fc1 | 2 | per-tensor | 3 | 2.10e-3 | 0.222 | 0.04 | 196 | **48.96 %** |
| fc1 | 2 | per-channel | 3 | 1.89e-3 | 0.221 | 0.49 | 197 | 87.52 % |
| conv 4 | 8 | per-tensor | 196 | 7.70e-7 | 0.00152 | 37.1 | 144 | 91.65 % |
| conv 4 | 8 | per-channel | 253 | 2.96e-7 | 0.00152 | 41.3 | 145 | 91.63 % |
| conv 4 | 4 | per-tensor | 13 | 2.54e-4 | 0.0276 | 11.9 | 72 | 91.55 % |
| conv 4 | 4 | per-channel | 15 | 9.79e-5 | 0.0276 | 16.1 | 73 | 91.58 % |
| conv 4 | 2 | per-tensor | 3 | 3.85e-3 | 0.193 | 0.14 | 36 | **62.71 %** |
| conv 4 | 2 | per-channel | 3 | 3.10e-3 | 0.192 | 1.09 | 37 | 90.41 % |

**Error vs bit width:**
- Every bit removed makes the error clearly larger. From 8 to 4 bits the MSE grows about 240× (per tensor, fc1), and the SQNR falls by about 6 dB per bit.
- The maximum error is always half a quantization step (scale / 2), as expected from rounding.
- 8-bit and even 4-bit weights do not change accuracy (within ±0.1 %).

**2-bit is where it breaks:**
- With 2 bits there are only three values: −scale, 0 and +scale.
- Per tensor, the scale is the largest weight (0.444), so almost every weight rounds to 0. fc1 becomes nearly empty and accuracy drops to 49 %.

**Per-tensor vs per-channel:**
- Per-channel scaling always gives lower error: 2.5–3.3× lower MSE at 8 and 4 bits, about 4–5 dB higher SQNR.
- Each output channel gets a scale that fits its own weight range, so channels with small weights are not crushed by one large outlier elsewhere. At 8 bits per-channel uses all 255 levels, against 200 per tensor.
- At 2 bits per-channel scaling rescues the accuracy: 87.5 % instead of 49.0 % for fc1, and 90.4 % instead of 62.7 % for the conv layer.
- The extra cost is tiny: one 32-bit scale per channel, 0.5 KB here.

![Manual quantization](results/task1_manual_quant/manual_quant.png)

### 3.2 Task 2 — Post-training dynamic quantization (backend: fbgemm)

| variant | test acc | size (KB) | latency batch 1 (ms) | latency batch 128 (ms) |
|---|---|---|---|---|
| Baseline FP32 | 91.64 % | 4,085 | 1.04 | 24.12 |
| Baseline + dynamic int8 (fc1, fc2) | 91.62 % | 1,730 | 1.41 | 26.27 |

Latency is taken from Task 5, where all variants were measured in one session. The Task 2 run happened while the laptop was much slower (FP32 batch 1 at 2.85 ms) and is in `results/task2_dynamic`.

- **Accuracy:** practically unchanged (−0.02 %).
- **Size:** 2.4× smaller, because fc1 holds 77 % of the weights and is now int8. The conv layers stay FP32, because PyTorch's dynamic quantization only supports `Linear` (and RNN) layers.
- **Latency got slightly worse.** The linear layers are only about 5 % of the compute; 95 % is in the conv layers, which are not quantized. And each call has to measure the activation range and quantize the activations on the fly. Dynamic quantization helps models dominated by large linear layers (for example transformers and LSTMs), not CNNs.

### 3.3 Task 3 — Post-training static quantization (500 calibration images)

| variant | test acc | size (KB) | latency batch 1 (ms) | latency batch 128 (ms) |
|---|---|---|---|---|
| Baseline FP32 | 91.64 % | 4,085 | 1.32 | 24.57 |
| Baseline + static int8 | 91.42 % | 1,041 | 0.53 | 10.56 |

- **Speed:** 2.5× faster for single images and 2.3× at batch 128. In the Task 5 session the speed-up was 1.6× for both.
- **Size:** 3.9× smaller.
- **Accuracy:** −0.22 % (22 images out of 10,000).
- **Why static is faster than dynamic:** every layer, including the conv layers that do most of the work, now runs on int8 kernels. The activation ranges are fixed in advance from calibration, so nothing has to be measured during inference.

Calibration data experiment (same model, only the calibration images change):

| calibration data | test acc | change vs FP32 |
|---|---|---|
| 500 random training images | 91.42 % | −0.22 % |
| 500 images of one class (T-shirt/top) | 91.46 % | −0.18 % |
| 500 random-noise images | 91.50 % | −0.14 % |
| 500 blank (all-black) images | **81.23 %** | **−10.41 %** |

**Why the calibration subset must represent real data:**
- During calibration the quantizer only records the minimum and maximum value of every activation. From those it fixes the int8 scale and zero-point for that layer, and these never change afterwards. Calibration is the only time the quantizer sees the inputs.
- **If the calibration data is too "easy"** (blank images), the recorded ranges are far too narrow. At inference, real images produce larger activations, which are clipped to the int8 limit, so the information is lost. That cost 10.4 % accuracy here.
- **If the calibration data had too wide a range,** the steps would be too coarse and small differences would round away.

**What surprised me:**
- **Random noise and a single class gave similar accuracy to real images** (all differences are 4–8 images out of 10,000, i.e. within noise). For this model it was enough that the activation *ranges* came out roughly right. Standard normal noise covers about the same value range as the normalized images (−0.81 to 2.02), and T-shirts use the full pixel range too.
- **This is luck, not a rule.** It depends on the model and data, and the blank-image result shows how badly it can go. Random real training images are the safe choice: they produce the same activation distribution the model will see in deployment.

### 3.4 Task 4 — ONNX export and ONNX Runtime

| model | ONNX file (KB) | max \|PyTorch − ORT\| | mean \|diff\| | within 1e-4 | prediction agreement | test acc (PyTorch / ORT) | PyTorch batch 1 / 128 (ms) | ORT batch 1 / 128 (ms) |
|---|---|---|---|---|---|---|---|---|
| baseline | 4,083 | 1.14e-5 | 1.2e-6 | yes | 100 % | 91.64 % / 91.64 % | 1.00 / 25.09 | **0.17 / 9.50** |
| structured 50 % | 1,811 | 1.14e-5 | 1.2e-6 | yes | 100 % | 92.40 % / 92.40 % | 1.39 / 36.19 | 0.54 / 30.52 |
| distilled student | 388 | 1.14e-5 | 1.2e-6 | yes | 100 % | 90.03 % / 90.03 % | 0.51 / 7.42 | **0.06 / 1.44** |

- **Numerical agreement:** all three exports match PyTorch within the 1e-4 tolerance. The largest difference over the first 1,024 test images is 1.1e-5, the typical one 1.2e-6. These are normal floating-point rounding differences between two different sets of kernels. Every one of the 10,000 predictions is the same, so test accuracy is identical.
- **ONNX Runtime was faster in every case,** especially for single images:
  - baseline: 5.8× faster at batch 1, 2.6× at batch 128
  - student: 8.6× faster at batch 1, 5.2× at batch 128

  ORT optimizes the whole graph once when the session is created (fusing layers, choosing kernels) and has less per-call overhead than PyTorch's eager mode.
- **One inconsistent number:** the PyTorch timings for the structured model in this run (36 ms at batch 128) are much slower than in Task 5 (10.9 ms), so this row was measured while the laptop was busy.

### 3.5 Task 5 — All variants (one session, backend fbgemm)

| variant | params | test acc | size (KB) | latency batch 1 (ms) | latency batch 128 (ms) | throughput (img/s) |
|---|---|---|---|---|---|---|
| Baseline FP32 | 1,044,490 | 91.64 % | 4,085 | 1.04 | 24.12 | 5,308 |
| Pruned FP32 (50 % filters) | 463,050 | 92.40 % | 1,814 | 0.81 | 10.89 | 11,757 |
| Pruned FP32 (90 % unstructured) | 1,044,490 | 92.55 % | 4,085 | 1.01 | 24.82 | 5,158 |
| Distilled FP32 | 98,834 | 90.03 % | 390 | 0.55 | 7.79 | 16,437 |
| Baseline + dynamic int8 | 1,044,490 | 91.62 % | 1,730 | 1.41 | 26.27 | 4,872 |
| Baseline + static int8 | 1,044,490 | 91.42 % | 1,042 | 0.66 | 15.22 | 8,411 |
| **Pruned (50 % filters) + static int8** | 463,050 | **92.35 %** | 471 | **0.44** | **5.95** | **21,515** |
| Pruned (90 % unstructured) + static int8 | 1,044,490 | 92.42 % | 1,042 | 0.57 | 12.96 | 9,879 |
| Distilled + dynamic int8 | 98,834 | 89.96 % | 170 | 0.65 | 6.96 | 18,381 |
| **Distilled + static int8** | 98,834 | 89.97 % | **110** | **0.37** | **4.43** | **28,872** |

Throughput = 128 / latency at batch 128.

![Variants](results/task5_variants/variants.png)

**Combining helps most.**
- **Structured pruning + static int8:**
  - **vs baseline:** 8.7× smaller (471 KB vs 4,085 KB) and 4× faster at batch 128, with 0.7 % *higher* accuracy than the baseline.
  - **The two methods stack:** pruning removes work (fewer filters), and quantization makes the remaining work cheaper (int8 instead of FP32).
- **Distilled + static int8:**
  - **vs baseline:** 37× smaller (110 KB) and 5.4× faster at batch 128, for 1.7 % less accuracy.

**Unstructured pruning is the weakest combination.**
- **No gain on its own:** the 90 %-sparse model is as big and as slow as the baseline in FP32, because the zeros are still stored and multiplied.
- **Quantization makes it smaller, but not more than for the baseline:** it shrinks to 1,042 KB, the same as the quantized baseline (the zeros would only shrink further with a sparse format or compression).

**Dynamic quantization is the only variant that gets slower,** as explained in 3.2.

**Accuracy cost of int8 is small everywhere:** at most −0.22 % for the baseline, −0.05 % for the pruned model and −0.06 % for the student.

### 3.6 Deployment choice

| target | typical limits | variant I would deploy | why |
|---|---|---|---|
| **Cloud** (server CPU, many requests, batching) | throughput and accuracy matter; memory is not a problem | **Pruned (50 % filters) + static int8** | Highest throughput of the accurate models (21,500 img/s at batch 128, 4× the baseline) at 92.35 %. The most accurate variant (90 % unstructured + int8, 92.42 %) is only 7 images better but 2.2× slower. Running it through ONNX Runtime is the next step, since ORT already gave 2.6× at batch 128 for the FP32 baseline. |
| **Edge** (e.g. Raspberry Pi-class board or industrial PC; CPU only, one image at a time) | low single-image latency, MBs of memory | **Pruned (50 % filters) + static int8** | Fastest single-image latency among the >92 % models (0.44 ms), only 471 KB, with no accuracy loss vs the baseline. On an ARM board it would use the qnnpack backend. |
| **Mobile** (phone app) | battery, app size, latency; ARM CPU | **Distilled + static int8** | 110 KB and the fastest variant (0.37 ms, 28,900 img/s), so the least work and energy per prediction. The cost is about 2.4 % accuracy vs the pruned model; if that matters more than battery, the pruned + int8 model (471 KB) also fits easily on a phone. |
| **TinyML** (microcontroller, ~256 KB – 1 MB flash, tens to hundreds of KB RAM) | everything must fit in flash/RAM; integer-only maths preferred | **Distilled + static int8** | The only variant whose weights (110 KB) fit in a typical microcontroller's flash, and its largest activation (16 × 28 × 28 int8 = 12.5 KB) fits in RAM. Fully int8 suits MCUs without a floating-point unit. It would still need converting to a microcontroller runtime (e.g. TFLite Micro), which I did not test. |

## 4. Conclusions

1. Lowering precision costs almost nothing down to 4 bits and breaks at 2 bits. Per-channel scales are always more accurate than one scale for the whole tensor (2.5–3.3× lower MSE), and at 2 bits they decide whether the model works (87.5 % vs 49.0 % for fc1). For deployment, 8-bit per-channel weights are a safe default.
2. How you quantize matters more than whether you quantize. Dynamic quantization only covers the linear layers, so for this CNN it shrank the file 2.4× but made it slightly slower. Static quantization covers the conv layers too: 3.9× smaller and 1.6–2.5× faster for −0.22 % accuracy. It depends on calibration data with realistic ranges, though; blank calibration images cost 10.4 % accuracy.
3. The best results come from combining methods. Structured pruning plus static int8 gave a model 8.7× smaller and about 4× faster than the baseline with no accuracy loss (92.35 %), so I would use it for cloud and edge. The distilled student plus static int8 (110 KB, 0.37 ms, 90 %) is the choice for mobile and TinyML. ONNX export kept the outputs within 1.1e-5 of PyTorch and made inference 2.6–8.6× faster, so exporting is worth doing before deployment.