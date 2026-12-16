# Lab 9 — Benchmarking

## 1. Goal

Measure the speed and energy of Fashion-MNIST CNN inference on my laptop CPU in a way that can be repeated and trusted. Report latency distributions instead of single numbers, find where batching and extra threads stop helping, place the workloads on a roofline to see whether they are limited by compute or by memory, estimate energy and carbon, and compare PyTorch with ONNX Runtime using a statistically honest test.

## 2. Method

- **Protocol:** written and committed before any measurement (`protocol.md`), following the benchmark components of Reddi §12.4.
- **Model:** the Lab 7 baseline CNN (1,044,490 parameters, about 15.5 M MACs per image), FP32, `eval()` and `torch.inference_mode()`.
- **Inputs:** Fashion-MNIST test images, chosen with seed 42.
- **Harness:**
  - 10 warm-up calls (not counted), then 100 timed calls with `time.perf_counter()`.
  - Seed 42.
  - Results reported as p50, p95 and p99.
- **Runtime comparison:** PyTorch and ONNX Runtime (opset 17) both used 8 threads.
  - 5 rounds × (10 + 100) calls per runtime, with the order alternating each round.
  - A difference only counts if it is larger than the run-to-run spread of the round medians **and** the bootstrap 95 % confidence interval of the median difference excludes 0. A Mann-Whitney U test is added as a check.
- **Energy:** CodeCarbon 2.4.2 in offline mode, country Lithuania.
- **System:** Acer Nitro V15, Intel Core 5 210H (8 cores: 4 P + 4 E, 12 logical CPUs), 16 GB LPDDR5-4800, Windows 11, Python 3.11.8, torch 2.3.1 (CPU), onnxruntime 1.18.0. Versions are in `results/versions.txt`.
- **Controlled conditions:** each script saved `environment.json` just before measuring.

| task | time | plugged in | CPU load just before | processes |
|---|---|---|---|---|
| 2 latency | 13:40 | yes | 16.6 % | 231 |
| 3 batch | 13:41 | yes | 31.6 % | 231 |
| 4 threads | 13:41 | yes | 24.4 % | 228 |
| 5 roofline | 13:42 | yes | 10.7 % | 227 |
| 6 energy | 13:42 | yes | 14.2 % | 227 |
| 7 comparison | 13:46 | yes | 27.6 % | 228 |

**Deviations from the protocol:**
- **Background CPU load:** the laptop was always plugged in, but before Tasks 3, 4 and 7 the CPU was already 24–32 % busy with background processes, above the 20 % warning limit. Its effect is visible in the batch-1 result of Task 3 (see 3.2).
- **CPU frequency:** Windows reports the base frequency of 2.2 GHz for every run, so the real turbo frequency during the measurements is unknown.

## 3. Results

### 3.1 Task 2 — Single-sample latency (batch 1, 100 calls)

| mean | std | min | **p50** | **p95** | **p99** | max | throughput (from p50) |
|---|---|---|---|---|---|---|---|
| 1.326 ms | 0.131 ms | 1.141 ms | **1.304 ms** | **1.543 ms** | **1.803 ms** | 1.813 ms | 767 img/s |

Cold start:

| loading the model | first call | warm-up calls 2–10 (mean) | steady p50 |
|---|---|---|---|
| 28.4 ms | **7.14 ms** | 1.36 ms | 1.30 ms |

- **The distribution is narrow:** p99 is only 38 % above p50, so a single image normally takes 1.2–1.5 ms.
- **The first call is 5.5× slower than normal.** On the first call PyTorch has to pick and set up its kernels, allocate memory and load code into the CPU caches. From the second call on, latency is already at its steady value. This is why warm-up calls are excluded from the percentiles: one cold call would push the mean and p99 up while saying nothing about normal operation.

![Latency](results/task2_latency/latency.png)

### 3.2 Task 3 — Throughput vs batch size (p50 of 100 calls each)

| batch size | p50 (ms) | p95 (ms) | p99 (ms) | throughput (img/s) | time per image (ms) | gain vs previous batch |
|---|---|---|---|---|---|---|
| 1 | 1.70 | 5.25 | 8.13 | 590 | 1.696 | – |
| 2 | 1.61 | 1.89 | 2.59 | 1,243 | 0.804 | +111 % |
| 4 | 1.82 | 2.73 | 3.07 | 2,203 | 0.454 | +77 % |
| 8 | 1.99 | 2.85 | 3.15 | 4,020 | 0.249 | +83 % |
| 16 | 3.56 | 4.61 | 8.52 | 4,498 | 0.222 | +12 % |
| 32 | 6.02 | 6.78 | 7.41 | 5,319 | 0.188 | +18 % |
| 64 | 11.47 | 12.26 | 12.50 | 5,582 | 0.179 | **+5 %** |
| 128 | 22.55 | 23.93 | 24.31 | 5,677 | 0.176 | +2 % |

- **Throughput stops improving at batch 64,** where doubling the batch from 32 gives only +5 % (and 128 adds just +2 %). The highest throughput is 5,677 img/s at batch 128.
- **Up to batch 8, a bigger batch is almost free.** A batch of 8 takes nearly as long as a single image (2.0 vs 1.7 ms), because a single image does not keep the CPU's cores and vector units busy, and the fixed cost per call dominates.
- **From batch 16–32 on,** the cores are full and the time grows in proportion to the batch, so throughput levels off at about 5,600 img/s.
- **The trade-off:** the latency of one request goes up from 1.7 ms to 22.5 ms at batch 128.
- **Noisy batch-1 row:** this run started with 31.6 % background CPU load. Its p50 (1.70 ms) is higher than in Task 2 (1.30 ms), and p95/p99 show spikes (5.3 / 8.1 ms). Against the clean Task 2 value (767 img/s), the real gain from batching is about 7.4×, not 9.6×.

![Throughput](results/task3_batch/throughput.png)

### 3.3 Task 4 — Thread scaling (p50 of 100 calls each)

| threads | batch 1 p50 (ms) | batch 1 speedup | batch 64 p50 (ms) | batch 64 speedup | batch 64 efficiency |
|---|---|---|---|---|---|
| 1 | 1.02 | 1.00× | 32.85 | 1.00× | 100 % |
| 2 | 1.03 | 1.00× | 18.27 | 1.80× | 90 % |
| 4 | 1.03 | 0.99× | 11.64 | 2.82× | 71 % |
| 8 | 1.23 | 0.83× | 11.39 | 2.88× | 36 % |
| 12 (max) | 1.10 | 0.93× | 13.75 | 2.39× | 20 % |

Efficiency = speedup ÷ ideal speedup.

**Batch 1 does not scale at all:** 1 thread is as fast as any other setting, and 8 threads is even 17 % slower. A single 28 × 28 image gives each layer only a small amount of work. Splitting it across threads costs more in coordination than it saves.

**Batch 64 scales well only up to 4 threads** (2.8×), then flattens, and gets worse at 12 threads. Why it stays far from linear:
1. **Different core types.** The CPU has only 4 fast P-cores. Threads 5–8 land on slower E-cores, and the work is split evenly, so everyone waits for the slowest thread.
2. **Hyper-threading.** The 12 logical CPUs are 4 P-cores with 2 hardware threads each, plus 4 E-cores. Two threads on one P-core share the same arithmetic units, so they give almost no extra compute.
3. **Shared limits.** All cores share the same memory bandwidth, last-level cache and power limit (45 W). The more cores are active, the lower each one's turbo clock.
4. **Parts that don't parallelize:** synchronisation after every layer, Python overhead, and memory allocation (Amdahl's law). By Amdahl's law, a speedup of 2.82× at 4 threads and 2.88× at 8 threads means roughly 15–25 % of the time does not parallelize.
5. **Background processes:** with 12 threads my threads also compete with the 24 % background load that was already running.

**Practical result:** for this model, 4 threads give almost all of the benefit. 1 thread is best for single images.

![Threads](results/task4_threads/threads.png)

### 3.4 Task 5 — Roofline

**Peaks (no FLOP/s value is published by Intel for this CPU, so I derived them from its specifications):**
- **Compute:** 4 P-cores × 32 FP32 FLOP/cycle × 4.8 GHz + 4 E-cores × 16 FLOP/cycle × 3.6 GHz = **845 GFLOP/s**. This is theoretical, with every core at maximum turbo doing AVX2 FMA.
- **Memory:** LPDDR5-4800 on a 128-bit bus = **76.8 GB/s**.
- **Ridge point:** 845 / 76.8 = **11.0 FLOP/byte**.

| workload | arithmetic intensity (FLOP/byte) | achieved | % of roof | class |
|---|---|---|---|---|
| matmul n = 128 | 21.3 | 89 GFLOP/s | 11 % | compute-bound |
| matmul n = 256 | 42.7 | 148 GFLOP/s | 18 % | compute-bound |
| matmul n = 512 | 85.3 | 353 GFLOP/s | 42 % | compute-bound |
| matmul n = 1024 | 170.7 | **438 GFLOP/s** | 52 % | compute-bound |
| matmul n = 2048 | 341.3 | 317 GFLOP/s | 38 % | compute-bound |
| add N = 65,536 (0.8 MB) | 0.083 | 167 GB/s | 218 % * | memory-bound |
| add N = 1,048,576 (12.6 MB) | 0.083 | 152 GB/s | 198 % * | memory-bound |
| add N = 8,388,608 (101 MB) | 0.083 | 24.3 GB/s | 32 % | memory-bound |
| add N = 33,554,432 (403 MB) | 0.083 | **23.6 GB/s** | 31 % | memory-bound |
| CNN inference, batch 1 | 6.1 | 33.6 GFLOP/s | 7 % | memory-bound |
| CNN inference, batch 128 | 33.8 | 168 GFLOP/s | 20 % | compute-bound |

\* above 100 % because these arrays fit in the CPU caches, which are much faster than main memory. The roof only describes main memory.

![Roofline](results/task5_roofline/roofline.png)

**Matrix multiplication is compute-bound.** It does about n/6 FLOP per byte, which is far right of the ridge.
- **Best result:** 438 GFLOP/s at n = 1024, about half of the theoretical peak.
- **Why not more:** the peak assumes all 8 cores at full turbo at the same time. In reality, the all-core turbo is lower, the 45 W power limit pulls the clock down, and E-cores are slower.
- **Smaller matrices** are further below the roof, because there is too little work per call to keep all cores busy.
- **At n = 2048** performance drops again, probably because the CPU heats up and lowers its clock during the longer run.

**Element-wise add is memory-bound.** It does 1 FLOP for every 12 bytes (0.083 FLOP/byte), far left of the ridge.
- **Small arrays** stay in cache and reach 150–170 GB/s.
- **Arrays of 100 MB and more** have to come from main memory, and the speed falls to about **24 GB/s**. This is the real memory bandwidth of the laptop.
- **That is only 31 % of the 76.8 GB/s I assumed.** Task Manager shows "4 of 8" memory slots used, so the memory bus may only be 64 bits wide (38.4 GB/s peak). Then 24 GB/s would be a more typical 61 %. I cannot tell which from software alone.
- **The classification does not change either way.** With 38.4 GB/s the ridge moves to 22 FLOP/byte, and all workloads stay in the same class.

**The CNN:**
- **Batch 1:** intensity 6.1 FLOP/byte. The weights (4.2 MB) have to be read for a single image, so it sits on the memory-bound side.
- **Batch 128:** the same weights are reused for 128 images, which moves it to 33.8 FLOP/byte, on the compute-bound side.
- **Neither is close to its roof.** At batch 1 it reaches only 33.6 GFLOP/s and 5.5 GB/s, 7 % of the roof. Its real limit is software overhead per layer and per call, not the hardware. Task 7 confirms this: ONNX Runtime runs the same calculation 6× faster.

### 3.5 Task 6 — Energy and carbon (CodeCarbon, offline, Lithuania)

| run | work | time (s) | energy (Wh) | CPU energy (Wh) | RAM energy (Wh) | CPU power used (W) | CO₂-eq (g) |
|---|---|---|---|---|---|---|---|
| Training | 1 epoch, 60,000 images, batch 128 | 40.9 | 0.550 | 0.483 | 0.067 | 42.5 | 0.108 |
| Inference | 5 × 10,000 test images, batch 256 | 17.2 | 0.231 | 0.203 | 0.028 | 42.5 | 0.045 |

- **Per image:** inference costs about **0.0046 Wh and 0.9 mg CO₂-eq per 1,000 images**.
- **Training vs inference:** one training epoch uses the energy of about **119,000 inferences**. Full training (10 epochs in Lab 7) would equal about 1.2 million predictions.
- **Grid intensity used by CodeCarbon:** 196 g CO₂-eq / kWh for Lithuania.

**These are estimates, not measurements:**
1. **No power sensor was read.** CodeCarbon has no access to the CPU's real power use on Windows without extra tools (Intel Power Gadget). The CPU power is a fixed **42.5 W** for both runs, even though training and inference load the CPU differently. That looks like CodeCarbon's default when it can't measure: 50 % of an assumed 85 W. Energy is therefore just 42.5 W × time.
2. **RAM is also a rule of thumb:** 3 W per 8 GB, which gives 5.9 W for 16 GB.
3. **"Machine" mode** counts the whole laptop's estimated power, including background processes, not only my script.
4. **Missing parts:** the screen, the SSD and charger losses are not included at all.
5. **The carbon figure uses a yearly average for the Lithuanian grid,** not the actual mix at that hour.

So these numbers are useful for comparing my own runs (training vs inference, model vs model), but not as exact absolute values.

### 3.6 Task 7 — PyTorch vs ONNX Runtime (5 rounds × 100 calls each, 8 threads for both)

The ONNX export matches PyTorch within 9.5e-6 on 128 test images.

| batch | PyTorch p50 | ORT p50 | PyTorch p95 | ORT p95 | difference | faster | speedup |
|---|---|---|---|---|---|---|---|
| 1 | 1.099 ms | **0.176 ms** | 1.803 ms | 0.217 ms | 0.923 ms | ONNX Runtime | **6.2×** |
| 128 | 22.84 ms | **9.33 ms** | 24.56 ms | 10.49 ms | 13.51 ms | ONNX Runtime | **2.4×** |

| batch | PyTorch round medians (ms) | ORT round medians (ms) | run-to-run spread | bootstrap 95 % CI of the difference | Mann-Whitney p | difference larger than the noise? |
|---|---|---|---|---|---|---|
| 1 | 1.205, 1.074, 1.058, 1.126, 1.051 | 0.176, 0.175, 0.179, 0.175, 0.175 | 0.154 ms | [0.911, 0.933] ms | ≈ 1e-158 | **yes** (6× the spread) |
| 128 | 22.62, 22.59, 23.02, 23.22, 23.28 | 8.98, 9.42, 9.49, 9.28, 9.61 | 0.694 ms | [13.34, 13.68] ms | ≈ 1e-165 | **yes** (19× the spread) |

- **The difference is real:** ONNX Runtime is faster in every single one of the 5 rounds, at both batch sizes. Even the slowest ORT round is far faster than the fastest PyTorch round.
- **The test is fair:** the order of the two runtimes alternated between rounds, so drift in the laptop's speed (heat, background load) could not favour either one.
- **ORT is also more stable at batch 1:** its round medians differ by only 0.004 ms. PyTorch's differ by 0.15 ms, and PyTorch has occasional spikes (p99 up to 9.9 ms in round 1).
- **Why ORT is faster:** it optimizes the whole graph once when the session is created, fusing layers and choosing kernels in advance. Each call is then mostly the computation itself. PyTorch's eager mode goes through Python and its dispatcher for every layer on every call. That overhead dominates for a single small image (6.2×) and matters less when a batch of 128 gives each layer more work (2.4×).

![Runtime comparison](results/task7_compare/compare.png)

## 4. Conclusions

1. One number is not enough to describe latency. For a single image the p50 was 1.30 ms but the p99 was 1.80 ms, and the very first call took 7.1 ms (5.5× the normal value). Background load shows up mainly in the tail: in Task 3, starting with 32 % CPU load, p99 rose to 8.1 ms. Warm-up, percentiles and recording the conditions are what make the numbers trustworthy.
2. More parallel work only helps until the hardware is full. Batching raised throughput up to batch 64 (about 5,600 img/s, 7× single images) and then stopped. Extra threads did nothing for single images and gave at most 2.9× for batch 64, with 4 threads already giving almost all of it. Only 4 of the 8 cores are fast P-cores, and the threads share memory, cache and power. On the roofline, large matrix multiplications are compute-bound (up to 438 GFLOP/s, half the theoretical peak) and element-wise adds are memory-bound (about 24 GB/s from main memory). The CNN at batch 1 reaches only 7 % of its roof, so its real limit is framework overhead, not the hardware.
3. The runtime matters as much as the hardware. ONNX Runtime was 6.2× faster than PyTorch for single images and 2.4× faster at batch 128. The difference was far larger than the run-to-run variation in all 5 alternating rounds. Energy follows time: one training epoch used as much energy as about 119,000 predictions. But on this laptop CodeCarbon could only estimate power (a fixed 42.5 W), so energy and carbon values are comparisons, not exact measurements.