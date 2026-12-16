## Task 3 - Throughput vs batch size

Environment: timestamp = 2026-12-02T13:41:21, cpu = Intel(R) Core(TM) 5 210H, logical_cpus = 12, platform = Windows-10-10.0.26300-SP0, python = 3.11.8, torch = 2.3.1+cpu, torch_threads = 8, physical_cores = 8, ram_gb = 15.7, cpu_freq_mhz_now = 2200, cpu_freq_mhz_max = 2200, plugged_in = True, battery_percent = 92, cpu_load_percent_before = 31.6, processes_running = 231

| batch_size | p50_ms | p95_ms | p99_ms | throughput_img_per_s | latency_per_image_ms | gain_vs_previous |
|---|---|---|---|---|---|---|
| 1 | 1.696 | 5.254 | 8.131 | 589.7 | 1.696 |  |
| 2 | 1.609 | 1.894 | 2.588 | 1,243 | 0.8044 | 1.108 |
| 4 | 1.816 | 2.731 | 3.069 | 2,203 | 0.454 | 0.772 |
| 8 | 1.99 | 2.853 | 3.148 | 4,020 | 0.2487 | 0.825 |
| 16 | 3.557 | 4.61 | 8.522 | 4,498 | 0.2223 | 0.1188 |
| 32 | 6.017 | 6.779 | 7.413 | 5,319 | 0.188 | 0.1825 |
| 64 | 11.47 | 12.26 | 12.5 | 5,582 | 0.1791 | 0.04954 |
| 128 | 22.55 | 23.93 | 24.31 | 5,677 | 0.1761 | 0.01703 |

Throughput stops improving at batch 64: doubling the batch from 32 gave only +5.0%. Highest throughput: 5,677 img/s at batch 128 (9.6x batch 1).
