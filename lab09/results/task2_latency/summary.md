## Task 2 - Single-sample latency

Environment: timestamp = 2026-12-02T13:40:52, cpu = Intel(R) Core(TM) 5 210H, logical_cpus = 12, platform = Windows-10-10.0.26300-SP0, python = 3.11.8, torch = 2.3.1+cpu, torch_threads = 8, physical_cores = 8, ram_gb = 15.7, cpu_freq_mhz_now = 2200, cpu_freq_mhz_max = 2200, plugged_in = True, battery_percent = 91, cpu_load_percent_before = 16.6, processes_running = 231

Model: {'channels': [32, 64, 128, 128], 'hidden': 128, 'dropout': 0.3}. Warm-up 10, repetitions 100, batch 1, seed 42.

| n | mean_ms | std_ms | min_ms | p50_ms | p95_ms | p99_ms | max_ms | throughput_img_per_s |
|---|---|---|---|---|---|---|---|---|
| 100 | 1.326 | 0.1311 | 1.141 | 1.304 | 1.543 | 1.803 | 1.813 | 766.7 |

### Cold start

| model_load_ms | first_call_ms | warmup_mean_ms | warmup_calls_2_to_10_mean_ms | steady_p50_ms | first_call_vs_p50 |
|---|---|---|---|---|---|
| 28.45 | 7.145 | 1.938 | 1.36 | 1.304 | 5.478 |
