## Task 4 - Thread scaling

Environment: timestamp = 2026-12-02T13:41:49, cpu = Intel(R) Core(TM) 5 210H, logical_cpus = 12, platform = Windows-10-10.0.26300-SP0, python = 3.11.8, torch = 2.3.1+cpu, torch_threads = 8, physical_cores = 8, ram_gb = 15.7, cpu_freq_mhz_now = 2200, cpu_freq_mhz_max = 2200, plugged_in = True, battery_percent = 92, cpu_load_percent_before = 24.4, processes_running = 228

Default torch threads: 8

| batch_size | threads | p50_ms | p95_ms | speedup | ideal_speedup | parallel_efficiency | throughput_img_per_s |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 1.023 | 1.615 | 1 | 1 | 1 | 977.5 |
| 1 | 2 | 1.027 | 1.417 | 0.9963 | 2 | 0.4981 | 973.9 |
| 1 | 4 | 1.032 | 1.657 | 0.9912 | 4 | 0.2478 | 968.9 |
| 1 | 8 | 1.234 | 1.811 | 0.8289 | 8 | 0.1036 | 810.3 |
| 1 | 12 | 1.103 | 1.956 | 0.9277 | 12 | 0.07731 | 906.9 |
| 64 | 1 | 32.85 | 36.96 | 1 | 1 | 1 | 1,948 |
| 64 | 2 | 18.27 | 23.09 | 1.798 | 2 | 0.8992 | 3,503 |
| 64 | 4 | 11.64 | 17.57 | 2.823 | 4 | 0.7057 | 5,499 |
| 64 | 8 | 11.39 | 12.04 | 2.884 | 8 | 0.3605 | 5,617 |
| 64 | 12 | 13.75 | 15.61 | 2.389 | 12 | 0.1991 | 4,654 |
