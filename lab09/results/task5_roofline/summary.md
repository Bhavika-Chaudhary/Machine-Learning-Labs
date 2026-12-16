## Task 5 - Roofline

Environment: timestamp = 2026-12-02T13:42:18, cpu = Intel(R) Core(TM) 5 210H, logical_cpus = 12, platform = Windows-10-10.0.26300-SP0, python = 3.11.8, torch = 2.3.1+cpu, torch_threads = 8, physical_cores = 8, ram_gb = 15.7, cpu_freq_mhz_now = 2200, cpu_freq_mhz_max = 2200, plugged_in = True, battery_percent = 92, cpu_load_percent_before = 10.7, processes_running = 227

Published / derived peaks: 844.8 GFLOP/s (4 P x 32 FP32 FLOP/cycle x 4.8 GHz + 4 E x 16 FP32 FLOP/cycle x 3.6 GHz (AVX2 FMA, theoretical)); 76.8 GB/s (16 GB LPDDR5-4800, 128-bit bus: 4800 MT/s x 16 B (38.4 GB/s if only a 64-bit bus is used)). Ridge point 11.0 FLOP/byte.

| workload | p50_ms | intensity_flop_per_byte | achieved_gflops | achieved_gbs | roof_gflops | percent_of_roof | roofline_class |
|---|---|---|---|---|---|---|---|
| matmul n=128 | 0.04705 | 21.33 | 89.15 | 4.179 | 844.8 | 10.55 | compute-bound |
| matmul n=256 | 0.2269 | 42.67 | 147.9 | 3.466 | 844.8 | 17.5 | compute-bound |
| matmul n=512 | 0.7597 | 85.33 | 353.3 | 4.141 | 844.8 | 41.83 | compute-bound |
| matmul n=1024 | 4.901 | 170.7 | 438.2 | 2.567 | 844.8 | 51.87 | compute-bound |
| matmul n=2048 | 54.14 | 341.3 | 317.3 | 0.9297 | 844.8 | 37.56 | compute-bound |
| add N=65,536 | 0.0047 | 0.08333 | 13.94 | 167.3 | 6.4 | 217.9 | memory-bound |
| add N=1,048,576 | 0.08265 | 0.08333 | 12.69 | 152.2 | 6.4 | 198.2 | memory-bound |
| add N=8,388,608 | 4.135 | 0.08333 | 2.029 | 24.34 | 6.4 | 31.7 | memory-bound |
| add N=33,554,432 | 17.05 | 0.08333 | 1.968 | 23.62 | 6.4 | 30.75 | memory-bound |
| CNN inference, batch 1 | 0.9221 | 6.119 | 33.58 | 5.488 | 469.9 | 7.145 | memory-bound |
| CNN inference, batch 128 | 23.6 | 33.84 | 167.9 | 4.961 | 844.8 | 19.87 | compute-bound |
