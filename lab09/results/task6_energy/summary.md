## Task 6 - Energy and carbon (CodeCarbon)

Environment: timestamp = 2026-12-02T13:42:50, cpu = Intel(R) Core(TM) 5 210H, logical_cpus = 12, platform = Windows-10-10.0.26300-SP0, python = 3.11.8, torch = 2.3.1+cpu, torch_threads = 8, physical_cores = 8, ram_gb = 15.7, cpu_freq_mhz_now = 2200, cpu_freq_mhz_max = 2200, plugged_in = True, battery_percent = 92, cpu_load_percent_before = 14.2, processes_running = 227

| run | duration_s | work | energy_kwh | cpu_energy_kwh | ram_energy_kwh | cpu_power_w | ram_power_w | emissions_kg_co2eq | country | cpu_model_seen_by_codecarbon | tracking_mode |
|---|---|---|---|---|---|---|---|---|---|---|---|
| training | 40.89 | 60,000 training images (1 epoch, batch 128) | 5.499e-04 | 4.828e-04 | 6.707e-05 | 42.5 | 5.906 | 1.076e-04 | Lithuania | Intel(R) Core(TM) 5 210H | machine |
| inference | 17.19 | 50,000 test images (5 passes, batch 256) | 2.309e-04 | 2.028e-04 | 2.817e-05 | 42.5 | 5.906 | 4.520e-05 | Lithuania | Intel(R) Core(TM) 5 210H | machine |

### Derived

| inference_wh_per_1000_images | training_g_co2eq | inference_mg_co2eq_per_1000_images | images_inferred_for_energy_of_one_training_epoch | grid_intensity_g_per_kwh |
|---|---|---|---|---|
| 0.004619 | 0.1076 | 0.904 | 119,044 | 195.7 |
