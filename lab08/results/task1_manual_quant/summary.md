## Task 1 - Manual quantization

FP32 test accuracy: 0.9164

| tensor | bits | scaling | levels_used | mse | max_abs_error | sqnr_db | storage_kb | test_acc_with_tensor_quantized |
|---|---|---|---|---|---|---|---|---|
| fc1.weight | 8 | per-tensor | 200 | 1.019e-06 | 0.001746 | 33.18 | 784 | 0.9165 |
| fc1.weight | 8 | per-channel | 255 | 3.086e-07 | 0.001746 | 38.36 | 784.5 | 0.9163 |
| fc1.weight | 4 | per-tensor | 15 | 2.425e-04 | 0.03168 | 9.41 | 392 | 0.9162 |
| fc1.weight | 4 | per-channel | 15 | 9.857e-05 | 0.03168 | 13.32 | 392.5 | 0.9164 |
| fc1.weight | 2 | per-tensor | 3 | 0.002095 | 0.2218 | 0.04468 | 196 | 0.4896 |
| fc1.weight | 2 | per-channel | 3 | 0.001892 | 0.2211 | 0.4883 | 196.5 | 0.8752 |
| features.8.weight | 8 | per-tensor | 196 | 7.700e-07 | 0.00152 | 37.13 | 144 | 0.9165 |
| features.8.weight | 8 | per-channel | 253 | 2.962e-07 | 0.001518 | 41.28 | 144.5 | 0.9163 |
| features.8.weight | 4 | per-tensor | 13 | 2.544e-04 | 0.02758 | 11.94 | 72 | 0.9155 |
| features.8.weight | 4 | per-channel | 15 | 9.789e-05 | 0.02757 | 16.09 | 72.5 | 0.9158 |
| features.8.weight | 2 | per-tensor | 3 | 0.003853 | 0.193 | 0.1386 | 36 | 0.6271 |
| features.8.weight | 2 | per-channel | 3 | 0.003098 | 0.1925 | 1.085 | 36.5 | 0.9041 |

### int8 example

| tensor | max_abs_w | scale = max_abs_w / 127 | int8_min | int8_max | first_weight | first_weight_int8 | first_weight_restored |
|---|---|---|---|---|---|---|---|
| fc1.weight | 0.4436 | 0.003493 | -118 | 127 | 0.01763 | 5 | 0.01746 |
