## Task 5 - Efficiency summary

### Data

| model | data_train_images | data_label_source |
|---|---|---|
| Baseline (dense) | 550000 | hard labels |
| Global unstructured 90% | 715000 | hard labels (baseline + fine-tune) |
| Layer-wise unstructured 90% | 715000 | hard labels (baseline + fine-tune) |
| Structured, 50% filters removed | 715000 | hard labels (baseline + fine-tune) |
| Student, no teacher | 550000 | hard labels |
| Student, distilled | 550000 | hard + teacher soft labels (needs trained teacher) |

### Model

| model | test_acc | model_params | model_nonzero_params | model_size_dense_kb | model_size_gzip_kb |
|---|---|---|---|---|---|
| Baseline (dense) | 0.9164 | 1044490 | 1044490 | 4,084 | 3,794 |
| Global unstructured 90% | 0.9255 | 1044490 | 104890 | 4,084 | 698.3 |
| Layer-wise unstructured 90% | 0.8779 | 1044490 | 104892 | 4,084 | 698.2 |
| Structured, 50% filters removed | 0.924 | 463050 | 463050 | 1,813 | 1,684 |
| Student, no teacher | 0.9026 | 98834 | 98834 | 389.7 | 360.4 |
| Student, distilled | 0.9003 | 98834 | 98834 | 389.8 | 360.4 |

### Compute

| model | compute_macs_dense | compute_macs_effective | compute_latency_b1_ms | compute_latency_b128_ms |
|---|---|---|---|---|
| Baseline (dense) | 15480576 | 15480576 | 1.139 | 23.96 |
| Global unstructured 90% | 15480576 | 2946816 | 0.9167 | 23.54 |
| Layer-wise unstructured 90% | 15480576 | 1548401 | 1.04 | 23.65 |
| Structured, 50% filters removed | 4128256 | 4128256 | 0.725 | 9.276 |
| Student, no teacher | 1994736 | 1994736 | 0.5277 | 7.535 |
| Student, distilled | 1994736 | 1994736 | 0.5761 | 7.468 |

### Energy

| model | energy_train_wh | energy_infer_wh_per_10k | energy_method |
|---|---|---|---|
| Baseline (dense) | 20.21 | 0.0435 | codecarbon |
| Global unstructured 90% | 22.24 | 0.04244 | codecarbon |
| Layer-wise unstructured 90% | 21.8 | 0.04239 | codecarbon |
| Structured, 50% filters removed | 21.05 | 0.028 | codecarbon |
| Student, no teacher | 2.534 | 0.02665 | codecarbon |
| Student, distilled | 8.967 | 0.0261 | codecarbon |

