## Task 2 - Pruning

Baseline test accuracy: 0.9164

| model | weight_sparsity | params | nonzero_params | acc_before_finetune | test_acc | acc_change_vs_baseline |
|---|---|---|---|---|---|---|
| global_0.00 | 0 | 1044490 | 1044490 | 0.9164 | 0.9283 | 0.0119 |
| global_0.25 | 0.25 | 1044490 | 783490 | 0.9164 | 0.9282 | 0.0118 |
| global_0.50 | 0.5 | 1044490 | 522490 | 0.9169 | 0.9307 | 0.0143 |
| global_0.75 | 0.75 | 1044490 | 261490 | 0.9115 | 0.929 | 0.0126 |
| global_0.90 | 0.9 | 1044490 | 104890 | 0.8348 | 0.9255 | 0.0091 |
| global_0.95 | 0.95 | 1044490 | 52690 | 0.3704 | 0.915 | -0.0014 |
| layer_0.00 | 0 | 1044490 | 1044490 | 0.9164 | 0.9283 | 0.0119 |
| layer_0.25 | 0.25 | 1044490 | 783490 | 0.8964 | 0.9303 | 0.0139 |
| layer_0.50 | 0.5 | 1044490 | 522490 | 0.8339 | 0.9291 | 0.0127 |
| layer_0.75 | 0.75 | 1044490 | 261490 | 0.4318 | 0.922 | 0.0056 |
| layer_0.90 | 0.9 | 1044490 | 104892 | 0.0918 | 0.8779 | -0.0385 |
| layer_0.95 | 0.95 | 1044490 | 52692 | 0.1001 | 0.8434 | -0.073 |
| structured_0.10 | 0.1216 | 917469 | 917469 | 0.9104 | 0.928 | 0.0116 |
| structured_0.25 | 0.2927 | 738794 | 738794 | 0.8827 | 0.9279 | 0.0115 |
| structured_0.50 | 0.5567 | 463050 | 463050 | 0.7443 | 0.924 | 0.0076 |

### Per-layer sparsity

| model | layer | sparsity |
|---|---|---|
| global_0.90 | features.0 | 0.1736 |
| global_0.90 | features.3 | 0.7547 |
| global_0.90 | features.6 | 0.8176 |
| global_0.90 | features.8 | 0.8405 |
| global_0.90 | fc1 | 0.9224 |
| global_0.90 | fc2 | 0.682 |
| global_0.95 | features.0 | 0.2569 |
| global_0.95 | features.3 | 0.8515 |
| global_0.95 | features.6 | 0.8998 |
| global_0.95 | features.8 | 0.9179 |
| global_0.95 | fc1 | 0.9633 |
| global_0.95 | fc2 | 0.7961 |
| layer_0.90 | features.0 | 0.8993 |
| layer_0.90 | features.3 | 0.9 |
| layer_0.90 | features.6 | 0.9 |
| layer_0.90 | features.8 | 0.9 |
| layer_0.90 | fc1 | 0.9 |
| layer_0.90 | fc2 | 0.9 |
| layer_0.95 | features.0 | 0.9479 |
| layer_0.95 | features.3 | 0.95 |
| layer_0.95 | features.6 | 0.95 |
| layer_0.95 | features.8 | 0.95 |
| layer_0.95 | fc1 | 0.95 |
| layer_0.95 | fc2 | 0.95 |
