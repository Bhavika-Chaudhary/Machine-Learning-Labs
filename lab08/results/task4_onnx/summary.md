## Task 4 - ONNX export

opset 17, onnxruntime 1.18.0, tolerance 0.0001, numerical check on the first 1000 test images (agreement and accuracy on all 10,000).

| model | onnx_file_kb | max_abs_diff | mean_abs_diff | prediction_agreement | torch_test_acc | ort_test_acc | within_tolerance | latency_b1_ms | latency_b128_ms | ort_latency_b1_ms | ort_latency_b128_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 4,083 | 1.144e-05 | 1.184e-06 | 1 | 0.9164 | 0.9164 | True | 1.004 | 25.09 | 0.1731 | 9.495 |
| structured_0.50 | 1,811 | 1.144e-05 | 1.169e-06 | 1 | 0.924 | 0.924 | True | 1.394 | 36.19 | 0.5391 | 30.52 |
| student_distilled | 388.2 | 1.144e-05 | 1.151e-06 | 1 | 0.9003 | 0.9003 | True | 0.5092 | 7.424 | 0.0592 | 1.436 |
