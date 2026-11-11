# Lab 5 – Frameworks and Automatic Differentiation

## 1. Objective
The objective of this lab was to implement an automatic differentiation engine, verify gradient calculations against PyTorch, train a small neural network, and analyse PyTorch computation graphs and tensor performance.

## 2. Automatic Differentiation Engine
Implemented a `Value` class supporting:
- Addition and multiplication
- Power operations
- ReLU activation
- Backpropagation
- Topological sorting and gradient accumulation

Test expression: `c = a * b + a`

For `a = 2` and `b = 3`:
- Output: `c = 8`
- Gradient of a: `4`
- Gradient of b: `2`

## 3. Gradient Verification
Tested the expression:

`((a * b + c) ** 2).relu().sum()`

Input values: `a = 2`, `b = 3`, `c = 1`.

| Variable | Custom | PyTorch | Numerical |
|---|---:|---:|---:|
| a | 42 | 42 | 42 |
| b | 28 | 28 | 28 |
| c | 14 | 14 | 14 |

Maximum absolute differences:
- Custom vs PyTorch: `0.0`
- Custom vs Numerical: `3.9138 × 10⁻⁹`

**Result: PASS.** Both differences are below the required `1e-6` tolerance.

## 4. Neural Network Training
Trained a neural network using the `make_moons` dataset.

- Architecture: 2 → 8 → 1
- Training samples: 128
- Epochs: 15
- Runs: 5

| Measurement | Custom Engine | PyTorch |
|---|---:|---:|
| Median training time | 1.1094 s | 1.8649 s |

The custom engine was approximately 1.68 times faster in this experiment. These timings are specific to the tested CPU environment and may vary between runs.

## 5. PyTorch Analysis

**Environment:** PyTorch 2.3.1+cpu, CPU.

### Computation Graph
Inspected the autograd graph, including:
- `SigmoidBackward0`
- `AddmmBackward0`
- `ReluBackward0`
- `AccumulateGrad`
- `TBackward0`

### Eager vs Traced Execution

| Execution | Median Time |
|---|---:|
| Eager | 0.073935 ms |
| Traced | 0.047370 ms |

Traced execution was approximately 1.56 times faster in this measurement. Warm-up was performed before timing, and tracing overhead was excluded.

### Tensor Properties

| Property | Original | Transposed |
|---|---|---|
| Shape | (4, 6) | (6, 4) |
| Dtype | float32 | float32 |
| Device | CPU | CPU |
| Contiguous | True | False |
| Stride | (6, 1) | (1, 6) |

### Contiguous vs Non-contiguous Performance

| Tensor | Median Time |
|---|---:|
| Contiguous | 0.073240 ms |
| Non-contiguous | 0.068381 ms |

The non-contiguous tensor was slightly faster in this particular measurement. This result should not be generalised to other tensor sizes or operations.

## 6. Conclusion
The custom automatic differentiation engine successfully calculated gradients and matched PyTorch autograd within the required tolerance. Both neural network implementations completed training. PyTorch analysis demonstrated computation graph inspection, eager and traced execution, and differences in tensor memory layout.