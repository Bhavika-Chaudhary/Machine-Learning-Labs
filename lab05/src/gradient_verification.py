import os
import sys

import torch

sys.path.insert(
    0,
    os.path.dirname(os.path.abspath(__file__))
)

from autograd_engine import Value


def custom_gradient(a_value, b_value, c_value):
    a = Value(a_value)
    b = Value(b_value)
    c = Value(c_value)

    result = ((a * b + c) ** 2).relu().sum()
    result.backward()

    return result.data, [a.grad, b.grad, c.grad]


def pytorch_gradient(a_value, b_value, c_value):
    a = torch.tensor(a_value, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(b_value, dtype=torch.float64, requires_grad=True)
    c = torch.tensor(c_value, dtype=torch.float64, requires_grad=True)

    result = torch.relu((a * b + c) ** 2).sum()
    result.backward()

    return result.item(), [
        a.grad.item(),
        b.grad.item(),
        c.grad.item()
    ]


def numerical_gradient(function, values, epsilon=1e-6):
    gradients = []

    for i in range(len(values)):
        plus = values.copy()
        minus = values.copy()

        plus[i] += epsilon
        minus[i] -= epsilon

        f_plus = function(*plus)
        f_minus = function(*minus)

        gradient = (f_plus - f_minus) / (2 * epsilon)
        gradients.append(gradient)

    return gradients


def scalar_function(a, b, c):
    return max(0.0, (a * b + c) ** 2)


def main():
    # Chosen values keep the ReLU input positive,
    # avoiding the non-differentiable point at zero.
    values = [2.0, 3.0, 1.0]

    custom_loss, custom_grads = custom_gradient(*values)
    torch_loss, torch_grads = pytorch_gradient(*values)

    numerical_grads = numerical_gradient(
        scalar_function,
        values
    )

    print("=" * 60)
    print("LAB 5 - GRADIENT VERIFICATION")
    print("=" * 60)

    print(f"\nInput values: {values}")
    print(f"Custom engine output: {custom_loss:.10f}")
    print(f"PyTorch output:       {torch_loss:.10f}")

    print("\nGradient comparison:")
    print(
        f"{'Variable':<12}"
        f"{'Custom':>15}"
        f"{'PyTorch':>15}"
        f"{'Numerical':>15}"
    )

    names = ["a", "b", "c"]

    for i, name in enumerate(names):
        print(
            f"{name:<12}"
            f"{custom_grads[i]:>15.8f}"
            f"{torch_grads[i]:>15.8f}"
            f"{numerical_grads[i]:>15.8f}"
        )

    custom_diff = max(
        abs(custom_grads[i] - torch_grads[i])
        for i in range(3)
    )

    numerical_diff = max(
        abs(custom_grads[i] - numerical_grads[i])
        for i in range(3)
    )

    print("\nMaximum absolute differences:")
    print(f"Custom vs PyTorch:   {custom_diff:.12e}")
    print(f"Custom vs Numerical: {numerical_diff:.12e}")

    print("\nVerification:")
    if custom_diff < 1e-6 and numerical_diff < 1e-6:
        print("PASS: Gradient differences are below 1e-6.")
    else:
        print("FAIL: Gradient differences exceed 1e-6.")

    assert custom_diff < 1e-6, "PyTorch gradient check failed."
    assert numerical_diff < 1e-6, "Numerical gradient check failed."


if __name__ == "__main__":
    main()
