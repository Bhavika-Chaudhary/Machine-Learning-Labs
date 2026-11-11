import math


class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.6f}, grad={self.grad:.6f})"

    # Addition
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    # Negation and subtraction
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-self._to_value(other))

    def __rsub__(self, other):
        return self._to_value(other) + (-self)

    # Multiplication
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    # Power
    def __pow__(self, power):
        if not isinstance(power, (int, float)):
            raise TypeError("Power must be an integer or float.")

        out = Value(self.data ** power, (self,), f"**{power}")

        def _backward():
            self.grad += (
                power * (self.data ** (power - 1)) * out.grad
            )

        out._backward = _backward
        return out

    # Division
    def __truediv__(self, other):
        other = self._to_value(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return self._to_value(other) * (self ** -1)

    # ReLU
    def relu(self):
        out = Value(max(0.0, self.data), (self,), "ReLU")

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    # Exponential
    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    # Natural logarithm
    def log(self):
        if self.data <= 0:
            raise ValueError("Logarithm input must be positive.")

        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    # Sigmoid
    def sigmoid(self):
        return 1.0 / (1.0 + (-self).exp())

    # Scalar sum: included for compatibility with the lab expression.
    def sum(self):
        return self

    @staticmethod
    def _to_value(value):
        return value if isinstance(value, Value) else Value(value)

    # Backpropagation
    def backward(self):
        topological_order = []
        visited = set()

        def build_topology(node):
            if node not in visited:
                visited.add(node)

                for parent in node._prev:
                    build_topology(parent)

                topological_order.append(node)

        build_topology(self)

        # Reset gradients to avoid accidental accumulation
        # from previous backward() calls.
        for node in topological_order:
            node.grad = 0.0

        self.grad = 1.0

        for node in reversed(topological_order):
            node._backward()


if __name__ == "__main__":
    a = Value(2.0)
    b = Value(3.0)
    c = a * b + a

    print("a:", a)
    print("b:", b)
    print("c = a*b + a:", c)

    c.backward()

    print("\nAfter backward:")
    print("a:", a)
    print("b:", b)
