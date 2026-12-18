import math
import numpy as np

class Value:
    def __init__(self, data, parents=(), back=None):
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._back = back

    def __add__(self, other):
        pass

    def __mul__(self, other):
        pass

    def __pow__(self, k):
        pass

    def tanh(self):
        pass

    def exp(self):
        pass

    def log(self):
        pass

    def relu(self):
        pass

    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return (-self) + other
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * (other ** -1 if isinstance(other, Value) else 1.0 / other)
    def __rtruediv__(self, other): return Value(other) * self ** -1

    def backward(self):
        pass

def numerical_grad(f, x, h=1e-5):
    pass

def linear_backward(X, W, dY):
    pass

def softmax_ce(logits, y):
    pass
