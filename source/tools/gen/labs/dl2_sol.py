import math
import numpy as np

class Value:
    def __init__(self, data, parents=(), back=None):
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._back = back

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))
        def back():
            self.grad += out.grad
            other.grad += out.grad
        out._back = back
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))
        def back():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._back = back
        return out

    def __pow__(self, k):
        out = Value(self.data ** k, (self,))
        def back():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._back = back
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))
        def back():
            self.grad += (1 - t * t) * out.grad
        out._back = back
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,))
        def back():
            self.grad += e * out.grad
        out._back = back
        return out

    def log(self):
        out = Value(math.log(self.data), (self,))
        def back():
            self.grad += out.grad / self.data
        out._back = back
        return out

    def relu(self):
        out = Value(max(self.data, 0.0), (self,))
        def back():
            self.grad += (self.data > 0) * out.grad
        out._back = back
        return out

    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return (-self) + other
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * (other ** -1 if isinstance(other, Value) else 1.0 / other)
    def __rtruediv__(self, other): return Value(other) * self ** -1

    def backward(self):
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in seen:
                    stack.append((p, False))
        self.grad = 1.0
        for node in reversed(order):
            if node._back:
                node._back()

def numerical_grad(f, x, h=1e-5):
    x = np.array(x, float)
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + h; fp = f(x)
        x[i] = old - h; fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * h)
    return g

def linear_backward(X, W, dY):
    return dY @ W.T, X.T @ dY, dY.sum(axis=0)

def softmax_ce(logits, y):
    Z = logits - logits.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    n = len(y)
    loss = -logP[np.arange(n), y].mean()
    d = np.exp(logP)
    d[np.arange(n), y] -= 1
    return float(loss), d / n
