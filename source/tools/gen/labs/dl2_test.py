import math, random
import numpy as np
a, b = Value(2.0), Value(-3.0)
c = a * b + a ** 2 - b / a
c.backward()
assert abs(c.data - (-6 + 4 + 1.5)) < 1e-12
assert abs(a.grad - (b.data + 2 * a.data + b.data / a.data ** 2)) < 1e-12 and abs(b.grad - (a.data - 1 / a.data)) < 1e-12, "gradients of a*b + a^2 - b/a"
x = Value(0.7)
y = (x * x).tanh() + x.exp() * x.log() + (x - 1).relu() + (2 - x).relu()
y.backward()
t = math.tanh(0.49)
assert abs(x.grad - ((1 - t * t) * 1.4 + math.exp(0.7) * (math.log(0.7) + 1 / 0.7) - 1)) < 1e-10, "tanh, exp, log, relu and constants on either side"
s = Value(1.0); z = s
for _ in range(5000): z = z * 1.0001 + 0.0
z.backward()
assert abs(s.grad - 1.0001 ** 5000) < 1e-6, "backward must handle a 5,000-node chain (no recursion)"
u = Value(3.0); w = u * u + u * u
w.backward()
assert abs(u.grad - 12) < 1e-12, "gradients must accumulate when a node is used more than once"
f = lambda v: np.sin(v[0]) * v[1] ** 2
assert np.allclose(numerical_grad(f, [0.3, 2.0]), [np.cos(0.3) * 4, 2 * np.sin(0.3) * 2], atol=1e-8)
rng = np.random.default_rng(1)
X = rng.normal(size=(5, 4)); W = rng.normal(size=(4, 3)); bb = rng.normal(size=3); G = rng.normal(size=(5, 3))
dX, dW, db = linear_backward(X, W, G)
L = lambda X_, W_, b_: np.sum((X_ @ W_ + b_) * G)
assert np.allclose(dX, numerical_grad(lambda v: L(v, W, bb), X), atol=1e-6), "dX"
assert np.allclose(dW, numerical_grad(lambda v: L(X, v, bb), W), atol=1e-6), "dW"
assert np.allclose(db, numerical_grad(lambda v: L(X, W, v), bb), atol=1e-6), "db"
logits = rng.normal(size=(6, 4)); yy = rng.integers(0, 4, 6)
loss, dl = softmax_ce(logits, yy)
assert np.allclose(dl, numerical_grad(lambda v: softmax_ce(v, yy)[0], logits), atol=1e-7), "softmax cross-entropy gradient"
assert np.isfinite(softmax_ce(1e4 * logits, yy)[0]), "use the log-sum-exp trick"
random.seed(0)
data = [((0, 0), -1), ((0, 1), 1), ((1, 0), 1), ((1, 1), -1)]
w1 = [[Value(random.uniform(-1, 1)) for _ in range(2)] for _ in range(4)]
b1 = [Value(0.0) for _ in range(4)]
w2 = [Value(random.uniform(-1, 1)) for _ in range(4)]
ps = [p for row in w1 for p in row] + b1 + w2
for step in range(300):
    loss = Value(0.0)
    for (x1, x2), t in data:
        h = [(w1[j][0] * x1 + w1[j][1] * x2 + b1[j]).tanh() for j in range(4)]
        out = sum((w2[j] * h[j] for j in range(4)), Value(0.0)).tanh()
        loss = loss + (out - t) ** 2
    for p in ps: p.grad = 0.0
    loss.backward()
    for p in ps: p.data -= 0.1 * p.grad
assert loss.data < 0.05, f"a 2-4-1 network trained with your Value class should learn XOR: loss {loss.data}"
print("all good")
