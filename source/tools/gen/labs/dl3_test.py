import numpy as np
A = np.array([1.0, 100.0])
f = lambda x: 0.5 * np.sum(A * x * x)
def run(beta, steps=200):
    x, v = np.array([1.0, 1.0]), np.zeros(2)
    for _ in range(steps): x, v = momentum_step(x, A * x, v, 0.009, beta)
    return f(x)
assert run(0.9) < 1e-3 * run(0.0), f"momentum should beat plain gradient descent on an ill-conditioned quadratic: {run(0.9)} vs {run(0.0)}"
x, m, v = adam_step(np.zeros(3), np.array([1e-4, -5.0, 300.0]), np.zeros(3), np.zeros(3), 1, 0.01)
assert np.allclose(x, [-0.01, 0.01, -0.01], rtol=1e-3), "with bias correction, Adam's first step has size lr in every coordinate, whatever the gradient's scale"
assert np.allclose(m, [1e-5, -0.5, 30.0]) and np.allclose(v, 0.001 * np.array([1e-8, 25.0, 9e4])), "raw (uncorrected) moments are what you carry forward"
lrs = [lr_schedule(s, 1000, 0.1, 100) for s in range(1000)]
assert abs(lrs[0] - 0.001) < 1e-12 and abs(lrs[99] - 0.1) < 1e-12, "linear warmup reaching the peak at the end of warmup"
assert all(a >= b for a, b in zip(lrs[99:], lrs[100:])) and lrs[-1] < 1e-5, "cosine decay to zero after warmup"
p = init_mlp([1000, 500, 10], 0)
assert abs(p[0][0].std() - np.sqrt(2 / 1000)) < 0.002 and np.all(p[0][1] == 0), "He initialisation: std sqrt(2 / fan_in), zero biases"
rng = np.random.default_rng(1)
Xs = rng.normal(size=(7, 3)); ys = rng.integers(0, 4, 7)
ps = init_mlp([3, 5, 6, 4], 2)
L, G = mlp_loss_grad(ps, Xs, ys)
for i in range(3):
    W, b = ps[i]
    for (r, c) in [(0, 0), (1, 2)]:
        E = np.zeros_like(W); E[r, c] = 1e-6
        q1 = [(W + E, b) if j == i else pp for j, pp in enumerate(ps)]
        q2 = [(W - E, b) if j == i else pp for j, pp in enumerate(ps)]
        num = (mlp_loss_grad(q1, Xs, ys)[0] - mlp_loss_grad(q2, Xs, ys)[0]) / 2e-6
        assert abs(num - G[i][0][r, c]) < 1e-6, f"layer {i} weight gradient fails the finite-difference check"
    e = np.zeros_like(b); e[0] = 1e-6
    num = (mlp_loss_grad([(W, b + e) if j == i else pp for j, pp in enumerate(ps)], Xs, ys)[0] - mlp_loss_grad([(W, b - e) if j == i else pp for j, pp in enumerate(ps)], Xs, ys)[0]) / 2e-6
    assert abs(num - G[i][1][0]) < 1e-6, f"layer {i} bias gradient fails the finite-difference check"
n = 100
t = np.linspace(0, 1, n)
X = np.vstack([np.c_[t * np.sin(4 * t * np.pi + 2 * np.pi * k / 3), t * np.cos(4 * t * np.pi + 2 * np.pi * k / 3)] for k in range(3)])
X += 0.02 * rng.normal(size=X.shape)
y = np.repeat(np.arange(3), n)
params, losses = train(X, y, [2, 64, 64, 3], 1500, 0.01, 100, 0)
h = X
for i, (W, b) in enumerate(params):
    h = h @ W + b
    if i < 2: h = np.maximum(h, 0)
acc = np.mean(h.argmax(axis=1) == y)
assert acc > 0.97, f"the network should fit three interleaved spirals: accuracy {acc}"
assert losses[-1] < 0.1 * losses[0]
print("all good")
