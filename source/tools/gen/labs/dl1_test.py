import numpy as np
rng = np.random.default_rng(0)
P = [(rng.normal(size=(3, 5)), rng.normal(size=5)), (rng.normal(size=(5, 2)), rng.normal(size=2))]
X = rng.normal(size=(4, 3))
assert np.allclose(mlp_forward(P, X), np.maximum(X @ P[0][0] + P[0][1], 0) @ P[1][0] + P[1][1]), "ReLU between layers, none after the last"
net = lambda p: (lambda x: mlp_forward(p, np.asarray(x, float).reshape(-1, 1))[:, 0])
tent = net(tent_params())
assert np.allclose(tent([0, 0.25, 0.5, 0.75, 1]), [0, 0.5, 1, 0.5, 0]), "the tent map on [0, 1]"
x = np.linspace(0, 1, 1001)
y = x.copy()
for _ in range(3): y = tent(y)
assert np.allclose(net(sawtooth_params(3))(x), y), "sawtooth_params(3) must equal three tents composed"
for k in range(1, 9):
    p = sawtooth_params(k)
    assert len(p) == k + 1 and all(W.shape[1] <= 2 for W, _ in p[:-1]), "k hidden layers of width 2"
    assert count_pieces(net(p), 0, 1) == 2 ** k, f"depth {k} should give {2 ** k} linear pieces"
for s in range(5):
    r = np.random.default_rng(s)
    q = [(r.normal(size=(1, 8)), r.normal(size=8)), (r.normal(size=(8, 1)), r.normal(size=1))]
    assert count_pieces(net(q), -3, 3) <= 9, "a width-8 shallow ReLU network has at most 9 pieces on the line"
assert count_pieces(lambda x: np.abs(x - 0.3) + np.abs(x - 0.7), 0, 1) == 3
f = lambda x: np.sin(2 * np.pi * x)
e = {}
for n in (25, 50, 100):
    p = interp_params(f, n)
    assert p[0][0].shape == (1, n), "one hidden layer with n units"
    xs = np.linspace(0, 1, 4001)
    e[n] = np.max(np.abs(net(p)(xs) - f(xs)))
assert e[50] < 0.003, f"interpolation error with 50 knots: {e[50]}"
assert 3 < e[50] / e[100] < 5, f"the error of piecewise-linear interpolation should fall like 1/n^2: {e}"
print("all good")
