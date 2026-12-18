import numpy as np
rng = np.random.default_rng(0)
d, n = 32, 4000
c = rng.normal(size=d); c[1] = 0; c /= np.linalg.norm(c)
y = (rng.random(n) < 0.5).astype(float)
X = rng.normal(size=(n, d)) + np.outer(2 * y - 1, c)
X[:, 1] *= 1 + 2 * y
tr, te = slice(0, 3000), slice(3000, None)
w, b = train_logreg(X[tr], y[tr])
p = 1 / (1 + np.exp(-(X[tr] @ w + b)))
assert np.linalg.norm(X[tr].T @ (p - y[tr]) / 3000 + 1e-3 * w) < 1e-3, "gradient descent should reach the regularised optimum"
acc = probe_accuracy(w, b, X[te], y[te])
assert 0.8 < acc < 0.95, acc
u = mean_diff_direction(X[tr], y[tr])
assert np.isclose(np.linalg.norm(u), 1) and u @ c > 0.95, "the difference of class means recovers the concept direction"
E = erase(X, u)
assert np.allclose(E @ u, 0), "nothing remains along u"
assert np.allclose(E[tr][y[tr] == 1].mean(0), E[tr][y[tr] == 0].mean(0), atol=1e-9), "class means coincide after erasure"
assert fit_and_score(E[tr], y[tr], E[te], y[te]) < 0.56, "no linear probe can recover the concept"
Q = np.hstack([E, E ** 2]); Q = (Q - Q[tr].mean(0)) / Q[tr].std(0)
assert fit_and_score(Q[tr], y[tr], Q[te], y[te]) > 0.65, "but a nonlinear probe still can: the concept also lives in a variance"
assert np.allclose(steer(np.zeros((2, d)), 3 * c, 2.0), 2.0 * c)
def control_setup(d, T=200):
    emb = rng.normal(size=(T, d)); types = rng.integers(0, T, n)
    Xw = emb[types] + 0.3 * rng.normal(size=(n, d))
    true = (emb[:, 0] > 0).astype(float)[types]
    ctrl = (rng.random(T) < 0.5).astype(float)[types]
    return Xw, true, ctrl
Xs, ts, cs = control_setup(16)
s_small = selectivity(Xs[tr], ts[tr], cs[tr], Xs[te], ts[te], cs[te])
Xb, tb, cb = control_setup(256)
s_big = selectivity(Xb[tr], tb[tr], cb[tr], Xb[te], tb[te], cb[te])
assert s_small > 0.2 and s_big < 0.1, "in a large space a linear probe memorises arbitrary word-type labels: high accuracy, low selectivity"
print("all good")
