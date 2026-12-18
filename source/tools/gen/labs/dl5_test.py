import numpy as np
rng = np.random.default_rng(0)
x = np.ones((2000, 50))
out, mask = dropout_forward(x, 0.3, rng)
assert abs(np.mean(out == 0) - 0.3) < 0.01, "drop each unit with probability p"
assert abs(out.mean() - 1) < 0.02, "inverted dropout rescales by 1/(1-p), so the expected activation is unchanged"
assert np.array_equal(dropout_forward(x, 0.3, rng, train=False)[0], x), "no dropout at evaluation time"
G = rng.normal(size=x.shape)
assert np.array_equal(dropout_backward(G, mask), G * mask)
def decay(step, wd):
    w, m, v = np.array([1.0, -2.0]), np.zeros(2), np.zeros(2)
    for t in range(1, 101): w, m, v = step(w, np.zeros(2), m, v, t, 0.001, wd)
    return w
w = decay(adamw_step, 0.01)
assert np.allclose(w, np.array([1.0, -2.0]) * (1 - 0.001 * 0.01) ** 100), "AdamW: with zero loss gradient, weights shrink by exactly (1 - lr*wd) per step"
a, b = decay(adam_l2_step, 0.01), decay(adam_l2_step, 1e-4)
assert np.allclose(a, b, atol=1e-4) and np.allclose(np.abs(np.array([1.0, -2.0]) - a), 0.1, atol=0.002), "Adam + L2: the decay term is normalised away, so every weight moves about lr per step whatever wd is"
logits = rng.normal(size=(5, 4)); y = rng.integers(0, 4, 5)
L, g = label_smoothing_ce(logits, y, 0.1)
num = np.zeros_like(logits)
for i in np.ndindex(logits.shape):
    e = np.zeros_like(logits); e[i] = 1e-6
    num[i] = (label_smoothing_ce(logits + e, y, 0.1)[0] - label_smoothing_ce(logits - e, y, 0.1)[0]) / 2e-6
assert np.allclose(g, num, atol=1e-8), "label smoothing gradient"
q = 1 - 0.1 + 0.1 / 4; r = 0.1 / 4
opt = np.log(np.array([[q, r, r, r]]))
assert np.allclose(label_smoothing_ce(opt, np.array([0]), 0.1)[1], 0, atol=1e-12), "with smoothing, the optimal logits are finite: p = 1 - eps + eps/K on the true class"
assert abs(label_smoothing_ce(logits, y, 0.0)[0] - (-np.mean(np.log(np.exp(logits - logits.max(1, keepdims=True))[np.arange(5), y] / np.exp(logits - logits.max(1, keepdims=True)).sum(1))))) < 1e-12, "eps = 0 is ordinary cross-entropy"
assert early_stopping([5, 4, 3, 3.5, 3.2, 3.1, 3.3, 2.9], 3) == (2, 5), "stop once patience epochs pass without improvement"
assert early_stopping([5, 4, 3], 3) == (2, 2)
X = rng.normal(size=(8, 3)); Y = np.eye(4)[rng.integers(0, 4, 8)]
xm, ym, lam, perm = mixup(X, Y, 0.4, np.random.default_rng(1))
assert 0 <= lam <= 1 and np.allclose(xm, lam * X + (1 - lam) * X[perm]) and np.allclose(ym.sum(axis=1), 1), "mixup mixes inputs and labels with the same lambda"
print("all good")
