import numpy as np
rng = np.random.default_rng(0)
n, d = 20, 4
X = rng.normal(size=(n, d)); wstar = rng.normal(size=d); y = X @ wstar; xq = rng.normal(size=d)
g = gd_predictions(X, y, xq, 0.3, 3)
assert np.isclose(g[0], 0.3 * (y @ X) @ xq / n), "one step from zero gives w = (eta/n) X^T y"
assert abs(gd_predictions(X, y, xq, 0.3, 300)[-1] - wstar @ xq) < 1e-6, "many steps converge to the least-squares answer"
E = build_tokens(X, y, xq)
assert E.shape == (d + 1, n + 1) and np.allclose(E[:d, 0], X[0]) and E[d, 0] == y[0] and np.allclose(E[:d, -1], xq) and E[d, -1] == 0
P0 = np.zeros((d + 1, d + 1)); assert np.allclose(lsa_layer(E, P0, np.eye(d + 1)), E), "residual connection"
Pt, Qt = rng.normal(size=(d + 1, d + 1)), rng.normal(size=(d + 1, d + 1))
out = lsa_layer(E, Pt, Qt)
ref = E.copy()
for j in range(n + 1):
    upd = sum(Pt @ E[:, i] * (E[:, i] @ Qt @ E[:, j]) for i in range(n)) / n
    ref[:, j] += upd
assert np.allclose(out, ref), "keys and values come from the n context tokens only; every column is updated"
P, Q = gd_weights(d, 0.3)
assert P.shape == Q.shape == (d + 1, d + 1)
lp = lsa_predictions(X, y, xq, 0.3, 5)
assert np.allclose(lp, gd_predictions(X, y, xq, 0.3, 5)), "L linear-attention layers implement L steps of gradient descent"
E1 = lsa_layer(E, P, Q)
w1 = 0.3 * X.T @ y / n
assert np.allclose(E1[d, :n], y - X @ w1), "training tokens now hold residuals"
V = 30; blk = rng.permutation(V)[:25]
seq = np.concatenate([blk, blk])
Pr = induction_head(seq, V)
assert Pr.shape == (50, V) and np.allclose(Pr.sum(1), 1)
acc = np.mean([Pr[t].argmax() == seq[t + 1] for t in range(25, 49)])
assert acc == 1.0, "on the repeat, the head predicts the token that followed the last occurrence"
assert np.mean([Pr[t].max() for t in range(25, 49)]) > 0.9
first = np.mean([Pr[t].argmax() == seq[t + 1] for t in range(0, 24)])
assert first < 0.3, "and on the first pass it has nothing to copy"
print("all good")
