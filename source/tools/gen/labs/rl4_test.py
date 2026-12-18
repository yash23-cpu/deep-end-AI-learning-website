import numpy as np
runs, E = 200, 100
q = np.mean([maximization_bias_run(E, np.random.default_rng(i), False) for i in range(runs)], axis=0)
d = np.mean([maximization_bias_run(E, np.random.default_rng(1000 + i), True) for i in range(runs)], axis=0)
assert q[30:100].mean() > 0.5, "Q-learning is lured left by the max over noisy estimates"
assert d[30:100].mean() < 0.2, "double Q-learning much less so"
assert q[30:100].mean() > 3 * d[30:100].mean()
X = baird_features()
assert X.shape == (7, 8) and np.linalg.matrix_rank(X) == 7, "the features can represent the true value (zero) exactly"
w = np.array([1, 1, 1, 1, 1, 1, 10, 1.0]); norms = []
for _ in range(1000):
    w = baird_expected_td(w, 0.01, 0.99); norms.append(np.linalg.norm(w))
assert norms[-1] > 10 * norms[0], "expected off-policy semi-gradient TD diverges on Baird's counterexample: the deadly triad"
assert np.allclose(baird_expected_td(np.zeros(8), 0.01, 0.99), 0)
n = 19; P = np.zeros((n + 2, n + 2))
for s in range(1, n + 1): P[s, s - 1] = P[s, s + 1] = 0.5
r = np.zeros(n + 2); r[n] = 0.5; r[1] = -0.5
Pn, rn = P[1:n + 1, 1:n + 1], r[1:n + 1]
dist = np.linalg.solve(np.eye(n) - Pn.T, np.eye(n)[9]); dist /= dist.sum()
Phi = np.zeros((n, 5))
for s in range(n): Phi[s, min(s * 5 // n, 4)] = 1
wf = td_fixed_point(Phi, Pn, rn, dist, 1.0)
wl = expected_linear_td(Phi, Pn, rn, dist, 1.0, 2.0, 4000)
assert np.allclose(wl, wf, atol=1e-4), "on-policy linear TD converges to the TD fixed point"
v_true = np.linalg.solve(np.eye(n) - Pn, rn)
assert np.allclose(v_true, np.linspace(-0.9, 0.9, 19))
w_ls = np.linalg.solve(Phi.T @ np.diag(dist) @ Phi, Phi.T @ np.diag(dist) @ v_true)
err = lambda w: np.sum(dist * (Phi @ w - v_true) ** 2)
assert err(wf) > err(w_ls) + 1e-6, "the TD fixed point is not the best approximation: bootstrapping costs accuracy"
print("all good")
