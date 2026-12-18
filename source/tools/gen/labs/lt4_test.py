import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(20, 50)); y = rng.normal(size=20)
w = gd_least_squares(X, y, 0.05, 5000)
assert np.allclose(X @ w, y, atol=1e-6), "GD interpolates"
assert np.allclose(w, min_norm_solution(X, y), atol=1e-6), "from zero, GD finds the minimum-norm interpolant"
w0 = rng.normal(size=50)
w1 = gd_least_squares(X, y, 0.05, 5000, w0)
P = np.eye(50) - np.linalg.pinv(X) @ X
assert np.allclose(w1, min_norm_solution(X, y) + P @ w0, atol=1e-6), "GD never touches the null-space component of its start"
X2 = np.array([[2.0, 0.2], [3, 1], [2.5, -0.5], [4, 0], [0.5, 1.5], [-2, -0.2], [-3, -1], [-2.5, 0.5], [-4, 0], [-0.5, -1.5]])
y2 = np.array([1.0] * 5 + [-1.0] * 5)
u = max_margin_2d(X2, y2)
assert np.allclose(u, [np.sqrt(0.5), np.sqrt(0.5)], atol=1e-4) and np.isclose(margin(u, X2, y2), np.sqrt(2), atol=1e-4)
cos = [logistic_gd(X2, y2, 5.0, t) for t in [100, 1000, 10000, 40000]]
cos = [v @ u / np.linalg.norm(v) for v in cos]
assert all(a < b for a, b in zip(cos, cos[1:])) and cos[0] < 0.9 and cos[-1] > 0.98, f"logistic GD drifts, slowly, to the max-margin direction {cos}"
assert np.isclose(ridgeless_risk(0.5, 1.0, 0.25), 0.25) and np.isclose(ridgeless_risk(2.0, 1.0, 0.25), 0.75)
for g in [0.5, 2.0, 4.0]:
    sim = simulate_ridgeless(150, int(150 * g), 1.0, 0.25, 15, rng)
    assert np.isclose(sim, ridgeless_risk(g, 1.0, 0.25), rtol=0.15), f"simulation agrees with the asymptotic formula at gamma={g}: {sim}"
gs = [0.5, 0.8, 0.95, 1.05, 1.5, 3.0, 10.0]
r = [ridgeless_risk(g, 1.0, 0.25) for g in gs]
assert r[2] > 3 * r[1] and r[3] > 3 * r[4] and max(r[4:]) < 1.0, "the double-descent peak sits at gamma = 1, and past it the risk stays below the null risk r^2"
print("all good")
