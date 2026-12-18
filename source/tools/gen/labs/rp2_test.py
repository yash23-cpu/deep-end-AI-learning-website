import numpy as np
rng = np.random.default_rng(0)
true = rng.uniform(0, 1, 81)
calls = []
def loss_fn(c, b):
    calls.append(b); return true[c] + rng.normal(0, 0.3 / np.sqrt(b))
best, spent = successive_halving(list(range(81)), loss_fn, 1, 3)
assert calls[:81] == [1] * 81 and calls[81:108] == [3] * 27 and len(calls) == 81 + 27 + 9 + 3 + 1, "81, 27, 9, 3, 1 configurations at budgets 1, 3, 9, 27, 81"
assert spent == 405 and spent < 81 * 81 / 10, "five rounds of equal cost, a sixteenth of evaluating everything fully"
assert true[best] < np.sort(true)[5], "and it still finds one of the best configurations"
X = np.linspace(0, 1, 6)[:, None]; y = np.sin(6 * X[:, 0])
mu, var = gp_posterior(X, y, X, 0.2, 1.0, 1e-8)
assert np.allclose(mu, y, atol=1e-4) and np.all(var < 1e-4), "a noiseless GP interpolates and is certain at the data"
mu2, var2 = gp_posterior(X, y, np.array([[3.0]]), 0.2, 1.0, 1e-8)
assert abs(mu2[0]) < 1e-6 and np.isclose(var2[0], 1.0), "far from data it reverts to the prior"
mc = np.mean(np.maximum(0.3 - rng.normal(0.5, 0.4, 400000), 0))
assert np.isclose(float(np.asarray(expected_improvement(0.5, 0.4, 0.3))), mc, atol=2e-3), "EI equals E[max(best - f, 0)] under the posterior"
assert expected_improvement(np.array([0.0, 0.0]), np.array([0.1, 1.0]), 0.0)[1] > expected_improvement(np.array([0.0, 0.0]), np.array([0.1, 1.0]), 0.0)[0], "more uncertainty, more expected improvement"
f = lambda x: np.sin(3 * x) + 0.3 * (x - 2) ** 2 + 0.1 * np.cos(17 * x)
grid = np.linspace(0, 4, 401); fmin = f(grid).min()
bo, rs = [], []
for s in range(6):
    r = np.random.default_rng(s)
    xs, ys = bayes_opt(f, grid, 3, 9, r, 0.4, 1.0, 1e-6)
    assert len(xs) == 12 and len(set(np.round(xs, 6))) == 12
    bo.append(ys.min() - fmin); rs.append(f(r.choice(grid, 12, replace=False)).min() - fmin)
assert np.mean(bo) < np.mean(rs) / 3 and np.median(bo) < 0.02, f"BO beats random search at equal budget ({np.mean(bo):.4f} vs {np.mean(rs):.4f})"
print("all good")
