import numpy as np
assert np.allclose(soft_threshold(np.array([2.5, -0.4, -3.0, 1.0]), 1.0), [1.5, 0.0, -2.0, 0.0])
rng = np.random.default_rng(0)
n, d = 60, 100
X = rng.normal(size=(n, d))
X[:, 1] = X[:, 0] + 0.05 * rng.normal(size=n)       # a nearly duplicated column makes it ill-conditioned
w_true = np.zeros(d); w_true[[3, 17, 42, 71, 90]] = [3, -2, 2.5, -3, 1.5]
y = X @ w_true + 0.1 * rng.normal(size=n)
lam = 2.0
wi, hi = ista(X, y, lam, 3000)
assert len(hi) == 3001, "history should include the starting objective"
assert all(b <= a + 1e-9 for a, b in zip(hi, hi[1:])), "ISTA's objective must never increase"
wf, hf = fista(X, y, lam, 3000)
assert abs(hf[-1] - hi[-1]) < 1e-6 * hi[-1], "ISTA and FISTA should reach the same optimum"
r = X.T @ (y - X @ wf)
nz = np.abs(wf) > 1e-6
assert np.allclose(r[nz], lam * np.sign(wf[nz]), atol=1e-3), "KKT: on the support, X_j^T r = lam * sign(w_j)"
assert np.all(np.abs(r[~nz]) <= lam + 1e-3), "KKT: off the support, |X_j^T r| <= lam"
assert set(np.flatnonzero(nz)) >= {3, 17, 42, 71, 90}, "the true support should be recovered"
assert nz.sum() <= 15, f"lasso should be sparse, got {nz.sum()} nonzeros"
f_star = hf[-1]
assert hf[100] - f_star < 0.2 * (hi[100] - f_star), "after 100 iterations FISTA should be much closer to optimal than ISTA"
print(f"nonzeros: {nz.sum()}; gap after 100 its: ISTA {hi[100] - f_star:.3e}, FISTA {hf[100] - f_star:.3e}")
print("all good")
