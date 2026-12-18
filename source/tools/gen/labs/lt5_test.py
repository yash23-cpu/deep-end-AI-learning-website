import numpy as np
rng = np.random.default_rng(0)
A = np.diag([1.0, 10.0, 100.0]); x0 = np.ones(3)
assert np.isclose(critical_lr(A), 0.02)
assert np.linalg.norm(gd_quadratic(A, x0, 0.0199, 3000)) < 1e-3, "just under 2/L converges"
assert np.linalg.norm(gd_quadratic(A, x0, 0.0201, 3000)) > 1e3, "just over 2/L diverges, along the sharpest direction"
for t in [10, 100, 300]:
    assert np.linalg.norm(gd_quadratic(A, x0, 0.01, t)) <= (1 - 1 / 100) ** t * np.linalg.norm(x0) + 1e-12, "lr = 1/L contracts at rate 1 - mu/L"
lr, beta = heavy_ball_params(100.0, 1.0)
assert np.isclose(beta, (9 / 11) ** 2)
hb = np.linalg.norm(heavy_ball(A, x0, lr, beta, 200)); gd = np.linalg.norm(gd_quadratic(A, x0, 0.01, 200))
assert hb < 1e-8 and gd > 1e-2, f"momentum turns kappa into sqrt(kappa) ({hb:.1e} vs {gd:.1e})"
xs = np.linspace(-20, 20, 40001)
mu = pl_constant(f_pl, g_pl, xs)
assert mu >= 1 / 32 and mu < 1, f"x^2 + 3 sin^2 x satisfies PL ({mu:.3f})"
assert np.min(2 + 6 * np.cos(2 * xs)) < 0, "while being non-convex"
x = 3.0
for t in [5, 20, 60]:
    assert f_pl(gd_1d(g_pl, x, 1 / 8, t)) <= (1 - mu / 8) ** t * f_pl(x) + 1e-12, "PL alone gives a linear rate"
grad_q = lambda w: A @ w
v = rng.normal(size=3)
assert np.allclose(hvp(grad_q, x0, v), A @ v, atol=1e-6)
assert np.isclose(top_eigenvalue(grad_q, x0, 50, rng), 100, rtol=1e-4)
X = rng.normal(size=(200, 5)); y = (X[:, 0] > 0).astype(float)
def grad_l(w):
    p = 1 / (1 + np.exp(-X @ w)); return X.T @ (p - y) / len(X)
w = rng.normal(size=5)
p = 1 / (1 + np.exp(-X @ w)); H = (X * (p * (1 - p))[:, None]).T @ X / len(X)
assert np.allclose(hvp(grad_l, w, v[:2].sum() * np.ones(5)), H @ (v[:2].sum() * np.ones(5)), atol=1e-6), "finite-difference HVP equals the exact Hessian product"
assert np.isclose(top_eigenvalue(grad_l, w, 100, rng), np.linalg.eigvalsh(H).max(), rtol=1e-3), "power iteration finds the sharpness without forming H"
print("all good")
