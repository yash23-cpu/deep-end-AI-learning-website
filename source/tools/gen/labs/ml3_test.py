import numpy as np
rng = np.random.default_rng(5)
A = rng.normal(size=(6, 3)); B = rng.normal(size=(4, 3))
ref = np.array([[np.exp(-0.7 * np.sum((a - b) ** 2)) for b in B] for a in A])
assert np.allclose(rbf_kernel(A, B, 0.7), ref), "rbf_kernel"
assert is_psd(rbf_kernel(A, A, 0.7)), "an RBF Gram matrix is positive semidefinite"
P = rng.normal(size=(30, 2))
assert not is_psd(np.tanh(2 * P @ P.T - 1)), "the sigmoid kernel is not PSD for these parameters"
X = rng.normal(size=(40, 3)); y = X @ np.array([1.0, -1.0, 2.0]) + 0.1 * rng.normal(size=40)
alpha = kernel_ridge_fit(X @ X.T, y, 2.0)
assert np.allclose(X.T @ alpha, np.linalg.solve(X.T @ X + 2.0 * np.eye(3), X.T @ y)), "representer theorem: linear-kernel ridge must equal primal ridge"
x = np.sort(rng.uniform(-3, 3, 80))[:, None]; t = np.sin(2 * x[:, 0]) + 0.1 * rng.normal(size=80)
al = kernel_ridge_fit(rbf_kernel(x, x, 2.0), t, 0.1)
xt = np.linspace(-2.8, 2.8, 50)[:, None]
mse = np.mean((rbf_kernel(xt, x, 2.0) @ al - np.sin(2 * xt[:, 0])) ** 2)
assert mse < 0.01, f"RBF kernel ridge should fit sin(2x): mse {mse}"
n = 300
Xs = rng.normal(size=(n, 2)); ys = np.where(Xs @ np.array([1.0, 1.0]) + 0.3 * rng.normal(size=n) > 0, 1.0, -1.0)
Xs = np.hstack([Xs, np.ones((n, 1))])
C = 1.0; lam = 1 / (C * n)
w, a = svm_dual_cd(Xs, ys, C, 200)
assert np.all(a >= -1e-12) and np.all(a <= C + 1e-12), "dual variables must stay in [0, C]"
assert np.allclose(w, (a * ys) @ Xs), "w must equal the sum of alpha_i y_i x_i"
primal = 0.5 * w @ w + C * np.sum(np.maximum(0, 1 - ys * (Xs @ w)))
dual = a.sum() - 0.5 * w @ w
assert primal - dual < 1e-3 * primal, f"duality gap too large: primal {primal}, dual {dual}"
m = ys * (Xs @ w)
assert np.all(m[(a > 1e-6) & (a < C - 1e-6)] - 1 < 1e-3) and np.all(m[(a > 1e-6) & (a < C - 1e-6)] - 1 > -1e-3), "free support vectors lie exactly on the margin"
assert np.all(m[a < 1e-9] >= 1 - 1e-3), "points with alpha = 0 are on or outside the margin"
opt = svm_objective(w, Xs, ys, lam)
wp = pegasos(Xs, ys, lam, 100000, 1)
gap = svm_objective(wp, Xs, ys, lam) - opt
assert gap < 0.02 * opt + 1e-3, f"Pegasos should get close to the optimum: {svm_objective(wp, Xs, ys, lam)} vs {opt}"
print("all good")
