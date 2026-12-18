import numpy as np
A = np.diag([1.0, 100.0])
grad = lambda x: A @ x
f = lambda x: 0.5 * x @ A @ x
x0 = np.array([1.0, 1.0])
xs = gd(grad, x0, 0.01, 300)
assert xs.shape == (301, 2), "return all iterates, including x0"
fs = [f(x) for x in xs]
assert all(b <= a + 1e-15 for a, b in zip(fs, fs[1:])), "with step 1/L the objective never increases"
assert abs(xs[-1][0] - 0.99 ** 300) < 1e-12, "the slow coordinate contracts by (1 - mu/L) per step"
blow = gd(grad, x0, 2.2 / 100, 100)
assert np.linalg.norm(blow[-1]) > 1e3, "a step above 2/L must diverge"
xn = nesterov(grad, x0, 100.0, 1.0, 300)
assert np.linalg.norm(xn[-1]) < 1e-9, f"Nesterov should be far ahead: {np.linalg.norm(xn[-1]):.2e}"
k = 100.0
lr_hb = 4 / (np.sqrt(100) + 1) ** 2
beta_hb = ((np.sqrt(k) - 1) / (np.sqrt(k) + 1)) ** 2
xh = heavy_ball(grad, x0, lr_hb, beta_hb, 300)
assert np.linalg.norm(xh[-1]) < 1e-9, "tuned heavy ball converges at the accelerated rate on a quadratic"
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5)); w_true = rng.normal(size=5)
y = (rng.random(200) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
w = rng.normal(size=5)
l, g = logistic(w, X, y)
h = 1e-6
num = np.array([(logistic(w + h * e, X, y)[0] - logistic(w - h * e, X, y)[0]) / (2 * h) for e in np.eye(5)])
assert np.allclose(g, num, atol=1e-7), "logistic gradient fails the gradient check"
L = np.linalg.norm(X, 2) ** 2 / (4 * len(y))
ws = gd(lambda w: logistic(w, X, y)[1], np.zeros(5), 1 / L, 300)
ls = [logistic(w, X, y)[0] for w in ws]
assert all(b <= a + 1e-12 for a, b in zip(ls, ls[1:])), "logistic loss should decrease monotonically with step 1/L"
print(f"after 300 steps: GD {np.linalg.norm(xs[-1]):.2e}, Nesterov {np.linalg.norm(xn[-1]):.2e}, heavy ball {np.linalg.norm(xh[-1]):.2e}")
print("all good")
