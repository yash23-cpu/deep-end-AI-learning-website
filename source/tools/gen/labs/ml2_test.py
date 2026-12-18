import numpy as np
s = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
assert np.all(np.isfinite(s)) and np.allclose(s, [0, 0.5, 1]), "sigmoid must not overflow for large |z|"
rng = np.random.default_rng(3)
n = 400
X = np.hstack([np.ones((n, 1)), rng.normal(size=(n, 2))])
wt = np.array([-0.5, 2.0, -1.0])
y = (rng.random(n) < sigmoid(X @ wt)).astype(float)
w = np.array([0.3, -0.2, 0.1])
L, g = logistic_loss_grad(w, X, y, 0.1)
num = np.array([(logistic_loss_grad(w + e, X, y, 0.1)[0] - logistic_loss_grad(w - e, X, y, 0.1)[0]) / 2e-6 for e in 1e-6 * np.eye(3)])
assert np.allclose(g, num, atol=1e-6), f"logistic gradient fails the finite-difference check: {g} vs {num}"
wn = logistic_newton(X, y, 0.01)
assert np.linalg.norm(logistic_loss_grad(wn, X, y, 0.01)[1]) < 1e-8, "Newton should reach a stationary point"
assert np.allclose(wn, wt, atol=0.5), f"the fitted weights should be near the truth: {wn}"
Xs = np.hstack([np.ones((20, 1)), np.r_[rng.normal(-3, 0.5, (10, 1)), rng.normal(3, 0.5, (10, 1))]])
ys = np.r_[np.zeros(10), np.ones(10)]
assert np.linalg.norm(logistic_newton(Xs, ys, 0.1)) < 20, "with lam > 0 the weights stay finite even on separable data"
K = 3
C = np.array([[0, 3], [3, -2], [-3, -2]])
yk = rng.integers(0, K, 600)
Xk = C[yk] + rng.normal(size=(600, 2))
Xb = np.hstack([np.ones((600, 1)), Xk])
W = rng.normal(size=(3, K))
L, G = softmax_loss_grad(W, Xb, yk, 0.05)
E = np.zeros_like(W); E[1, 2] = 1e-6
num = (softmax_loss_grad(W + E, Xb, yk, 0.05)[0] - softmax_loss_grad(W - E, Xb, yk, 0.05)[0]) / 2e-6
assert abs(G[1, 2] - num) < 1e-6, "softmax gradient fails the finite-difference check"
assert np.isfinite(softmax_loss_grad(1000 * W, Xb, yk, 0.0)[0]), "use the log-sum-exp trick"
Wf = softmax_fit(Xb, yk, K, 1e-3, 0.5, 500)
acc = np.mean(np.argmax(Xb @ Wf, axis=1) == yk)
assert acc > 0.95, f"softmax regression accuracy {acc}"
prior, mu, var = gnb_fit(Xk, yk, K)
assert np.allclose(prior.sum(), 1) and np.allclose(mu, C, atol=0.2) and np.allclose(var, 1, atol=0.25), "naive Bayes parameters"
acc2 = np.mean(gnb_predict((prior, mu, var), Xk) == yk)
assert acc2 > 0.95, f"naive Bayes accuracy {acc2}"
print("all good")
