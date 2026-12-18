import math
import numpy as np
rng = np.random.default_rng(0)
d, n = 20, 4000
wt = rng.normal(size=d)
X = rng.normal(size=(n, d)); y = ((X @ wt) > 0).astype(float)
w, b = wt / np.linalg.norm(wt) * 3, 0.0
g = logit_grad_x(w, b, X[:3], y[:3])
e = 1e-6
def nll(x, yy):
    z = x @ w + b
    return -(yy * z - np.log1p(np.exp(z)))
x2 = X[1].copy(); x2[4] += e
assert abs((nll(x2, y[1]) - nll(X[1], y[1])) / e - g[1, 4]) < 1e-4, "gradient of the loss with respect to the input"
xa = fgsm(X[:5], logit_grad_x(w, b, X[:5], y[:5]), 0.1)
assert np.allclose(np.abs(xa - X[:5]), 0.1)
eps = 0.15
adv = pgd_linf(w, b, X, y, eps, 0.05, 10)
assert np.max(np.abs(adv - X)) <= eps + 1e-12, "stay inside the box"
clean = np.mean(((X @ w + b) > 0) == y)
attacked = np.mean(((adv @ w + b) > 0) == y)
assert np.isclose(attacked, robust_accuracy_linear(w, b, X, y, eps)), "for a linear model PGD finds the exact worst case: shift every coordinate by eps against the margin"
assert clean > 0.99 and attacked < 0.75, "small perturbations, large damage: eps times the L1 norm of w adds up across dimensions"
wr, br = adv_train_linear(X[:3000], y[:3000], eps)
ws, bs = adv_train_linear(X[:3000], y[:3000], 0.0)
ra = robust_accuracy_linear(wr, br, X[3000:], y[3000:], eps)
rs = robust_accuracy_linear(ws, bs, X[3000:], y[3000:], eps)
assert ra > rs + 0.05, "adversarial training buys robustness"
assert np.mean(((X[3000:] @ wr + br) > 0) == y[3000:]) <= np.mean(((X[3000:] @ ws + bs) > 0) == y[3000:]) + 0.01, "usually at some cost in clean accuracy"
assert abs(norm_ppf(0.975) - 1.959964) < 1e-5 and abs(norm_ppf(0.5)) < 1e-9
assert np.isclose(smoothing_radius(0.975, 0.5), 0.5 * 1.959964, atol=1e-5) and smoothing_radius(0.4, 1.0) == 0.0
f = lambda x: int(x[0] > 0)
c, pa = smoothed_predict(f, np.array([0.5, 0.0]), 1.0, 4000, np.random.default_rng(1))
assert c == 1 and abs(pa - 0.5 * math.erfc(-0.5 / math.sqrt(2))) < 0.02, "the smoothed classifier votes over Gaussian noise"
target = [3, 1, 4, 1, 5]
score = lambda t: -sum(abs(a - b) for a, b in zip(t, target))
toks, s = greedy_coordinate_attack(score, [0, 0, 0, 0, 0], range(8), 10)
assert toks == target and s == 0, "coordinate-wise search over a discrete vocabulary"
print("all good")
