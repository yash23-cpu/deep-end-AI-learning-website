import numpy as np
rng = np.random.default_rng(0)
pi = np.array([0.3, 0.7]); mu = np.array([[-3.0], [2.0]]); sg = 0.8
x = np.array([[-3.0], [2.0], [0.3]])
s = gmm_score(x, pi, mu, sg)
def logp(z): return np.log(pi[0] * np.exp(-(z + 3) ** 2 / (2 * sg ** 2)) + pi[1] * np.exp(-(z - 2) ** 2 / (2 * sg ** 2)))
num = (logp(x[:, 0] + 1e-5) - logp(x[:, 0] - 1e-5)) / 2e-5
assert np.allclose(s[:, 0], num, atol=1e-5), "score matches the numerical gradient of log p"
from math import erf, sqrt
mu2, sg2 = np.array([[-1.5], [1.5]]), 0.9
X = langevin(lambda z: gmm_score(z, pi, mu2, sg2), rng.normal(size=(4000, 1)) * 3, 0.05, 1500, np.random.default_rng(1))
p_pos = pi[0] * (1 - 0.5 * (1 + erf(1.5 / (sg2 * sqrt(2))))) + pi[1] * 0.5 * (1 + erf(1.5 / (sg2 * sqrt(2))))
assert abs((X[:, 0] > 0).mean() - p_pos) < 0.03, "Langevin dynamics with the true score samples the mixture"
true_sd = np.sqrt(sg2 ** 2 + 1.5 ** 2 - (0.4 * 1.5) ** 2)
assert abs(X[:, 0].std() - true_sd) < 0.06
data = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
x0 = data[rng.integers(0, 3, 3000)]
sig = 0.5
true_noisy_score = lambda z: gmm_score(z, np.full(3, 1 / 3), data, sig)
l_true = dsm_loss(true_noisy_score, x0, sig, np.random.default_rng(5))
l_off = dsm_loss(lambda z: 1.1 * true_noisy_score(z), x0, sig, np.random.default_rng(5))
l_zero = dsm_loss(lambda z: 0 * z, x0, sig, np.random.default_rng(5))
assert l_true < l_off < l_zero, "the score of the noised data distribution minimises denoising score matching"
a, b = rng.normal(size=(4, 2)), rng.normal(size=(4, 2))
assert np.allclose(interpolate(a, b, 0.0), a) and np.allclose(interpolate(a, b, 1.0), b) and np.allclose(interpolate(a, b, 0.25), 0.75 * a + 0.25 * b)
t = 0.4; xs = np.array([[0.2, 0.3]])
x1s = data[rng.integers(0, 3, 400000)]; x0s = rng.standard_normal((400000, 2))
xt = interpolate(x0s, x1s, t)
near = np.sqrt(((xt - xs) ** 2).sum(1)) < 0.08
mc = (x1s[near] - x0s[near]).mean(0)
assert np.allclose(optimal_velocity(xs, t, data)[0], mc, atol=0.12), "the optimal velocity is E[x1 - x0 | x_t]"
Y = euler_ode(lambda z, tt: optimal_velocity(z, tt, data), np.random.default_rng(7).standard_normal((1500, 2)), 100)
dY = np.sqrt(((Y[:, None] - data[None]) ** 2).sum(-1))
assert (dY.min(1) < 0.1).mean() > 0.97, "integrating the flow carries noise onto the data"
assert np.all(np.abs(np.bincount(dY.argmin(1), minlength=3) / 1500 - 1 / 3) < 0.06)
eu, ec = np.array([1.0, 0.0]), np.array([0.0, 1.0])
assert np.allclose(cfg(eu, ec, 0.0), eu) and np.allclose(cfg(eu, ec, 1.0), ec) and np.allclose(cfg(eu, ec, 3.0), [-2.0, 3.0])
print("all good")
