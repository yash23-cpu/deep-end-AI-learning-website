import numpy as np
rng = np.random.default_rng(0)
assert np.isclose(logsumexp(np.array([1000.0, 1000.0])), 1000 + np.log(2))
X = rng.normal(size=(5, 2)); mu = np.array([0.3, -0.2]); S = np.array([[2.0, 0.5], [0.5, 1.0]])
Si = np.linalg.inv(S); D = X - mu
ref = -0.5 * np.einsum('ij,jk,ik->i', D, Si, D) - 0.5 * np.log(np.linalg.det(S)) - np.log(2 * np.pi)
assert np.allclose(log_gaussian(X, mu, S), ref)
true_mu = np.array([[-4.0, 0.0], [4.0, 1.0], [0.0, 6.0]])
lab = rng.choice(3, 600, p=[0.5, 0.3, 0.2])
Xd = true_mu[lab] + rng.normal(size=(600, 2)) * 0.7
pi, mu, S, hist = gmm_em(Xd, 3, 60, seed=1)
assert np.all(np.diff(hist) > -1e-6), "EM never decreases the log-likelihood"
order = np.argsort(mu[:, 0] * 10 + mu[:, 1])
assert np.allclose(mu[order], true_mu[np.argsort(true_mu[:, 0] * 10 + true_mu[:, 1])], atol=0.25)
assert np.allclose(np.sort(pi), [0.2, 0.3, 0.5], atol=0.06)
assert np.isclose(gmm_logpdf(Xd, pi, mu, S).sum(), hist[-1], rtol=1e-3)
assert np.isclose(bits_per_dim(3072 * np.log(2) * 3.0, 3072), 3.0)
assert np.isclose(dequantized_bpd(0.0, 1), 8.0), "a uniform density on the unit cube costs 8 bits per 8-bit dimension"
xs = np.linspace(-10, 10, 2001)
p = 0.5 * np.exp(-0.5 * (xs + 3) ** 2) / np.sqrt(2 * np.pi) + 0.5 * np.exp(-0.5 * (xs - 3) ** 2) / np.sqrt(2 * np.pi)
m, s = fit_forward_kl(xs, p)
assert abs(m) < 1e-6 and abs(s - np.sqrt(10)) < 1e-3, "forward KL matches moments: it covers both modes"
mr, sr = fit_reverse_kl(xs, p, np.linspace(-5, 5, 41), np.linspace(0.5, 4, 36))
assert abs(abs(mr) - 3) < 0.3 and abs(sr - 1) < 0.2, "reverse KL seeks one mode"
assert reverse_kl(xs, p, mr, sr) < reverse_kl(xs, p, m, s)
print("all good")
