import numpy as np
rng = np.random.default_rng(6)
assert np.allclose(dirichlet_posterior_mean([0, 0, 3], 1.0), [1/6, 1/6, 4/6]), "add-one (Laplace) smoothing is the posterior mean under a uniform Dirichlet prior"
assert np.allclose(dirichlet_posterior_mean([2, 8], 0.0), [0.2, 0.8]), "alpha = 0 recovers the maximum-likelihood estimate"
x = np.concatenate([rng.normal(-2, 0.5, 600), rng.normal(3, 1.0, 400)])
rng.shuffle(x)
w, mu, var, hist = em_gmm(x, 2, 200, seed=1)
assert all(b >= a - 1e-8 for a, b in zip(hist, hist[1:])), "EM must never decrease the log-likelihood"
o = np.argsort(mu); w, mu, var = w[o], mu[o], var[o]
assert np.allclose(w, [0.6, 0.4], atol=0.04) and np.allclose(mu, [-2, 3], atol=0.15) and np.allclose(var, [0.25, 1.0], atol=0.15), f"EM should recover the mixture: {w}, {mu}, {var}"
assert abs(hist[-1] - gmm_loglik(x, w, mu, var)) < 1e-6
scores = []
for k in range(1, 5):
    best = max((em_gmm(x, k, 150, seed=s)[3][-1] for s in range(3)))
    scores.append(bic(best, 3 * k - 1, len(x)))
assert int(np.argmin(scores)) == 1, f"BIC should choose 2 components, got scores {scores}"
print("all good")
