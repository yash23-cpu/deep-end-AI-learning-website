import numpy as np
rng = np.random.default_rng(0)
assert np.isclose(gaussian_kl(np.zeros(3), np.zeros(3)), 0)
assert np.isclose(gaussian_kl(np.array([1.0]), np.array([0.0])), 0.5)
assert np.isclose(gaussian_kl(np.array([0.0]), np.array([np.log(4.0)])), 0.5 * (4 - 1 - np.log(4)))
D = 5
W1 = rng.normal(size=(D, 1)); b = rng.normal(size=D); s2 = 0.3
z = rng.normal(size=1); x = W1 @ z + b + np.sqrt(s2) * rng.normal(size=D)
lp = log_marginal(x, W1, b, s2)
mpost, cpost = exact_posterior(x, W1, b, s2)
lv = np.log(np.diag(cpost))
assert np.isclose(elbo_analytic(x, W1, b, s2, mpost, lv), lp), "the ELBO is tight when q is the exact posterior"
w = log_weights(x, W1, b, s2, mpost, lv, 7, rng)
assert np.allclose(w, lp), "with the exact posterior every importance weight equals p(x)"
assert elbo_analytic(x, W1, b, s2, mpost + 0.5, lv) < lp
W2 = rng.normal(size=(D, 2)); x2 = W2 @ rng.normal(size=2) + b + np.sqrt(s2) * rng.normal(size=D)
lp2 = log_marginal(x2, W2, b, s2)
m2, c2 = exact_posterior(x2, W2, b, s2)
assert abs(c2[0, 1]) > 1e-3
e2 = elbo_analytic(x2, W2, b, s2, m2, np.log(np.diag(c2)))
assert e2 < lp2, "a diagonal q cannot match a correlated posterior: a strict gap remains"
assert abs(elbo_mc(x2, W2, b, s2, m2, np.log(np.diag(c2)), 40000, rng) - e2) < 0.02, "Monte Carlo ELBO agrees with the closed form"
mq, lq = m2 + 0.3, np.log(np.diag(c2)) + 0.5
r = np.random.default_rng(1)
b1 = np.mean([iwae_bound(x2, W2, b, s2, mq, lq, 1, r) for _ in range(2000)])
b10 = np.mean([iwae_bound(x2, W2, b, s2, mq, lq, 10, r) for _ in range(2000)])
b200 = np.mean([iwae_bound(x2, W2, b, s2, mq, lq, 200, r) for _ in range(300)])
assert b1 < b10 < b200 <= lp2 + 0.01, "the IWAE bound tightens as K grows"
assert abs(b1 - elbo_analytic(x2, W2, b, s2, mq, lq)) < 0.05
f = lambda z: z ** 2; fp = lambda z: 2 * z
gr = reparam_grad(fp, 1.5, 20000, np.random.default_rng(2)); gs = score_function_grad(f, 1.5, 20000, np.random.default_rng(3))
assert abs(gr.mean() - 3) < 0.05 and abs(gs.mean() - 3) < 0.25, "both estimators are unbiased for d/dmu E[z^2] = 2 mu"
assert gs.var() > 4 * gr.var(), "the score-function estimator has much higher variance"
print("all good")
