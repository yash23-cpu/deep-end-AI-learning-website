import numpy as np
rng = np.random.default_rng(0)
b = linear_betas(1000)
assert b.shape == (1000,) and np.isclose(b[0], 1e-4) and np.isclose(b[-1], 0.02)
ab = np.cumprod(1 - b)
assert ab[-1] < 1e-4, "after 1000 linear steps almost no signal is left"
ac = cosine_alpha_bar(1000)
assert ac.shape == (1000,) and np.all(np.diff(ac) < 0) and ac[0] > 0.999
assert ac[499] > ab[499] + 0.3, "the cosine schedule destroys information more slowly in the middle"
bc = betas_from_alpha_bar(ac)
assert np.allclose(np.cumprod(1 - bc)[:-1], ac[:-1]) and bc.max() <= 0.999
x0 = np.full((20000, 1), 2.0); e = rng.standard_normal(x0.shape)
xt = q_sample(x0, 300, ab, e)
assert abs(xt.mean() - 2 * np.sqrt(ab[300])) < 0.03 and abs(xt.var() - (1 - ab[300])) < 0.03
t = 400; x0s, xts = rng.normal(size=3), rng.normal(size=3)
m, v = posterior_mean_var(x0s, xts, t, b)
ab_prev = ab[t - 1]
prec = 1 / (1 - ab_prev) + (1 - b[t]) / b[t]
mref = (np.sqrt(ab_prev) * x0s / (1 - ab_prev) + np.sqrt(1 - b[t]) * xts / b[t]) / prec
assert np.allclose(m, mref) and np.isclose(v, 1 / prec), "posterior matches Bayes' rule for two Gaussians"
m0, v0 = posterior_mean_var(x0s, xts, 0, b)
assert np.allclose(m0, x0s) and np.isclose(v0, 0), "at t = 0 the posterior is the clean data"
data = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
den = lambda x, t, a: optimal_denoiser(x, t, a, data)
xq = np.array([[1.9, 0.1]])
assert np.allclose(den(xq, 0, ab)[0], data[1], atol=1e-6), "at low noise the optimal denoiser snaps to the nearest data point"
assert np.allclose(den(np.zeros((1, 2)), 999, ab)[0], data.mean(0), atol=1e-2), "at high noise it returns the data mean"
xt1 = np.array([[0.5, -0.3]]); x0h, eh = den(xt1, 200, ab)
assert np.allclose(np.sqrt(ab[200]) * x0h + np.sqrt(1 - ab[200]) * eh, xt1)
bs = linear_betas(200, 1e-4, 0.1)
S = ddpm_sample(1500, 2, bs, den, np.random.default_rng(1))
dist = np.sqrt(((S[:, None] - data[None]) ** 2).sum(-1))
near = dist.min(1) < 0.05
assert near.mean() > 0.97, "with the exact denoiser for a finite dataset, samples reproduce training points: memorisation"
frac = np.bincount(dist.argmin(1), minlength=3) / 1500
assert np.all(np.abs(frac - 1 / 3) < 0.06), "each training point is reached equally often"
D = ddim_sample(np.random.default_rng(2).standard_normal((1500, 2)), np.cumprod(1 - bs), den, 40)
dD = np.sqrt(((D[:, None] - data[None]) ** 2).sum(-1))
assert (dD.min(1) < 0.05).mean() > 0.97 and np.all(np.abs(np.bincount(dD.argmin(1), minlength=3) / 1500 - 1 / 3) < 0.06), "deterministic DDIM in 40 steps does the same"
x_T = np.random.default_rng(3).standard_normal((5, 2))
assert np.allclose(ddim_sample(x_T, np.cumprod(1 - bs), den, 40), ddim_sample(x_T, np.cumprod(1 - bs), den, 40)), "DDIM is deterministic"
print("all good")
