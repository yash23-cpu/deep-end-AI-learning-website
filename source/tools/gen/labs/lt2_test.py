import numpy as np
rng = np.random.default_rng(0)
assert np.isclose(kl_bernoulli(0.5, 0.5), 0) and kl_bernoulli(0.1, 0.3) > 0
assert np.isclose(kl_bernoulli(0.2, 0.5), 0.2 * np.log(0.4) + 0.8 * np.log(1.6))
p = kl_inverse_upper(0.05, 0.02)
assert p > 0.05 and np.isclose(kl_bernoulli(0.05, p), 0.02, atol=1e-6), "the inverse lands exactly on the KL level set"
assert kl_inverse_upper(0.05, 0.0) - 0.05 < 1e-6
for emp, kl in [(0.0, 5.0), (0.02, 50.0), (0.1, 200.0), (0.3, 10.0)]:
    a, b = pac_bayes_kl_bound(emp, kl, 2000, 0.05), mcallester_bound(emp, kl, 2000, 0.05)
    assert emp <= a <= b + 1e-9, "Pinsker: the kl form is never looser than McAllester"
assert pac_bayes_kl_bound(0.0, 5.0, 2000, 0.05) < 0.5 * (mcallester_bound(0.0, 5.0, 2000, 0.05)), "at zero empirical error the kl form is far tighter (fast rate)"
mq, mp = rng.normal(size=7), rng.normal(size=7)
sq, sp = 0.3, 1.2
mc = []
for _ in range(1):
    z = mq + sq * rng.standard_normal((200000, 7))
    lq = -np.sum((z - mq) ** 2, 1) / (2 * sq ** 2) - 7 * np.log(sq)
    lp = -np.sum((z - mp) ** 2, 1) / (2 * sp ** 2) - 7 * np.log(sp)
    mc.append(np.mean(lq - lp))
assert np.isclose(kl_gauss_iso(mq, sq, mp, sp), mc[0], rtol=0.02), "matches a Monte Carlo estimate"
assert np.isclose(kl_gauss_iso(mq, 1.0, mq, 1.0), 0)
assert np.isclose(occam_bound(np.log(1000), 500, 0.05), (np.log(1000) + np.log(20)) / 500)
d, n = 50, 2000
wt = rng.normal(size=d)
X = rng.normal(size=(n, d)); y = (X @ wt + 0.5 * rng.normal(size=n) > 0).astype(float)
w = np.zeros(d)
for _ in range(300):
    pr = 1 / (1 + np.exp(-(X @ w)))
    w -= 0.5 * (X.T @ (pr - y) / n + 1e-3 * w)
b, s = best_bound(w, X, y, [0.05, 0.1, 0.2, 0.4], 1.5 * np.linalg.norm(w) / np.sqrt(d), 0.05, 20, rng)
assert b < 0.3 and s is not None, f"a non-vacuous bound on a 50-parameter classifier ({b:.3f})"
assert b > stochastic_error(w, s, X, y, 20, rng), "and the bound sits above the training error"
print("all good")
