import numpy as np
def expand(groups):
    t, y, z = [], [], []
    for tt, zz, succ, tot in groups:
        t += [tt] * tot; z += [zz] * tot; y += [1] * succ + [0] * (tot - succ)
    return np.array(t), np.array(y), np.array(z)
# Charig et al. (1986) kidney stones: treatment A (t=1) vs B (t=0), small (z=0) and large (z=1) stones
t, y, z = expand([(1, 0, 81, 87), (1, 1, 192, 263), (0, 0, 234, 270), (0, 1, 55, 80)])
assert naive_effect(t, y) < 0, "overall, treatment B looks better"
assert backdoor_effect(t, y, z) > 0.05, "adjusting for stone size, treatment A is better: Simpson's paradox"
assert abs(ipw_effect(t, y, z) - backdoor_effect(t, y, z)) < 1e-9, "with stratum propensities, IPW equals the backdoor adjustment"
rng = np.random.default_rng(7)
n = 200000
zz = rng.integers(0, 3, n)
tt = (rng.random(n) < np.array([0.2, 0.5, 0.9])[zz]).astype(int)
yy = (rng.random(n) < 0.1 + 0.1 * tt + 0.25 * zz).astype(int)
assert naive_effect(tt, yy) > 0.25, "confounding by z inflates the naive estimate"
assert abs(backdoor_effect(tt, yy, zz) - 0.1) < 0.01, "the backdoor adjustment recovers the true causal effect of 0.1"
assert abs(ipw_effect(tt, yy, zz) - 0.1) < 0.01
t2 = rng.integers(0, 2, n)
y2 = rng.integers(0, 2, n)
c = ((t2 + y2 + (rng.random(n) < 0.1)) >= 2).astype(int)
assert abs(naive_effect(t2, y2)) < 0.01, "T has no effect on Y here"
assert abs(backdoor_effect(t2, y2, c)) > 0.1, "adjusting for a collider manufactures an effect that is not there"
print("all good")
