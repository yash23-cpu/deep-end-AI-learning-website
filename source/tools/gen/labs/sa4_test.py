import math
import numpy as np
assert np.isclose(p_detect(0.05, 20), 1 - 0.95 ** 20)
assert samples_needed(0.05, 0.95) == 59, "a 5% capability needs 59 attempts to be seen with 95% confidence"
assert samples_needed(0.5, 0.99) == 7
u = cp_upper(0, 100)
assert np.isclose(u, 1 - 0.05 ** (1 / 100), atol=1e-9), "zero successes: solve (1 - p)^n = alpha"
assert abs(u - rule_of_three(100)) < 0.001, "close to the rule of three"
assert np.isclose(binom_cdf(3, 10, cp_upper(3, 10)), 0.05, atol=1e-9)
assert np.isclose(cp_lower(7, 10), 1 - cp_upper(3, 10))
assert cp_lower(0, 10) == 0.0 and cp_upper(10, 10) == 1.0
assert cp_lower(30, 100) < 0.3 < cp_upper(30, 100)
assert crosses_threshold(30, 100, 0.2) == "above" and crosses_threshold(1, 100, 0.1) == "below" and crosses_threshold(12, 100, 0.1) == "inconclusive"
rng = np.random.default_rng(0)
ctrl = rng.normal(5, 2, 40); treat = rng.normal(6.5, 2, 40)
obs, p = permutation_test(ctrl, treat, 2000, np.random.default_rng(1))
assert np.isclose(obs, treat.mean() - ctrl.mean()) and p < 0.01, "a real uplift"
_, p0 = permutation_test(ctrl, rng.normal(5, 2, 40), 2000, np.random.default_rng(2))
assert p0 > 0.05
_, pmin = permutation_test([0, 0], [1, 1], 50, np.random.default_rng(3))
assert pmin >= 1 / 51, "never report p = 0 from a finite permutation test"
print("all good")
