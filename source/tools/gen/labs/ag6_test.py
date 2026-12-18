import math
import numpy as np
assert pass_hat_k(8, 8, 8) == 1.0 and pass_hat_k(8, 4, 1) == 0.5
assert np.isclose(pass_hat_k(8, 6, 4), math.comb(6, 4) / math.comb(8, 4))
assert pass_hat_k(8, 3, 4) == 0.0, "fewer successes than k: some k-subset contains a failure"
rng = np.random.default_rng(0)
ps = rng.beta(2, 1, 300)
c = rng.binomial(8, ps)
est1 = np.mean([pass_hat_k(8, ci, 1) for ci in c])
est4 = np.mean([pass_hat_k(8, ci, 4) for ci in c])
assert abs(est1 - np.mean(ps)) < 0.04 and abs(est4 - np.mean(ps ** 4)) < 0.04, "unbiased for the mean of p^k"
assert est4 < est1 - 0.15, "consistency is much harder than average success"
assert np.isclose(compound_success(0.99, 100), 0.99 ** 100)
assert np.isclose(with_retries(0.9, 10, 0), 0.9 ** 10)
assert with_retries(0.9, 50, 2) > 0.95 > compound_success(0.9, 50), "detected and retried errors stop compounding"
mins = 2.0 ** rng.uniform(-2, 10, 3000)
a0, b0 = 3.0, -0.6
y = rng.random(3000) < 1 / (1 + np.exp(-(a0 + b0 * np.log2(mins))))
a, b = fit_logistic(np.log2(mins), y)
assert abs(a - a0) < 0.25 and abs(b - b0) < 0.06, (a, b)
h = time_horizon(a, b)
assert abs(np.log2(h) - 5.0) < 0.3, "the 50% horizon is where a + b log2(t) = 0: 2^5 = 32 minutes"
assert time_horizon(a, b, 0.8) < h, "an 80% horizon is shorter"
yrs = np.array([2019.0, 2020.5, 2022.0, 2023.5, 2025.0])
hz = 0.1 * 2.0 ** ((yrs - 2019) * 12 / 7)
assert np.isclose(doubling_time_months(yrs, hz), 7.0), "fit log2(horizon) linearly in time"
costs = [1.0, 2.0, 2.0, 3.0, 5.0, 0.5]
scores = [0.60, 0.70, 0.65, 0.69, 0.80, 0.40]
assert pareto_front(costs, scores) == [5, 0, 1, 4], "dominated configurations are dropped"
print("all good")
