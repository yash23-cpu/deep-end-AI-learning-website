import numpy as np
rng = np.random.default_rng(0)
assert abs(norm_ppf(0.975) - 1.959964) < 1e-5 and abs(norm_cdf(0) - 0.5) < 1e-12
a = rng.normal(1, 1, 10); b = rng.normal(0, 2, 30)
t, df = welch_t(a, b)
va, vb = a.var(ddof=1) / 10, b.var(ddof=1) / 30
assert np.isclose(t, (a.mean() - b.mean()) / np.sqrt(va + vb)) and 9 <= df <= 38, "Welch degrees of freedom lie between the smaller sample's and the pooled"
assert seeds_needed(1.0, 1.0) == 16 and seeds_needed(0.5, 1.0) == 63, "halving the effect quadruples the seeds"
n = seeds_needed(1.0, 1.0); hits = 0
for _ in range(2000):
    x, y = rng.normal(1, 1, n), rng.normal(0, 1, n)
    hits += abs(welch_t(x, y)[0]) > 1.96
assert 0.72 < hits / 2000 < 0.88, f"the computed sample size gives about 80% power ({hits / 2000})"
assert np.isclose(expected_max_noise(2, 1.0, 200000, rng), 1 / np.sqrt(np.pi), atol=0.01), "E max of two standard normals is 1/sqrt(pi)"
assert expected_max_noise(50, 0.5, 20000, rng) > 1.0, "tuning 50 configurations on a noisy validation set inflates the best score by two noise sds"
assert iqm([0, 1, 2, 3, 4, 5, 6, 100]) == 3.5, "the interquartile mean ignores the outlier"
sc = rng.normal(0.5, 0.1, size=(10, 5))
lo, hi = stratified_bootstrap_ci(sc, iqm, 500, rng)
assert lo < iqm(sc) < hi and hi - lo < 0.15
sc2 = sc.copy(); sc2[:, 0] = 0.5
idx_used = []
def spy(s):
    idx_used.append(np.allclose(s[:, 0], 0.5)); return float(np.mean(s))
stratified_bootstrap_ci(sc2, spy, 20, rng)
assert all(idx_used), "runs are resampled within each task, so a constant task stays constant"
assert prob_improvement([2, 3], [1, 1]) == 1.0 and prob_improvement([1], [1]) == 0.5
assert np.isclose(prob_improvement(rng.normal(0, 1, 400), rng.normal(0, 1, 400)), 0.5, atol=0.05)
print("all good")
