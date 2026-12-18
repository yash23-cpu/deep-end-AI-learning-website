import numpy as np
rng = np.random.default_rng(0)
dt = lambda x: 1 - np.tanh(x) ** 2
relu = lambda x: np.maximum(x, 0)
assert np.isclose(gauss_expect(lambda z: z ** 2), 1) and np.isclose(gauss_expect(lambda z: z ** 4), 3)
assert np.isclose(gauss_expect(lambda z: relu(z) ** 2), 0.5), "E[relu(z)^2] = 1/2"
assert np.isclose(variance_map(3.0, relu, 2.0, 0.0), 3.0), "He initialisation preserves the forward variance"
q = fixed_point_q(np.tanh, 4.0, 0.05)
assert np.isclose(variance_map(q, np.tanh, 4.0, 0.05), q, atol=1e-8)
assert np.isclose(corr_map(1.0, q, np.tanh, 4.0, 0.05), 1.0, atol=1e-8), "c = 1 is always a fixed point"
eps = 1e-4
slope = (1 - corr_map(1 - eps, q, np.tanh, 4.0, 0.05)) / eps
assert np.isclose(slope, chi1(q, dt, 4.0), rtol=0.02), "chi_1 is the slope of the correlation map at c = 1"
chaos = deep_corr(0.5, 40, q, np.tanh, 4.0, 0.05)
assert chi1(q, dt, 4.0) > 1 and chaos[-1] < 0.3 and abs(chaos[-1] - chaos[-2]) < 1e-3, "chaotic phase: nearby inputs decorrelate to c* < 1"
q2 = fixed_point_q(np.tanh, 1.0, 0.3)
order = deep_corr(0.2, 40, q2, np.tanh, 1.0, 0.3)
assert chi1(q2, dt, 1.0) < 1 and order[-1] > 0.9999, "ordered phase: every input collapses onto one"
x1 = rng.normal(size=100); x2 = 0.5 * x1 + np.sqrt(0.75) * rng.normal(size=100)
qs, cs = simulate_pair(x1, x2, 30, 1000, np.tanh, 4.0, 0.05, rng)
assert abs(np.mean(qs[-10:]) - q) < 0.15 * q and abs(np.mean(cs[-10:]) - chaos[-1]) < 0.08, "a finite random network obeys the mean-field theory"
qs, cs = simulate_pair(x1, x2, 30, 1000, np.tanh, 1.0, 0.3, rng)
assert cs[-1] > 0.99
assert abs(edge_of_chaos_sw2(np.tanh, dt, 0.0) - 1.0) < 0.03, "with no bias, the tanh edge of chaos is sigma_w^2 = 1"
e = edge_of_chaos_sw2(np.tanh, dt, 0.05)
assert 1.6 < e < 1.9 and np.isclose(chi1(fixed_point_q(np.tanh, e, 0.05), dt, e), 1, atol=1e-3)
assert edge_of_chaos_sw2(np.tanh, dt, 0.3) > e, "more bias variance needs more weight variance to stay critical"
r = []
for sw2 in [2.0, 1.5]:
    qs, _ = simulate_pair(x1, x2, 50, 500, relu, sw2, 0.0, rng)
    r.append(qs[-1] / qs[0])
assert 0.4 < r[0] < 2.5 and r[1] < 1e-4, f"ReLU signals survive 50 layers only at sigma_w^2 = 2 ({r})"
print("all good")
