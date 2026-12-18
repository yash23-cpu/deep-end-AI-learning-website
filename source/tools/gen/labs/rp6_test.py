import numpy as np
rng = np.random.default_rng(0)
p = np.array([0.05, 0.1, 0.3, 0.12])
pulls, wins = thompson(p, 2000, rng)
assert pulls.sum() == 2000 and pulls[2] > 1500, "Thompson sampling concentrates effort on the best direction"
assert pulls.min() >= 5, "while still trying the others"
assert wins > 0.9 * 0.3 * 2000 and wins > 1.6 * p.mean() * 2000, "and beats spreading effort evenly"
U = np.array([[10.0, -5.0], [2.0, 2.0]])
assert np.isclose(evpi(U, [0.5, 0.5]), 3.5), "a pilot experiment that resolves the uncertainty is worth 3.5"
assert np.isclose(evpi(U, [1.0, 0.0]), 0) and evpi(U, [0.3, 0.7]) >= 0, "information is worthless when you already know, and never negative"
assert pert_mean(2, 4, 12) == 5
med = [5.0, 10.0, 3.0, 8.0]
s = schedule_samples(med, [0.6] * 4, 200000, rng)
assert np.isclose(np.mean(s), sum(med) * np.exp(0.18), rtol=0.01), "the mean of a lognormal is its median times exp(sigma^2/2)"
assert p_on_time(s, sum(med)) < 0.5, "a plan built from median estimates is more likely late than not"
b = buffer_for(s, 0.9)
assert np.isclose(p_on_time(s, b), 0.9, atol=0.005) and b > 1.3 * sum(med)
print("all good")
