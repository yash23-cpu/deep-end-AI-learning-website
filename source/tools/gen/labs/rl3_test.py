import numpy as np
means = np.array([0.3, 0.5, 0.55, 0.6])
assert np.allclose(regret(means, np.array([3, 0, 1])), [0, 0.3, 0.4])
assert np.allclose(ucb_index(np.array([3.0, 1.0]), np.array([4.0, 1.0]), 10), [0.75 + np.sqrt(2 * np.log(10) / 4), 1 + np.sqrt(2 * np.log(10))])
T = 4000
def avg_regret(f, runs=8):
    return np.mean([f(np.random.default_rng(i))[-1] for i in range(runs)], axis=0)
reg_e = avg_regret(lambda r: regret(means, eps_greedy_bandit(means, T, 0.1, r)))
reg_u = avg_regret(lambda r: regret(means, ucb1(means, T, r)))
reg_t = avg_regret(lambda r: regret(means, thompson(means, T, r)))
assert reg_t < reg_u and reg_t < reg_e, "Thompson sampling has the lowest regret here"
assert reg_e > 0.1 * T * np.mean(np.max(means) - means) * 0.8, "fixed-epsilon exploration pays linear regret forever"
r_half = np.mean([regret(means, thompson(means, T // 2, np.random.default_rng(i)))[-1] for i in range(8)])
assert reg_t < 1.7 * r_half, "Thompson sampling's regret grows sublinearly"
p = ucb1(means, T, np.random.default_rng(0))
assert set(p[:4]) == {0, 1, 2, 3}, "UCB1 pulls every arm once first"
assert np.mean(p[-1000:] == 3) > 0.6
print("all good")
