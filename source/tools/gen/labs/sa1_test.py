import numpy as np
rng = np.random.default_rng(0)
true = np.array([[1.0, 2.0, 0.0]]); noise = np.array([[0.0, -3.0, 2.0]])
t, p = select_by_proxy(true, noise)
assert t[0] == 0.0 and p[0] == 2.0, "pick the highest proxy, report its true value"
assert np.isclose(regressional_slope(1.0, 1.0), 0.5)
N = rng.standard_normal((20000, 16)); Z = rng.standard_normal((20000, 16))
t, p = select_by_proxy(N, Z)
assert abs(t.mean() / p.mean() - regressional_slope(1, 1)) < 0.03, "with Gaussian noise the true gain is a fixed fraction of the proxy gain"
ns = [1, 4, 16, 64, 256]
light = goodhart_curve(ns, lambda r, s: r.standard_normal(s), 3000, np.random.default_rng(1))
heavy = goodhart_curve(ns, lambda r, s: r.standard_t(1.2, s) * 3, 3000, np.random.default_rng(1))
assert np.all(np.diff(light) > 0), "light-tailed error: more optimisation keeps helping, at half speed"
assert heavy[2] > heavy[0] + 0.1 and heavy[-1] < heavy[2] - 0.1, "heavy-tailed error: optimisation first helps, then selects for error"
P, Rt, Rp = race_mdp()
assert P.shape == (7, 2, 7) and np.allclose(P.sum(2), 1)
Vt, pt = value_iteration(P, Rt, 0.95)
Vp, pp = value_iteration(P, Rp, 0.95)
assert np.isclose(Vt[0], 10 * 0.95 ** 5), "the intended task: drive to the finish"
assert pp[2] == 1 and pt[2] == 0, "the proxy-optimal policy circles at the loop state"
assert np.isclose(Vp[2], 1 / (1 - 0.95)), "circling forever is worth 20 under the proxy"
assert np.isclose(policy_return(P, Rt, pp, 0.95, 0, 500), 0.0), "and nothing under the true reward"
assert np.isclose(policy_return(P, Rt, pt, 0.95, 0, 500), Vt[0])
P2, _, Rp2 = race_mdp(loop_reward=0.2)
Vp2, pp2 = value_iteration(P2, Rp2, 0.95)
assert pp2[2] == 0, "with a small enough bonus the proxy agrees with the task"
print("all good")
