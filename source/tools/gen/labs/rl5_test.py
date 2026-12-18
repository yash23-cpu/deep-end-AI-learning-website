import numpy as np
rng = np.random.default_rng(0)
S, A, g = 5, 3, 0.9
P = rng.random((S, A, S)); P /= P.sum(2, keepdims=True); R = rng.normal(size=(S, A)); mu0 = np.full(S, 1 / S)
th = rng.normal(size=(S, A))
assert np.allclose(softmax_policy(th).sum(1), 1)
G = policy_gradient(P, R, mu0, g, th)
num = np.zeros_like(th)
for s in range(S):
    for a in range(A):
        tp = th.copy(); tp[s, a] += 1e-6; tm = th.copy(); tm[s, a] -= 1e-6
        num[s, a] = (exact_return(P, R, mu0, g, tp) - exact_return(P, R, mu0, g, tm)) / 2e-6
assert np.allclose(G, num, atol=1e-6), "the policy gradient theorem matches finite differences"
t2 = th.copy()
for _ in range(300): t2 = t2 + 2.0 * policy_gradient(P, R, mu0, g, t2)
v = np.zeros(S)
for _ in range(2000): v = (R + g * P @ v).max(1)
assert abs(exact_return(P, R, mu0, g, t2) - mu0 @ v) < 1e-2, "gradient ascent on a tabular softmax policy approaches the optimal return"
assert np.allclose(discounted_returns(np.array([1.0, 0.0, 2.0]), 0.5), [1.5, 1.0, 2.0])
rw = np.array([1.0, 0.0, 2.0, -1.0]); vals = np.array([0.5, 0.2, 1.0, 0.3]); lv = 0.7
d0 = rw + 0.9 * np.append(vals[1:], lv) - vals
assert np.allclose(gae(rw, vals, lv, 0.9, 0.0), d0), "lambda = 0 gives one-step TD errors"
mcr = discounted_returns(np.append(rw[:-1], rw[-1] + 0.9 * lv), 0.9)
assert np.allclose(gae(rw, vals, lv, 0.9, 1.0), mcr - vals), "lambda = 1 gives Monte Carlo returns minus the baseline"
means = np.array([1.0, 2.0, 3.0]) + 5.0; tb = np.array([0.2, -0.1, 0.0])
pi = softmax_policy(tb); true = pi * (means - pi @ means)
g0 = reinforce_bandit_grads(tb, means, 100000, np.random.default_rng(1), 0.0)
gb = reinforce_bandit_grads(tb, means, 100000, np.random.default_rng(2), pi @ means)
assert np.allclose(g0.mean(0), true, atol=0.06) and np.allclose(gb.mean(0), true, atol=0.03), "REINFORCE is unbiased with or without a baseline"
assert g0.var(0).sum() > 5 * gb.var(0).sum(), "and a baseline cuts its variance sharply when rewards have a large offset"
print("all good")
