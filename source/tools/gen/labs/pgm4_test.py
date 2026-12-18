import numpy as np, itertools
rng = np.random.default_rng(4)
pi = np.array([0.5, 0.5]); A = np.array([[0.7, 0.3], [0.3, 0.7]]); B = np.array([[0.9, 0.1], [0.2, 0.8]])
obs = [0, 0, 1, 0, 0]
post, ll = forward_backward(pi, A, B, obs)
assert post.shape == (5, 2) and np.allclose(post.sum(1), 1)
def brute(pi, A, B, obs):
    S = len(pi); T = len(obs); P = np.zeros((T, S)); tot = 0.0
    for path in itertools.product(range(S), repeat=T):
        p = pi[path[0]] * B[path[0], obs[0]]
        for t in range(1, T): p *= A[path[t - 1], path[t]] * B[path[t], obs[t]]
        tot += p
        for t in range(T): P[t, path[t]] += p
    return P / tot, np.log(tot)
bp, bl = brute(pi, A, B, obs)
assert np.allclose(post, bp) and abs(ll - bl) < 1e-10, "smoothed posteriors and log-likelihood must match enumeration"
for _ in range(10):
    S, V, T = 3, 4, 6
    pi2 = rng.dirichlet(np.ones(S)); A2 = rng.dirichlet(np.ones(S), S); B2 = rng.dirichlet(np.ones(V), S)
    o = list(rng.integers(0, V, T))
    p2, l2 = forward_backward(pi2, A2, B2, o); bp2, bl2 = brute(pi2, A2, B2, o)
    assert np.allclose(p2, bp2) and abs(l2 - bl2) < 1e-9
long = list(rng.integers(0, 2, 5000))
pl, lll = forward_backward(pi, A, B, long)
assert np.isfinite(lll) and lll < -1000 and np.allclose(pl.sum(1), 1), "use scaling: 5,000 steps must not underflow"
q, r = 0.1, 1.0
true = np.cumsum(rng.normal(0, np.sqrt(q), 300)); zs = true + rng.normal(0, np.sqrt(r), 300)
m, v = kalman_1d(zs, q, r, 0.0, 1.0)
pinf = (q + np.sqrt(q * q + 4 * q * r)) / 2
assert abs(v[-1] - pinf * r / (pinf + r)) < 1e-6, "the posterior variance converges to the Riccati fixed point"
assert np.mean((m - true) ** 2) < np.mean((zs - true) ** 2) / 2, "filtering should beat the raw measurements by a wide margin"
pm = particle_filter(zs, 2000, q, r, 0.0, 1.0, seed=5)
assert np.mean(np.abs(pm - m)) < 0.1, "with 2,000 particles the particle filter should track the exact Kalman mean"
print("all good")
