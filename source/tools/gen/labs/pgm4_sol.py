import numpy as np

def forward_backward(pi, A, B, obs):
    pi, A, B = (np.asarray(x, float) for x in (pi, A, B))
    T, S = len(obs), len(pi)
    alpha = np.zeros((T, S)); c = np.zeros(T)
    a = pi * B[:, obs[0]]
    c[0] = a.sum(); alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[:, obs[t]]
        c[t] = a.sum(); alpha[t] = a / c[t]
    beta = np.ones((T, S))
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (B[:, obs[t + 1]] * beta[t + 1])) / c[t + 1]
    post = alpha * beta
    post /= post.sum(axis=1, keepdims=True)
    return post, float(np.log(c).sum())

def kalman_1d(zs, q, r, x0, p0):
    x, p = x0, p0
    ms, vs = [], []
    for z in zs:
        p = p + q
        k = p / (p + r)
        x = x + k * (z - x)
        p = (1 - k) * p
        ms.append(x); vs.append(p)
    return np.array(ms), np.array(vs)

def particle_filter(zs, n, q, r, x0, p0, seed=0):
    rng = np.random.default_rng(seed)
    parts = rng.normal(x0, np.sqrt(p0), n)
    means = []
    for z in zs:
        parts = parts + rng.normal(0, np.sqrt(q), n)
        logw = -0.5 * (z - parts) ** 2 / r
        w = np.exp(logw - logw.max()); w /= w.sum()
        means.append(float(w @ parts))
        parts = parts[rng.choice(n, n, p=w)]
    return np.array(means)
