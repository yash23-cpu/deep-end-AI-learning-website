import itertools
import numpy as np

def grid_edges(n):
    e = []
    for r in range(n):
        for c in range(n):
            i = r * n + c
            if c + 1 < n:
                e.append((i, i + 1))
            if r + 1 < n:
                e.append((i, i + n))
    return e

def ising_exact(J, h, n):
    edges = grid_edges(n)
    N = n * n
    logws, ss = [], []
    for s in itertools.product([-1, 1], repeat=N):
        s = np.array(s)
        logws.append(J * sum(s[i] * s[j] for i, j in edges) + h * s.sum())
        ss.append(s)
    logws = np.array(logws); ss = np.array(ss)
    m = logws.max()
    w = np.exp(logws - m)
    logZ = m + np.log(w.sum())
    marg = (w[:, None] * ss).sum(0) / w.sum()
    return float(logZ), marg

def mean_field(J, h, n, iters=500, init=None):
    edges = grid_edges(n)
    N = n * n
    nb = [[] for _ in range(N)]
    for i, j in edges:
        nb[i].append(j); nb[j].append(i)
    m = np.full(N, 0.1) if init is None else np.array(init, float)
    for _ in range(iters):
        for i in range(N):
            m[i] = np.tanh(h + J * sum(m[j] for j in nb[i]))
    return m

def mf_elbo(J, h, n, m):
    edges = grid_edges(n)
    energy = J * sum(m[i] * m[j] for i, j in edges) + h * m.sum()
    p = np.clip((1 + m) / 2, 1e-12, 1 - 1e-12)
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p)).sum()
    return float(energy + ent)
