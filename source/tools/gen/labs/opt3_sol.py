import numpy as np

def project_simplex(v):
    v = np.asarray(v, dtype=float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    k = np.arange(1, len(v) + 1)
    r = k[u - (css - 1) / k > 0][-1]
    tau = (css[r - 1] - 1) / r
    return np.maximum(v - tau, 0.0)

def simplex_lsq(A, b, iters=5000):
    n = A.shape[1]
    L = np.linalg.norm(A, 2) ** 2
    x = np.full(n, 1.0 / n)
    for _ in range(iters):
        x = project_simplex(x - A.T @ (A @ x - b) / L)
    return x

def kkt_gap(g, x, tol=1e-9):
    g, x = np.asarray(g, float), np.asarray(x, float)
    on = x > tol
    nu = -np.mean(g[on])
    stat = np.max(np.abs(g[on] + nu))
    off = np.max(np.maximum(0.0, -(g[~on] + nu))) if (~on).any() else 0.0
    return float(max(stat, off))

def kl_regularized_policy(ref, r, beta):
    logits = np.log(np.asarray(ref, float)) + np.asarray(r, float) / beta
    logits -= logits.max()
    p = np.exp(logits)
    return p / p.sum()
