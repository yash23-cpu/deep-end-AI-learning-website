import numpy as np

def h2(p):
    if p <= 0 or p >= 1:
        return 0.0
    return float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))

def channel_mi(px, W):
    px, W = np.asarray(px, float), np.asarray(W, float)
    J = px[:, None] * W
    py = J.sum(axis=0)
    m = J > 0
    return float((J[m] * np.log2(J[m] / (px[:, None] * py[None, :])[m])).sum())

def blahut_arimoto(W, iters=2000, tol=1e-12):
    W = np.asarray(W, float)
    n = W.shape[0]
    p = np.ones(n) / n
    for _ in range(iters):
        py = p @ W
        with np.errstate(divide="ignore", invalid="ignore"):
            D = np.where(W > 0, W * np.log2(W / py[None, :]), 0.0).sum(axis=1)
        new = p * 2 ** D
        new /= new.sum()
        if np.abs(new - p).max() < tol:
            p = new
            break
        p = new
    return channel_mi(p, W), p

def fano_min_error(h, K):
    lo, hi = 0.0, (K - 1) / K
    if h <= 0:
        return 0.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if h2(mid) + mid * np.log2(K - 1) < h:
            lo = mid
        else:
            hi = mid
    return hi
