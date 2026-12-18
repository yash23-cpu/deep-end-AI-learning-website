import numpy as np

def maxent_die(mean, faces=6):
    k = np.arange(1, faces + 1)
    def dist(lam):
        z = lam * k
        w = np.exp(z - z.max())
        return w / w.sum()
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if dist(mid) @ k < mean:
            lo = mid
        else:
            hi = mid
    return dist((lo + hi) / 2)

def logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)

def infonce(S):
    S = np.asarray(S, float)
    return float(np.mean(logsumexp(S, 1) - np.diag(S)))

def mi_lower_bound(S):
    return float(np.log(len(S)) - infonce(S))
