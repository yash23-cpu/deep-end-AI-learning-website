import numpy as np
from itertools import product

def pac_sample_complexity(h_size, eps, delta):
    return int(np.ceil((np.log(h_size) + np.log(1 / delta)) / eps))

def agnostic_bound(h_size, n, delta):
    return float(np.sqrt((np.log(h_size) + np.log(2 / delta)) / (2 * n)))

def interval_labelings(xs):
    xs = sorted(xs)
    n = len(xs)
    labs = {tuple([0] * n)}
    for i in range(n):
        for j in range(i, n):
            labs.add(tuple(1 if i <= k <= j else 0 for k in range(n)))
    return labs

def rect_shatters(points):
    P = np.asarray(points, float)
    for lab in product([0, 1], repeat=len(P)):
        lab = np.array(lab, bool)
        if not lab.any():
            continue
        lo, hi = P[lab].min(axis=0), P[lab].max(axis=0)
        inside = np.all((P >= lo) & (P <= hi), axis=1)
        if np.any(inside & ~lab):
            return False
    return True

def rademacher_thresholds(x, trials, seed):
    rng = np.random.default_rng(seed)
    o = np.argsort(x)
    n = len(x)
    tot = 0.0
    for _ in range(trials):
        sig = rng.choice([-1.0, 1.0], n)[o]
        pre = np.r_[0, np.cumsum(sig)]
        tot += np.max(np.abs(pre[-1] - 2 * pre)) / n
    return tot / trials

def double_descent(n, p_list, d, noise, trials, seed):
    rng = np.random.default_rng(seed)
    beta = rng.normal(size=d) / np.sqrt(d)
    out = []
    for p in p_list:
        errs = []
        for _ in range(trials):
            V = rng.normal(size=(p, d)) / np.sqrt(d)
            X = rng.normal(size=(n, d)); Xt = rng.normal(size=(500, d))
            y = X @ beta + noise * rng.normal(size=n)
            F, Ft = np.maximum(X @ V.T, 0), np.maximum(Xt @ V.T, 0)
            w = np.linalg.pinv(F) @ y
            errs.append(np.mean((Ft @ w - Xt @ beta) ** 2))
        out.append(float(np.median(errs)))
    return out
