import math
import numpy as np


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def norm_ppf(p):
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def welch_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return float(t), float(df)


def seeds_needed(effect, sd, alpha=0.05, power=0.8):
    z = norm_ppf(1 - alpha / 2) + norm_ppf(power)
    return int(math.ceil(2 * (z * sd / effect) ** 2))


def expected_max_noise(k, sd, trials, rng):
    return float(np.mean(np.max(sd * rng.standard_normal((trials, k)), axis=1)))


def iqm(x):
    x = np.sort(np.asarray(x, float).ravel())
    c = int(0.25 * len(x))
    return float(np.mean(x[c:len(x) - c]))


def stratified_bootstrap_ci(scores, stat, reps, rng, alpha=0.05):
    scores = np.asarray(scores, float)
    runs, tasks = scores.shape
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, runs, size=(runs, tasks))
        vals.append(stat(np.take_along_axis(scores, idx, axis=0)))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def prob_improvement(x, y):
    x, y = np.asarray(x, float)[:, None], np.asarray(y, float)[None, :]
    return float(np.mean((x > y) + 0.5 * (x == y)))
