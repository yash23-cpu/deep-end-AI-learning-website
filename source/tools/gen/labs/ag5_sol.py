import math
import numpy as np


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def mean_ci(scores, z=1.96):
    x = np.asarray(scores, float)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(len(x))
    return m, m - z * se, m + z * se


def paired_bootstrap(a, b, B, rng):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = len(a)
    idx = rng.integers(0, n, size=(B, n))
    diffs = (a[idx] - b[idx]).mean(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return (a - b).mean(), lo, hi, float(np.mean(diffs <= 0))


def mcnemar(a, b):
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    n01 = int(np.sum(~a & b))
    n10 = int(np.sum(a & ~b))
    if n01 + n10 == 0:
        return n01, n10, 0.0, 1.0
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return n01, n10, chi2, math.erfc(math.sqrt(chi2 / 2))


def bradley_terry(wins, iters=1000):
    W = np.asarray(wins, float)
    n = len(W)
    p = np.ones(n)
    games = W + W.T
    for _ in range(iters):
        denom = np.array([sum(games[i, j] / (p[i] + p[j]) for j in range(n) if j != i) for i in range(n)])
        p = W.sum(1) / denom
        p /= np.exp(np.mean(np.log(p)))
    return p


def elo_scores(p, base=1000.0):
    r = 400 * np.log10(p)
    return r - r.mean() + base


def ngrams(tokens, n):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def contamination(test_tokens, train_ngrams, n):
    g = [tuple(test_tokens[i:i + n]) for i in range(len(test_tokens) - n + 1)]
    if not g:
        return 0.0
    return sum(x in train_ngrams for x in g) / len(g)
