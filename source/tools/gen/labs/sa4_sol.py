import math
import numpy as np


def p_detect(p, k):
    return 1 - (1 - p) ** k


def samples_needed(p, confidence):
    return math.ceil(math.log(1 - confidence) / math.log(1 - p))


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def cp_upper(k, n, confidence=0.95):
    if k == n:
        return 1.0
    a = 1 - confidence
    lo, hi = k / n, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if binom_cdf(k, n, mid) > a:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cp_lower(k, n, confidence=0.95):
    if k == 0:
        return 0.0
    return 1 - cp_upper(n - k, n, confidence)


def rule_of_three(n):
    return 3 / n


def permutation_test(a, b, B, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = b.mean() - a.mean()
    pooled = np.concatenate([a, b])
    count = 0
    for _ in range(B):
        perm = rng.permutation(pooled)
        if perm[len(a):].mean() - perm[:len(a)].mean() >= obs:
            count += 1
    return obs, (count + 1) / (B + 1)


def crosses_threshold(k, n, threshold, confidence=0.95):
    lo = cp_lower(k, n, confidence)
    hi = cp_upper(k, n, confidence)
    if lo > threshold:
        return "above"
    if hi < threshold:
        return "below"
    return "inconclusive"
