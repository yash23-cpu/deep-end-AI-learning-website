import math
import numpy as np

def softmax(z):
    z = np.asarray(z, float)
    z = z - z[np.isfinite(z)].max()
    e = np.exp(z)
    return e / e.sum()

def temperature_probs(logits, T):
    return softmax(np.asarray(logits, float) / T)

def top_k_filter(logits, k):
    logits = np.asarray(logits, float)
    kth = np.sort(logits)[-k]
    return np.where(logits >= kth, logits, -np.inf)

def top_p_filter(logits, p):
    logits = np.asarray(logits, float)
    pr = softmax(logits)
    order = np.argsort(-pr, kind="stable")
    cum = np.cumsum(pr[order])
    n_keep = int(np.searchsorted(cum, p - 1e-12) + 1)
    keep = np.zeros(len(logits), bool); keep[order[:n_keep]] = True
    return np.where(keep, logits, -np.inf)

def sample_token(logits, rng, T=1.0, k=None, p=None):
    z = np.asarray(logits, float) / T
    if k is not None:
        z = top_k_filter(z, k)
    if p is not None:
        z = top_p_filter(z, p)
    return int(rng.choice(len(z), p=softmax(z)))

def entropy(probs):
    probs = np.asarray(probs, float)
    nz = probs[probs > 0]
    return float(-np.sum(nz * np.log(nz)))

def lcs_len(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]

def rouge_l(cand, ref):
    l = lcs_len(cand, ref)
    if l == 0:
        return 0.0
    p, r = l / len(cand), l / len(ref)
    return 2 * p * r / (p + r)

def distinct_n(texts, n):
    grams = [tuple(t[i:i + n]) for t in texts for i in range(len(t) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0

def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)
