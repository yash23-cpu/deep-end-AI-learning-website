import numpy as np


def chunk(tokens, size, overlap):
    step = size - overlap
    out, start = [], 0
    while True:
        out.append(tokens[start:start + size])
        if start + size >= len(tokens):
            return out
        start += step


def rrf(rankings, k=60):
    score = {}
    for r in rankings:
        for i, d in enumerate(r):
            score[d] = score.get(d, 0.0) + 1.0 / (k + i + 1)
    return sorted(score, key=lambda d: (-score[d], str(d)))


def _cos(A, B):
    A = A / np.linalg.norm(A, axis=-1, keepdims=True)
    B = B / np.linalg.norm(B, axis=-1, keepdims=True)
    return A @ B.T


def mmr(q, D, lam, k):
    rel = _cos(D, q[None])[:, 0]
    sim = _cos(D, D)
    chosen = []
    while len(chosen) < min(k, len(D)):
        best, bv = None, -np.inf
        for i in range(len(D)):
            if i in chosen:
                continue
            red = max(sim[i, j] for j in chosen) if chosen else 0.0
            v = lam * rel[i] - (1 - lam) * red
            if v > bv:
                best, bv = i, v
        chosen.append(best)
    return chosen


def pack_context(scores, lengths, budget):
    used, out = 0, []
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        if used + lengths[i] <= budget:
            out.append(int(i))
            used += lengths[i]
    return out


def edges_first(ranked):
    n = len(ranked)
    out = [None] * n
    lo, hi = 0, n - 1
    for i, d in enumerate(ranked):
        if i % 2 == 0:
            out[lo] = d
            lo += 1
        else:
            out[hi] = d
            hi -= 1
    return out


def knn_lm(p_lm, dists, tokens, lam, temp=1.0):
    w = np.exp(-(np.asarray(dists) - np.min(dists)) / temp)
    w /= w.sum()
    p_knn = np.zeros_like(p_lm, dtype=float)
    np.add.at(p_knn, np.asarray(tokens), w)
    return lam * p_knn + (1 - lam) * np.asarray(p_lm)
