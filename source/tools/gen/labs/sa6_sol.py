from itertools import permutations
import numpy as np


def pairwise_wins(ballots, candidates):
    idx = {c: i for i, c in enumerate(candidates)}
    W = np.zeros((len(candidates), len(candidates)), int)
    for count, ranking in ballots:
        for i, a in enumerate(ranking):
            for b in ranking[i + 1:]:
                W[idx[a], idx[b]] += count
    return W


def plurality(ballots, candidates):
    t = {c: 0 for c in candidates}
    for count, r in ballots:
        t[r[0]] += count
    return max(candidates, key=lambda c: (t[c], -candidates.index(c)))


def borda(ballots, candidates):
    m = len(candidates)
    t = {c: 0 for c in candidates}
    for count, r in ballots:
        for i, c in enumerate(r):
            t[c] += count * (m - 1 - i)
    return max(candidates, key=lambda c: (t[c], -candidates.index(c)))


def condorcet_winner(ballots, candidates):
    W = pairwise_wins(ballots, candidates)
    for i, c in enumerate(candidates):
        if all(W[i, j] > W[j, i] for j in range(len(candidates)) if j != i):
            return c
    return None


def kemeny(ballots, candidates):
    W = pairwise_wins(ballots, candidates)
    idx = {c: i for i, c in enumerate(candidates)}
    best, bs = None, -1
    for perm in permutations(candidates):
        s = sum(W[idx[a], idx[b]] for i, a in enumerate(perm) for b in perm[i + 1:])
        if s > bs:
            best, bs = list(perm), s
    return best


def group_rates(y, yhat, g):
    y, yhat, g = map(np.asarray, (y, yhat, g))
    out = {}
    for k in np.unique(g):
        m = g == k
        yy, pp = y[m], yhat[m]
        out[k.item() if hasattr(k, "item") else k] = {
            "base_rate": float(yy.mean()),
            "tpr": float(pp[yy == 1].mean()),
            "fpr": float(pp[yy == 0].mean()),
            "ppv": float(yy[pp == 1].mean()),
        }
    return out


def chouldechova_fpr(base_rate, ppv, fnr):
    return base_rate / (1 - base_rate) * (1 - ppv) / ppv * (1 - fnr)
