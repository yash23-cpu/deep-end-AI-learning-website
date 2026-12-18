import numpy as np

def kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    if np.any(q[m] == 0):
        return float("inf")
    return float((p[m] * np.log2(p[m] / q[m])).sum())

def cross_entropy(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    if np.any(q[m] == 0):
        return float("inf")
    return float(-(p[m] * np.log2(q[m])).sum())

def bigram_ppl(train, test, k):
    vocab = sorted(set(train) | set(test))
    ix = {c: i for i, c in enumerate(vocab)}
    V = len(vocab)
    C = np.full((V, V), float(k))
    for a, b in zip(train, train[1:]):
        C[ix[a], ix[b]] += 1
    P = C / C.sum(axis=1, keepdims=True)
    lp = [np.log2(P[ix[a], ix[b]]) for a, b in zip(test, test[1:])]
    return float(2 ** (-np.mean(lp)))

def fit_gaussian(x, p, direction):
    best = None
    for mu in np.linspace(-4, 4, 161):
        for s in np.linspace(0.2, 4, 77):
            q = np.exp(-0.5 * ((x - mu) / s) ** 2)
            q /= q.sum()
            d = kl(p, q) if direction == "forward" else kl(q, p)
            if best is None or d < best[0]:
                best = (d, mu, s)
    return float(best[1]), float(best[2])
