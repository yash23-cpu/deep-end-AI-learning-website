import numpy as np


def lsh_signatures(X, planes):
    return (np.asarray(X) @ np.asarray(planes).T > 0).astype(np.int8)


def lsh_collision_prob(theta):
    return 1.0 - theta / np.pi


def kmeans(X, k, iters, rng):
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        a = d.argmin(1)
        for j in range(k):
            if np.any(a == j):
                C[j] = X[a == j].mean(0)
    d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
    return C, d.argmin(1)


def ivf_build(X, k, rng, iters=20):
    C, a = kmeans(X, k, iters, rng)
    lists = [np.flatnonzero(a == j) for j in range(k)]
    return C, lists


def ivf_search(q, X, centroids, lists, nprobe, topk):
    order = np.argsort(((centroids - q) ** 2).sum(1))[:nprobe]
    cand = np.concatenate([lists[j] for j in order])
    d = ((X[cand] - q) ** 2).sum(1)
    best = np.argsort(d, kind="stable")[:topk]
    return cand[best], len(cand)


def pq_train(X, m, ksub, rng, iters=20):
    d = X.shape[1] // m
    return [kmeans(X[:, i * d:(i + 1) * d], ksub, iters, rng)[0] for i in range(m)]


def pq_encode(X, codebooks):
    m = len(codebooks)
    d = X.shape[1] // m
    codes = np.zeros((len(X), m), dtype=np.int64)
    for i, cb in enumerate(codebooks):
        sub = X[:, i * d:(i + 1) * d]
        codes[:, i] = ((sub[:, None, :] - cb[None]) ** 2).sum(-1).argmin(1)
    return codes


def pq_adc(q, codes, codebooks):
    m = len(codebooks)
    d = len(q) // m
    tables = [((cb - q[i * d:(i + 1) * d]) ** 2).sum(1) for i, cb in enumerate(codebooks)]
    return sum(tables[i][codes[:, i]] for i in range(m))


def info_nce(Q, P, tau):
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    S = Q @ P.T / tau
    S = S - S.max(1, keepdims=True)
    logp = S - np.log(np.exp(S).sum(1, keepdims=True))
    loss = -np.mean(np.diag(logp))
    acc = np.mean(logp.argmax(1) == np.arange(len(Q)))
    return loss, acc
