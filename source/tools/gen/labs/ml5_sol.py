import numpy as np

def sq_dists(X, C):
    return np.maximum((X * X).sum(axis=1)[:, None] + (C * C).sum(axis=1)[None, :] - 2 * X @ C.T, 0)

def kmeans_pp_init(X, k, rng):
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d = sq_dists(X, np.array(C)).min(axis=1)
        C.append(X[rng.choice(len(X), p=d / d.sum())])
    return np.array(C)

def kmeans(X, k, seed, iters=100):
    rng = np.random.default_rng(seed)
    C = kmeans_pp_init(X, k, rng)
    hist = []
    for _ in range(iters):
        D = sq_dists(X, C)
        lab = D.argmin(axis=1)
        hist.append(float(D[np.arange(len(X)), lab].sum()))
        newC = np.array([X[lab == j].mean(axis=0) if np.any(lab == j) else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return C, lab, hist

def pca(X, k):
    mean = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    return Vt[:k], S[:k] ** 2 / (len(X) - 1), mean

def reconstruct(X, comps, mean):
    Z = (X - mean) @ comps.T
    return Z @ comps + mean
