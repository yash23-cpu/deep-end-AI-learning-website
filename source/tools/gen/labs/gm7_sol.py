import numpy as np

def sqrtm_psd(A):
    w, V = np.linalg.eigh((A + A.T) / 2)
    return (V * np.sqrt(np.maximum(w, 0))) @ V.T

def frechet_distance(mu1, S1, mu2, S2):
    r = sqrtm_psd(S1)
    cross = np.trace(sqrtm_psd(r @ S2 @ r))
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(S1) + np.trace(S2) - 2 * cross)

def fid_from_features(F1, F2):
    return frechet_distance(F1.mean(0), np.cov(F1, rowvar=False), F2.mean(0), np.cov(F2, rowvar=False))

def inception_score(probs, eps=1e-12):
    py = probs.mean(axis=0)
    kl = np.sum(probs * (np.log(probs + eps) - np.log(py + eps)), axis=1)
    return float(np.exp(kl.mean()))

def pairwise_dist(A, B):
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
    return np.sqrt(np.maximum(d2, 0))

def knn_radii(X, k):
    D = pairwise_dist(X, X)
    return np.sort(D, axis=1)[:, k]

def coverage_fraction(queries, ref, k):
    r = knn_radii(ref, k)
    return float(np.mean((pairwise_dist(queries, ref) <= r[None]).any(axis=1)))

def precision_recall(real, fake, k=3):
    return coverage_fraction(fake, real, k), coverage_fraction(real, fake, k)

def copy_fraction(fake, train, ratio=1 / 3):
    D = np.sort(pairwise_dist(fake, train), axis=1)
    return float(np.mean(D[:, 0] < ratio * D[:, 1]))
