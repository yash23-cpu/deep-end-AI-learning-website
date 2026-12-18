import numpy as np

def logsumexp(a, axis=-1):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(a - m), axis=axis))

def log_gaussian(X, mu, S):
    d = X.shape[1]
    L = np.linalg.cholesky(S)
    z = np.linalg.solve(L, (X - mu).T)
    return -0.5 * np.sum(z ** 2, axis=0) - np.sum(np.log(np.diag(L))) - 0.5 * d * np.log(2 * np.pi)

def gmm_logpdf(X, pi, mu, S):
    comp = np.stack([np.log(pi[k]) + log_gaussian(X, mu[k], S[k]) for k in range(len(pi))], axis=1)
    return logsumexp(comp, axis=1)

def gmm_em(X, K, iters, seed=0, reg=1e-6):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    mu = X[rng.choice(n, K, replace=False)].copy()
    S = np.array([np.cov(X.T) + reg * np.eye(d) for _ in range(K)])
    pi = np.full(K, 1.0 / K)
    hist = []
    for _ in range(iters):
        comp = np.stack([np.log(pi[k]) + log_gaussian(X, mu[k], S[k]) for k in range(K)], axis=1)
        ll = logsumexp(comp, axis=1)
        hist.append(float(ll.sum()))
        R = np.exp(comp - ll[:, None])
        Nk = R.sum(axis=0)
        pi = Nk / n
        mu = (R.T @ X) / Nk[:, None]
        for k in range(K):
            D = X - mu[k]
            S[k] = (R[:, k, None] * D).T @ D / Nk[k] + reg * np.eye(d)
    return pi, mu, S, hist

def bits_per_dim(nll_nats, D):
    return nll_nats / (D * np.log(2))

def dequantized_bpd(logp_unit, D):
    return (-logp_unit + D * np.log(256)) / (D * np.log(2))

def fit_forward_kl(xs, p):
    w = p / p.sum()
    m = np.sum(w * xs)
    return m, np.sqrt(np.sum(w * (xs - m) ** 2))

def reverse_kl(xs, p, m, s):
    dx = xs[1] - xs[0]
    q = np.exp(-0.5 * ((xs - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    ok = q > 1e-300
    return float(np.sum(q[ok] * (np.log(q[ok]) - np.log(np.maximum(p[ok], 1e-300)))) * dx)

def fit_reverse_kl(xs, p, means, sds):
    best = min((reverse_kl(xs, p, m, s), m, s) for m in means for s in sds)
    return best[1], best[2]
