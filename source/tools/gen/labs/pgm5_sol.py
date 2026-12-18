import numpy as np

def dirichlet_posterior_mean(counts, alpha):
    c = np.asarray(counts, float) + alpha
    return c / c.sum()

def gmm_loglik(x, w, mu, var):
    x = np.asarray(x, float)[:, None]
    logp = np.log(w) - 0.5 * np.log(2 * np.pi * var) - 0.5 * (x - mu) ** 2 / var
    m = logp.max(axis=1, keepdims=True)
    return float((m.squeeze(1) + np.log(np.exp(logp - m).sum(axis=1))).sum())

def em_gmm(x, k, iters=200, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    w = np.ones(k) / k
    mu = rng.choice(x, k, replace=False)
    var = np.full(k, x.var())
    hist = [gmm_loglik(x, w, mu, var)]
    for _ in range(iters):
        logp = np.log(w) - 0.5 * np.log(2 * np.pi * var) - 0.5 * (x[:, None] - mu) ** 2 / var
        logp -= logp.max(axis=1, keepdims=True)
        R = np.exp(logp); R /= R.sum(axis=1, keepdims=True)
        Nk = R.sum(axis=0)
        w = Nk / len(x)
        mu = (R * x[:, None]).sum(axis=0) / Nk
        var = np.maximum((R * (x[:, None] - mu) ** 2).sum(axis=0) / Nk, 1e-6)
        hist.append(gmm_loglik(x, w, mu, var))
    return w, mu, var, hist

def bic(loglik, n_params, n):
    return -2 * loglik + n_params * np.log(n)
