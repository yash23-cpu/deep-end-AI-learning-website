import numpy as np

def gaussian_kl(mu, logvar):
    return 0.5 * np.sum(np.exp(logvar) + mu ** 2 - 1 - logvar, axis=-1)

def log_normal(x, mean, var):
    return -0.5 * np.sum(np.log(2 * np.pi * var) + (x - mean) ** 2 / var, axis=-1)

def log_marginal(x, W, b, s2):
    C = W @ W.T + s2 * np.eye(len(b))
    d = x - b
    _, logdet = np.linalg.slogdet(C)
    return float(-0.5 * (d @ np.linalg.solve(C, d) + logdet + len(b) * np.log(2 * np.pi)))

def exact_posterior(x, W, b, s2):
    k = W.shape[1]
    cov = np.linalg.inv(np.eye(k) + W.T @ W / s2)
    return cov @ W.T @ (x - b) / s2, cov

def elbo_analytic(x, W, b, s2, mu_q, logvar_q):
    var_q = np.exp(logvar_q)
    r = x - b - W @ mu_q
    rec = -0.5 * len(b) * np.log(2 * np.pi * s2) - (r @ r + np.sum((W ** 2) @ var_q)) / (2 * s2)
    return float(rec - gaussian_kl(mu_q, logvar_q))

def log_weights(x, W, b, s2, mu_q, logvar_q, n, rng):
    eps = rng.standard_normal((n, len(mu_q)))
    z = mu_q + np.exp(0.5 * logvar_q) * eps
    lp = log_normal(z, 0.0, 1.0) + log_normal(x, z @ W.T + b, s2)
    lq = log_normal(z, mu_q, np.exp(logvar_q))
    return lp - lq

def elbo_mc(x, W, b, s2, mu_q, logvar_q, n, rng):
    return float(np.mean(log_weights(x, W, b, s2, mu_q, logvar_q, n, rng)))

def iwae_bound(x, W, b, s2, mu_q, logvar_q, K, rng):
    lw = log_weights(x, W, b, s2, mu_q, logvar_q, K, rng)
    m = lw.max()
    return float(m + np.log(np.mean(np.exp(lw - m))))

def reparam_grad(f_prime, mu, n, rng):
    z = mu + rng.standard_normal(n)
    return f_prime(z)

def score_function_grad(f, mu, n, rng):
    z = mu + rng.standard_normal(n)
    return f(z) * (z - mu)
