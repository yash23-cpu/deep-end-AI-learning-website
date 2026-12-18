import numpy as np


def kl_bernoulli(q, p):
    eps = 1e-12
    q = np.clip(q, eps, 1 - eps)
    p = np.clip(p, eps, 1 - eps)
    return float(q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p)))


def kl_inverse_upper(q, c):
    lo, hi = q, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if kl_bernoulli(q, mid) <= c:
            lo = mid
        else:
            hi = mid
    return lo


def pac_bayes_kl_bound(emp, kl_qp, n, delta):
    return kl_inverse_upper(emp, (kl_qp + np.log(2 * np.sqrt(n) / delta)) / n)


def mcallester_bound(emp, kl_qp, n, delta):
    return float(emp + np.sqrt((kl_qp + np.log(2 * np.sqrt(n) / delta)) / (2 * n)))


def kl_gauss_iso(mu_q, s_q, mu_p, s_p):
    mu_q, mu_p = np.asarray(mu_q, float), np.asarray(mu_p, float)
    d = mu_q.size
    return float(0.5 * (d * s_q ** 2 / s_p ** 2 + np.sum((mu_q - mu_p) ** 2) / s_p ** 2 - d + 2 * d * np.log(s_p / s_q)))


def occam_bound(log_h, n, delta):
    return float((log_h + np.log(1 / delta)) / n)


def stochastic_error(w, s, X, y, n_samples, rng):
    errs = []
    for _ in range(n_samples):
        wn = w + s * rng.standard_normal(w.shape)
        errs.append(np.mean(((X @ wn) > 0) != (y > 0.5)))
    return float(np.mean(errs))


def best_bound(w, X, y, s_grid, prior_s, delta, n_samples, rng):
    n = len(X)
    best = (1.0, None)
    for s in s_grid:
        emp = stochastic_error(w, s, X, y, n_samples, rng)
        kl = kl_gauss_iso(w, s, np.zeros_like(w), prior_s)
        b = pac_bayes_kl_bound(emp, kl, n, delta / len(s_grid))
        if b < best[0]:
            best = (b, s)
    return best
