import numpy as np


def gd_least_squares(X, y, lr, steps, w0=None):
    w = np.zeros(X.shape[1]) if w0 is None else np.array(w0, float)
    n = len(X)
    for _ in range(steps):
        w -= lr * X.T @ (X @ w - y) / n
    return w


def min_norm_solution(X, y):
    return np.linalg.pinv(X) @ y


def logistic_gd(X, y, lr, steps):
    w = np.zeros(X.shape[1])
    n = len(X)
    for _ in range(steps):
        z = y * (X @ w)
        g = -(X * (y * np.exp(-np.logaddexp(0, z)))[:, None]).sum(0) / n
        w -= lr * g
    return w


def margin(w, X, y):
    return float(np.min(y * (X @ w)) / np.linalg.norm(w))


def max_margin_2d(X, y, grid=200000):
    th = np.linspace(0, 2 * np.pi, grid, endpoint=False)
    U = np.stack([np.cos(th), np.sin(th)], 1)
    m = np.min((y[:, None] * X) @ U.T, axis=0)
    return U[np.argmax(m)]


def ridgeless_risk(gamma, r2, sigma2):
    if gamma < 1:
        return sigma2 * gamma / (1 - gamma)
    return r2 * (1 - 1 / gamma) + sigma2 / (gamma - 1)


def simulate_ridgeless(n, d, r2, sigma2, trials, rng):
    out = []
    for _ in range(trials):
        w = rng.standard_normal(d)
        w *= np.sqrt(r2) / np.linalg.norm(w)
        X = rng.standard_normal((n, d))
        y = X @ w + np.sqrt(sigma2) * rng.standard_normal(n)
        out.append(np.sum((np.linalg.pinv(X) @ y - w) ** 2))
    return float(np.mean(out))
