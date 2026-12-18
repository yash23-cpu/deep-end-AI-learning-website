import numpy as np


def train_logreg(X, y, l2=1e-3, iters=500, lr=0.5):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / n + l2 * w)
        b -= lr * g.mean()
    return w, b


def probe_accuracy(w, b, X, y):
    return float(np.mean(((X @ w + b) > 0) == (y > 0.5)))


def fit_and_score(Xtr, ytr, Xte, yte, **kw):
    w, b = train_logreg(Xtr, ytr, **kw)
    return probe_accuracy(w, b, Xte, yte)


def selectivity(Xtr, ytr, ctr, Xte, yte, cte, **kw):
    return fit_and_score(Xtr, ytr, Xte, yte, **kw) - fit_and_score(Xtr, ctr, Xte, cte, **kw)


def mean_diff_direction(X, y):
    u = X[y == 1].mean(0) - X[y == 0].mean(0)
    return u / np.linalg.norm(u)


def erase(X, u):
    u = u / np.linalg.norm(u)
    return X - np.outer(X @ u, u)


def steer(X, u, alpha):
    return X + alpha * u / np.linalg.norm(u)
