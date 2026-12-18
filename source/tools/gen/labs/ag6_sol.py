import math
import numpy as np


def pass_hat_k(n, c, k):
    return math.comb(c, k) / math.comb(n, k)


def compound_success(p, n_steps):
    return p ** n_steps


def with_retries(p, n_steps, retries):
    return (1 - (1 - p) ** (retries + 1)) ** n_steps


def fit_logistic(x, y, iters=50):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    X = np.stack([np.ones_like(x), x], 1)
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (y - p)
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2)
        w = w + np.linalg.solve(H, g)
    return w[0], w[1]


def time_horizon(a, b, p=0.5):
    return 2.0 ** ((np.log(p / (1 - p)) - a) / b)


def doubling_time_months(years, horizons):
    slope = np.polyfit(np.asarray(years, float), np.log2(horizons), 1)[0]
    return 12.0 / slope


def pareto_front(costs, scores):
    order = sorted(range(len(costs)), key=lambda i: (costs[i], -scores[i]))
    front, best = [], -np.inf
    for i in order:
        if scores[i] > best:
            front.append(i)
            best = scores[i]
    return front
