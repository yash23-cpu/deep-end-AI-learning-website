import math
import numpy as np


def logit_grad_x(w, b, x, y):
    p = 1 / (1 + np.exp(-(x @ w + b)))
    return np.outer(p - y, w) if np.ndim(x) == 2 else (p - y) * w


def fgsm(x, grad, eps):
    return x + eps * np.sign(grad)


def pgd_linf(w, b, x, y, eps, alpha, steps):
    xa = x.copy()
    for _ in range(steps):
        xa = xa + alpha * np.sign(logit_grad_x(w, b, xa, y))
        xa = np.clip(xa, x - eps, x + eps)
    return xa


def robust_accuracy_linear(w, b, X, y, eps):
    s = 2 * y - 1
    return float(np.mean(s * (X @ w + b) - eps * np.abs(w).sum() > 0))


def adv_train_linear(X, y, eps, iters=500, lr=0.5, l2=1e-3):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    s = 2 * y - 1
    for _ in range(iters):
        m = s * (X @ w + b) - eps * np.abs(w).sum()
        g = -1 / (1 + np.exp(m))
        gw = (X * (g * s)[:, None]).mean(0) - eps * g.mean() * np.sign(w) + l2 * w
        gb = (g * s).mean()
        w -= lr * gw
        b -= lr * gb
    return w, b


def norm_ppf(p):
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.5 * math.erfc(-mid / math.sqrt(2)) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def smoothing_radius(p_a, sigma):
    return sigma * norm_ppf(p_a) if p_a > 0.5 else 0.0


def smoothed_predict(f, x, sigma, n, rng):
    votes = np.bincount([f(x + sigma * rng.standard_normal(x.shape)) for _ in range(n)])
    return int(np.argmax(votes)), votes.max() / n


def greedy_coordinate_attack(score, tokens, vocab, iters):
    toks = list(tokens)
    best = score(toks)
    for _ in range(iters):
        improved = False
        for i in range(len(toks)):
            for v in vocab:
                if v == toks[i]:
                    continue
                cand = toks[:i] + [v] + toks[i + 1:]
                s = score(cand)
                if s > best:
                    best, toks, improved = s, cand, True
        if not improved:
            break
    return toks, best
