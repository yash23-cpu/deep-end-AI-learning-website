import numpy as np

def train_flops(N, D):
    return 6.0 * N * D

def fit_power_law(x, y):
    A = np.c_[np.ones(len(x)), np.log(x)]
    c, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    return float(np.exp(c[0])), float(-c[1])

def fit_with_floor(x, y, E_grid):
    best = None
    for E in E_grid:
        r = y - E
        if np.any(r <= 0):
            continue
        a, b = fit_power_law(x, r)
        err = np.sum((np.log(E + a * x ** (-b)) - np.log(y)) ** 2)
        if best is None or err < best[0]:
            best = (err, float(E), a, b)
    return best[1:]

def chinchilla_optimal(C, A, B, alpha, beta):
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N = G * (C / 6) ** (beta / (alpha + beta))
    return float(N), float(C / (6 * N))

def gradient_noise_scale(grads):
    G = grads.mean(axis=0)
    tr = np.sum(grads.var(axis=0, ddof=1))
    return float(tr / (G @ G))
