import numpy as np

CHINCHILLA = dict(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)

def chinchilla_loss(N, D, E, A, B, alpha, beta):
    return E + A / N ** alpha + B / D ** beta

def compute_optimal(C, E, A, B, alpha, beta):
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N = G * (C / 6) ** (beta / (alpha + beta))
    return N, C / (6 * N)

def fit_power_law(x, y):
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return np.exp(intercept), -slope

def fit_with_floor(x, y, floors):
    best = None
    for E in floors:
        if np.any(y - E <= 0):
            continue
        a, b = fit_power_law(x, y - E)
        err = np.sum((np.log(y - E) - np.log(a * x ** -b)) ** 2)
        if best is None or err < best[0]:
            best = (err, E, a, b)
    return best[1], best[2], best[3]

def tokens_for_loss(target, N, E, A, B, alpha, beta):
    gap = target - E - A / N ** alpha
    if gap <= 0:
        return np.inf
    return (B / gap) ** (1 / beta)

def min_cost_for_loss(target, inference_tokens, Ns, E, A, B, alpha, beta):
    best = None
    for N in Ns:
        D = tokens_for_loss(target, N, E, A, B, alpha, beta)
        cost = 6 * N * D + 2 * N * inference_tokens
        if best is None or cost < best[2]:
            best = (N, D, cost)
    return best
