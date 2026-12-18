import itertools
import math
import numpy as np


def shapley_values(players, v):
    players = list(players)
    n = len(players)
    phi = {}
    for p in players:
        others = [q for q in players if q != p]
        tot = 0.0
        for k in range(n):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for S in itertools.combinations(others, k):
                S = frozenset(S)
                tot += w * (v(S | {p}) - v(S))
        phi[p] = tot
    return phi


def leave_one_out(players, v):
    full = frozenset(players)
    return {p: v(full) - v(full - {p}) for p in players}


def add_one_in(players, v):
    return {p: v(frozenset([p])) - v(frozenset()) for p in players}


def full_factorial(k):
    return np.array(list(itertools.product([-1, 1], repeat=k)), float)


def factorial_effects(D, y):
    D, y = np.asarray(D, float), np.asarray(y, float)
    k = D.shape[1]
    main = {j: float(y[D[:, j] > 0].mean() - y[D[:, j] < 0].mean()) for j in range(k)}
    inter = {}
    for i, j in itertools.combinations(range(k), 2):
        s = D[:, i] * D[:, j]
        inter[(i, j)] = float(y[s > 0].mean() - y[s < 0].mean())
    return main, inter


def effect_se(sigma, n_runs):
    return float(2 * sigma / math.sqrt(n_runs))
