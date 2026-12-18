import math
import numpy as np


def successive_halving(configs, loss_fn, min_budget, eta=3):
    alive = list(configs)
    budget, spent = min_budget, 0.0
    while True:
        losses = [loss_fn(c, budget) for c in alive]
        spent += budget * len(alive)
        if len(alive) == 1:
            return alive[0], spent
        order = np.argsort(losses, kind="stable")
        keep = max(1, len(alive) // eta)
        alive = [alive[i] for i in order[:keep]]
        budget *= eta


def rbf(A, B, ls, sf2):
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
    return sf2 * np.exp(-0.5 * d2 / ls ** 2)


def gp_posterior(Xtr, ytr, Xte, ls, sf2, noise):
    K = rbf(Xtr, Xtr, ls, sf2) + noise * np.eye(len(Xtr))
    Ks = rbf(Xte, Xtr, ls, sf2)
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, ytr))
    v = np.linalg.solve(L, Ks.T)
    mu = Ks @ alpha
    var = sf2 - np.sum(v ** 2, axis=0)
    return mu, np.maximum(var, 1e-12)


def _phi(z):
    return np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)


def _Phi(z):
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))


def expected_improvement(mu, sigma, best, xi=0.0):
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    imp = best - mu - xi
    z = imp / sigma
    return imp * _Phi(z) + sigma * _phi(z)


def bayes_opt(f, grid, n_init, n_iter, rng, ls, sf2, noise):
    grid = np.asarray(grid, float).reshape(-1, 1)
    idx = list(rng.choice(len(grid), n_init, replace=False))
    ys = [f(grid[i, 0]) for i in idx]
    for _ in range(n_iter):
        y = np.array(ys)
        m, s = y.mean(), y.std() + 1e-9
        mu, var = gp_posterior(grid[idx], (y - m) / s, grid, ls, sf2, noise)
        ei = expected_improvement(mu, np.sqrt(var), ((y - m) / s).min())
        ei[idx] = -1
        i = int(np.argmax(ei))
        idx.append(i)
        ys.append(f(grid[i, 0]))
    return grid[idx, 0], np.array(ys)
