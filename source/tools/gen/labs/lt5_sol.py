import numpy as np


def gd_quadratic(A, x0, lr, steps):
    x = np.array(x0, float)
    for _ in range(steps):
        x = x - lr * A @ x
    return x


def critical_lr(A):
    return float(2 / np.max(np.linalg.eigvalsh(A)))


def heavy_ball(A, x0, lr, beta, steps):
    x = np.array(x0, float)
    prev = x.copy()
    for _ in range(steps):
        x, prev = x - lr * A @ x + beta * (x - prev), x
    return x


def heavy_ball_params(L, mu):
    lr = 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2
    k = np.sqrt(L / mu)
    return float(lr), float(((k - 1) / (k + 1)) ** 2)


def f_pl(x):
    return x ** 2 + 3 * np.sin(x) ** 2


def g_pl(x):
    return 2 * x + 3 * np.sin(2 * x)


def pl_constant(f, g, xs, fstar=0.0):
    xs = np.asarray(xs, float)
    gap = f(xs) - fstar
    keep = gap > 1e-12
    return float(np.min(0.5 * g(xs[keep]) ** 2 / gap[keep]))


def gd_1d(g, x0, lr, steps):
    x = float(x0)
    for _ in range(steps):
        x -= lr * g(x)
    return x


def hvp(grad, w, v, eps=1e-5):
    return (grad(w + eps * v) - grad(w - eps * v)) / (2 * eps)


def top_eigenvalue(grad, w, iters, rng):
    v = rng.standard_normal(len(w))
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        hv = hvp(grad, w, v)
        lam = float(v @ hv)
        v = hv / np.linalg.norm(hv)
    return lam
