import numpy as np


def _angles(X, Y):
    nx = np.linalg.norm(X, axis=1)[:, None]
    ny = np.linalg.norm(Y, axis=1)[None, :]
    c = np.clip((X @ Y.T) / (nx * ny), -1.0, 1.0)
    return nx, ny, np.arccos(c)


def relu_nngp(X, Y):
    nx, ny, th = _angles(X, Y)
    return nx * ny * (np.sin(th) + (np.pi - th) * np.cos(th)) / (2 * np.pi)


def relu_step_kernel(X, Y):
    _, _, th = _angles(X, Y)
    return (np.pi - th) / (2 * np.pi)


def ntk_two_layer(X, Y):
    return relu_nngp(X, Y) + (X @ Y.T) * relu_step_kernel(X, Y)


def init_net(m, d, rng):
    return rng.standard_normal((m, d)), rng.standard_normal(m)


def forward(W, a, X):
    return np.maximum(X @ W.T, 0) @ a / np.sqrt(len(a))


def jacobian(W, a, X):
    m = len(a)
    H = X @ W.T
    Ja = np.maximum(H, 0) / np.sqrt(m)
    JW = ((H > 0) * a[None, :])[:, :, None] * X[:, None, :] / np.sqrt(m)
    return np.concatenate([Ja, JW.reshape(len(X), -1)], axis=1)


def empirical_ntk(W, a, X, Y):
    return jacobian(W, a, X) @ jacobian(W, a, Y).T


def random_features_kernel(W, X, Y):
    return np.maximum(X @ W.T, 0) @ np.maximum(Y @ W.T, 0).T / len(W)


def train_gd(W, a, X, y, lr, steps):
    W, a = W.copy(), a.copy()
    m = len(a)
    for _ in range(steps):
        H = X @ W.T
        r = np.maximum(H, 0) @ a / np.sqrt(m) - y
        ga = np.maximum(H, 0).T @ r / np.sqrt(m)
        gW = ((r[:, None] * (H > 0)) * a[None, :] / np.sqrt(m)).T @ X
        a -= lr * ga
        W -= lr * gW
    return W, a


def linearized_predict(K, Kx, f0, f0x, y, lr, steps):
    lam, U = np.linalg.eigh(K)
    r0 = U.T @ (y - f0)
    coef = (1 - (1 - lr * lam) ** steps) / lam
    return f0x + Kx @ (U @ (coef * r0))


def relative_change(W0, W1):
    return float(np.linalg.norm(W1 - W0) / np.linalg.norm(W0))
