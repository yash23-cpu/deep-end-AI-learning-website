import numpy as np


def sample_features(n, batch, sparsity, rng):
    x = rng.random((batch, n))
    return x * (rng.random((batch, n)) >= sparsity)


def forward(W, b, X):
    H = X @ W.T
    return np.maximum(H @ W + b, 0.0)


def loss_and_grads(W, b, X, importance):
    H = X @ W.T
    pre = H @ W + b
    Xh = np.maximum(pre, 0.0)
    B = len(X)
    R = Xh - X
    loss = np.sum(importance * R ** 2) / B
    G = 2 * importance * R / B * (pre > 0)
    gb = G.sum(0)
    gW = H.T @ G + (G @ W.T).T @ X
    return loss, gW, gb


def train_toy(n, m, sparsity, importance, steps, lr, rng, batch=1024):
    W = rng.normal(0, 1 / np.sqrt(m), (m, n))
    b = np.zeros(n)
    mW, vW, mb, vb = 0 * W, 0 * W, 0 * b, 0 * b
    for t in range(1, steps + 1):
        X = sample_features(n, batch, sparsity, rng)
        _, gW, gb = loss_and_grads(W, b, X, importance)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW ** 2
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb ** 2
        W -= lr * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def features_represented(W, thresh=0.5):
    return int(np.sum(np.linalg.norm(W, axis=0) > thresh))


def interference(W):
    norms = np.linalg.norm(W, axis=0)
    U = W / np.maximum(norms, 1e-12)
    G = U.T @ W
    np.fill_diagonal(G, 0.0)
    return np.sum(G ** 2, axis=1)
