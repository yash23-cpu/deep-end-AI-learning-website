import numpy as np


def make_data(D, n, p, rng):
    F = D.shape[0]
    active = rng.random((n, F)) < p
    coef = active * rng.uniform(0.5, 1.5, (n, F))
    return coef @ D


def topk_relu(pre, k):
    z = np.maximum(pre, 0.0)
    if k >= z.shape[1]:
        return z
    idx = np.argpartition(-z, k - 1, axis=1)[:, :k]
    out = np.zeros_like(z)
    np.put_along_axis(out, idx, np.take_along_axis(z, idx, 1), 1)
    return out


def init_sae(d, n_latents, rng):
    W_dec = rng.normal(size=(n_latents, d))
    W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True)
    return {"W_enc": W_dec.T.copy(), "b_enc": np.zeros(n_latents), "W_dec": W_dec, "b_dec": np.zeros(d)}


def sae_forward(P, X, k):
    pre = (X - P["b_dec"]) @ P["W_enc"] + P["b_enc"]
    Z = topk_relu(pre, k)
    return Z, Z @ P["W_dec"] + P["b_dec"]


def sae_loss_grads(P, X, k):
    Z, Xh = sae_forward(P, X, k)
    B = len(X)
    R = Xh - X
    loss = np.sum(R ** 2) / B
    dXh = 2 * R / B
    g = {"W_dec": Z.T @ dXh, "b_dec": dXh.sum(0)}
    dZ = dXh @ P["W_dec"].T * (Z > 0)
    g["W_enc"] = (X - P["b_dec"]).T @ dZ
    g["b_enc"] = dZ.sum(0)
    g["b_dec"] = g["b_dec"] - (dZ @ P["W_enc"].T).sum(0)
    return loss, g


def train_sae(X, n_latents, k, steps, lr, rng, batch=256):
    P = init_sae(X.shape[1], n_latents, rng)
    P["b_dec"] = X.mean(0)
    M = {key: 0 * v for key, v in P.items()}
    V = {key: 0 * v for key, v in P.items()}
    for t in range(1, steps + 1):
        idx = rng.integers(0, len(X), batch)
        _, g = sae_loss_grads(P, X[idx], k)
        for key in P:
            M[key] = 0.9 * M[key] + 0.1 * g[key]
            V[key] = 0.999 * V[key] + 0.001 * g[key] ** 2
            P[key] = P[key] - lr * (M[key] / (1 - 0.9 ** t)) / (np.sqrt(V[key] / (1 - 0.999 ** t)) + 1e-8)
        P["W_dec"] /= np.linalg.norm(P["W_dec"], axis=1, keepdims=True)
    return P


def fraction_variance_unexplained(P, X, k):
    _, Xh = sae_forward(P, X, k)
    return np.sum((X - Xh) ** 2) / np.sum((X - X.mean(0)) ** 2)


def dead_fraction(P, X, k):
    Z, _ = sae_forward(P, X, k)
    return float(np.mean(Z.max(0) == 0))


def mean_max_cosine(D_true, W_dec):
    A = D_true / np.linalg.norm(D_true, axis=1, keepdims=True)
    B = W_dec / np.linalg.norm(W_dec, axis=1, keepdims=True)
    return float(np.mean(np.max(A @ B.T, axis=1)))
