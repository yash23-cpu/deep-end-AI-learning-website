import re
import zlib
import numpy as np


def grad_check(f, grad, x, eps=1e-5):
    x = np.array(x, float)
    g = grad(x)
    num = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e.flat[i] = eps
        num.flat[i] = (f(x + e) - f(x - e)) / (2 * eps)
    return float(np.max(np.abs(num - g) / np.maximum(1e-8, np.abs(num) + np.abs(g))))


def mlp_init(sizes, rng):
    return [(rng.standard_normal((a, b)) / np.sqrt(a), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]


def mlp_loss_grad(params, X, y):
    hs = [X]
    for W, b in params[:-1]:
        hs.append(np.tanh(hs[-1] @ W + b))
    W, b = params[-1]
    z = hs[-1] @ W + b
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    n = len(X)
    loss = float(-np.mean(np.log(p[np.arange(n), y] + 1e-300)))
    d = p.copy()
    d[np.arange(n), y] -= 1
    d /= n
    grads = []
    for li in range(len(params) - 1, -1, -1):
        W, b = params[li]
        grads.append((hs[li].T @ d, d.sum(0)))
        if li > 0:
            d = (d @ W.T) * (1 - hs[li] ** 2)
    return loss, grads[::-1]


def train_tiny(params, X, y, lr, steps):
    params = [(W.copy(), b.copy()) for W, b in params]
    losses = []
    for _ in range(steps):
        loss, grads = mlp_loss_grad(params, X, y)
        losses.append(loss)
        params = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(params, grads)]
    return params, losses


def lr_range_test(params, X, y, lrs, steps):
    out = []
    for lr in lrs:
        _, losses = train_tiny(params, X, y, lr, steps)
        last = losses[-1]
        out.append(last if np.isfinite(last) else np.inf)
    return out


def normalize(text):
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return " ".join(text.split())


def find_exact_leaks(train, test):
    seen = {normalize(t) for t in train}
    return [i for i, t in enumerate(test) if normalize(t) in seen]


def minhash(tokens, num_perm=128, seed=0):
    rng = np.random.default_rng(seed)
    P = (1 << 61) - 1
    a = rng.integers(1, P, num_perm, dtype=np.int64).astype(object)
    b = rng.integers(0, P, num_perm, dtype=np.int64).astype(object)
    hs = [zlib.crc32(t.encode()) for t in set(tokens)]
    return np.array([min((int(ai) * h + int(bi)) % P for h in hs) for ai, bi in zip(a, b)], dtype=object)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def jaccard_estimate(s1, s2):
    return float(np.mean(s1 == s2))


def shingles(text, k=3):
    w = normalize(text).split()
    return [" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))]
