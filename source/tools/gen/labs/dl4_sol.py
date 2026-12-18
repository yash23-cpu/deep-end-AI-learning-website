import numpy as np

def activation_stds(depth, width, init, act, seed, n=500):
    rng = np.random.default_rng(seed)
    std = {"naive": 0.01, "xavier": np.sqrt(1 / width), "he": np.sqrt(2 / width)}[init]
    f = np.tanh if act == "tanh" else (lambda z: np.maximum(z, 0))
    h = rng.normal(size=(n, width))
    out = []
    for _ in range(depth):
        h = f(h @ rng.normal(0, std, (width, width)))
        out.append(float(h.std()))
    return out

def batchnorm_forward(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=0)
    var = x.var(axis=0)
    inv = 1 / np.sqrt(var + eps)
    xh = (x - mu) * inv
    return gamma * xh + beta, (xh, inv, gamma)

def batchnorm_backward(dout, cache):
    xh, inv, gamma = cache
    n = len(dout)
    dxh = dout * gamma
    dx = inv / n * (n * dxh - dxh.sum(axis=0) - xh * (dxh * xh).sum(axis=0))
    return dx, (dout * xh).sum(axis=0), dout.sum(axis=0)

def layernorm_forward(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta

def input_gradients(depth, residual, seed, width=64, n=128):
    rng = np.random.default_rng(seed)
    x = np.linspace(-2, 2, n)[:, None]
    Win = rng.normal(0, 1, (1, width)); b0 = rng.normal(0, 1, width)
    Ws = [rng.normal(0, np.sqrt(2 / width), (width, width)) for _ in range(depth)]
    bs = [rng.normal(0, 0.3, width) for _ in range(depth)]
    wout = rng.normal(0, np.sqrt(1 / width), (width, 1))
    a = 1 / np.sqrt(depth)
    h = x @ Win + b0
    masks = []
    for W, b in zip(Ws, bs):
        if residual:
            masks.append(h > 0)
            h = h + a * (np.maximum(h, 0) @ W + b)
        else:
            z = h @ W + b
            masks.append(z > 0)
            h = np.maximum(z, 0)
    g = np.ones((n, 1)) @ wout.T
    for W, m in zip(reversed(Ws), reversed(masks)):
        if residual:
            g = g + a * ((g @ W.T) * m)
        else:
            g = (g * m) @ W.T
    return (g @ Win.T)[:, 0]

def neighbour_correlation(g):
    return float(np.corrcoef(g[:-1], g[1:])[0, 1])
