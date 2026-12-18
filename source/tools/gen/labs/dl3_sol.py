import numpy as np

def momentum_step(x, g, v, lr, beta):
    v = beta * v + g
    return x - lr * v, v

def adam_step(x, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    mh = m / (1 - b1 ** t)
    vh = v / (1 - b2 ** t)
    return x - lr * mh / (np.sqrt(vh) + eps), m, v

def lr_schedule(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * peak * (1 + np.cos(np.pi * min(p, 1.0)))

def init_mlp(sizes, seed):
    rng = np.random.default_rng(seed)
    return [(rng.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)) for a, b in zip(sizes, sizes[1:])]

def mlp_loss_grad(params, X, y):
    hs = [X]
    h = X
    for i, (W, b) in enumerate(params):
        h = h @ W + b
        if i < len(params) - 1:
            h = np.maximum(h, 0)
        hs.append(h)
    Z = h - h.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    n = len(y)
    loss = -logP[np.arange(n), y].mean()
    d = np.exp(logP)
    d[np.arange(n), y] -= 1
    d /= n
    grads = [None] * len(params)
    for i in range(len(params) - 1, -1, -1):
        W, b = params[i]
        grads[i] = (hs[i].T @ d, d.sum(axis=0))
        if i > 0:
            d = (d @ W.T) * (hs[i] > 0)
    return float(loss), grads

def train(X, y, sizes, steps, peak_lr, warmup, seed):
    params = init_mlp(sizes, seed)
    ms = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
    vs = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
    losses = []
    for t in range(1, steps + 1):
        loss, grads = mlp_loss_grad(params, X, y)
        losses.append(loss)
        lr = lr_schedule(t - 1, steps, peak_lr, warmup)
        new = []
        for i, ((W, b), (gW, gb)) in enumerate(zip(params, grads)):
            W, mW, vW = adam_step(W, gW, ms[i][0], vs[i][0], t, lr)
            b, mb, vb = adam_step(b, gb, ms[i][1], vs[i][1], t, lr)
            new.append((W, b)); ms[i] = (mW, mb); vs[i] = (vW, vb)
        params = new
    return params, losses
