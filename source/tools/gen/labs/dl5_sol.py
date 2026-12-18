import numpy as np

def dropout_forward(x, p, rng, train=True):
    if not train or p == 0:
        return x, np.ones_like(x)
    mask = (rng.random(x.shape) >= p) / (1 - p)
    return x * mask, mask

def dropout_backward(dout, mask):
    return dout * mask

def adam_l2_step(w, g, m, v, t, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
    g = g + wd * w
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    return w - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps), m, v

def adamw_step(w, g, m, v, t, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    return w - lr * ((m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps) + wd * w), m, v

def label_smoothing_ce(logits, y, eps):
    n, K = logits.shape
    T = np.full((n, K), eps / K)
    T[np.arange(n), y] += 1 - eps
    Z = logits - logits.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    return float(-(T * logP).sum() / n), (np.exp(logP) - T) / n

def early_stopping(val_losses, patience):
    best, best_i = np.inf, -1
    for i, l in enumerate(val_losses):
        if l < best:
            best, best_i = l, i
        elif i - best_i >= patience:
            return best_i, i
    return best_i, len(val_losses) - 1

def mixup(x, y, alpha, rng):
    lam = rng.beta(alpha, alpha)
    perm = rng.permutation(len(x))
    return lam * x + (1 - lam) * x[perm], lam * y + (1 - lam) * y[perm], lam, perm
