import numpy as np

def fgsm(x, grad, eps, lo=0.0, hi=1.0):
    return np.clip(x + eps * np.sign(grad), lo, hi)

def pgd(x, loss_grad, eps, alpha, steps, rng, lo=0.0, hi=1.0):
    xa = np.clip(x + rng.uniform(-eps, eps, x.shape), lo, hi)
    for _ in range(steps):
        xa = xa + alpha * np.sign(loss_grad(xa))
        xa = np.clip(np.clip(xa, x - eps, x + eps), lo, hi)
    return xa

def linf_flip_distance(w, b, x):
    return float(abs(w @ x + b) / np.sum(np.abs(w)))

def integrated_gradients(grad_f, x, baseline, steps=50):
    alphas = (np.arange(steps) + 0.5) / steps
    g = np.mean([grad_f(baseline + a * (x - baseline)) for a in alphas], axis=0)
    return (x - baseline) * g

def occlusion_map(f, x, patch, fill=0.0):
    H, W = x.shape
    base = f(x)
    out = np.zeros((H // patch, W // patch))
    for i in range(H // patch):
        for j in range(W // patch):
            z = x.copy()
            z[i * patch:(i + 1) * patch, j * patch:(j + 1) * patch] = fill
            out[i, j] = base - f(z)
    return out
