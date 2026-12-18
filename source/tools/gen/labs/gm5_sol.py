import numpy as np

def linear_betas(T, b1=1e-4, b2=0.02):
    return np.linspace(b1, b2, T)

def cosine_alpha_bar(T, s=0.008):
    t = np.arange(T + 1) / T
    f = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    return f[1:] / f[0]

def betas_from_alpha_bar(abar, max_beta=0.999):
    prev = np.concatenate([[1.0], abar[:-1]])
    return np.minimum(1 - abar / prev, max_beta)

def q_sample(x0, t, abar, eps):
    return np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * eps

def posterior_mean_var(x0, xt, t, betas):
    abar = np.cumprod(1 - betas)
    ab_prev = abar[t - 1] if t > 0 else 1.0
    c0 = np.sqrt(ab_prev) * betas[t] / (1 - abar[t])
    ct = np.sqrt(1 - betas[t]) * (1 - ab_prev) / (1 - abar[t])
    return c0 * x0 + ct * xt, (1 - ab_prev) / (1 - abar[t]) * betas[t]

def optimal_denoiser(xt, t, abar, data):
    d2 = ((xt[:, None, :] - np.sqrt(abar[t]) * data[None]) ** 2).sum(-1)
    logits = -d2 / (2 * (1 - abar[t]))
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    x0 = w @ data
    eps = (xt - np.sqrt(abar[t]) * x0) / np.sqrt(1 - abar[t])
    return x0, eps

def ddpm_sample(n, dim, betas, denoise, rng):
    abar = np.cumprod(1 - betas)
    x = rng.standard_normal((n, dim))
    for t in range(len(betas) - 1, -1, -1):
        x0, _ = denoise(x, t, abar)
        mean, var = posterior_mean_var(x0, x, t, betas)
        x = mean + (np.sqrt(var) * rng.standard_normal(x.shape) if t > 0 else 0.0)
    return x

def ddim_sample(xT, abar, denoise, steps):
    ts = np.linspace(len(abar) - 1, 0, steps).round().astype(int)
    x = xT
    for i, t in enumerate(ts):
        x0, eps = denoise(x, t, abar)
        if i == len(ts) - 1:
            return x0
        s = ts[i + 1]
        x = np.sqrt(abar[s]) * x0 + np.sqrt(1 - abar[s]) * eps
    return x
