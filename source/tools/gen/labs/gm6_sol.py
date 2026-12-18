import numpy as np

def gmm_score(x, pi, mu, sigma):
    d2 = ((x[:, None, :] - mu[None]) ** 2).sum(-1)
    logits = np.log(pi)[None] - d2 / (2 * sigma ** 2)
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return (w @ mu - x) / sigma ** 2

def langevin(score, x, step, n_steps, rng):
    for _ in range(n_steps):
        x = x + step * score(x) + np.sqrt(2 * step) * rng.standard_normal(x.shape)
    return x

def dsm_loss(score, x0, sigma, rng):
    eps = rng.standard_normal(x0.shape)
    xn = x0 + sigma * eps
    return float(np.mean(np.sum((score(xn) + eps / sigma) ** 2, axis=1)))

def interpolate(x0, x1, t):
    return (1 - t) * x0 + t * x1

def optimal_velocity(x, t, data):
    d2 = ((x[:, None, :] - t * data[None]) ** 2).sum(-1)
    logits = -d2 / (2 * (1 - t) ** 2)
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return (w @ data - x) / (1 - t)

def euler_ode(v, x, n_steps):
    h = 1.0 / n_steps
    for k in range(n_steps):
        x = x + h * v(x, k * h)
    return x

def cfg(eps_uncond, eps_cond, w):
    return eps_uncond + w * (eps_cond - eps_uncond)
