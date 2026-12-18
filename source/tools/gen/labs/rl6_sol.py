import numpy as np

def ppo_clip_objective(logp_new, logp_old, adv, eps=0.2):
    r = np.exp(logp_new - logp_old)
    return float(np.mean(np.minimum(r * adv, np.clip(r, 1 - eps, 1 + eps) * adv)))

def ppo_clip_grad(logp_new, logp_old, adv, eps=0.2):
    r = np.exp(logp_new - logp_old)
    unclipped = r * adv <= np.clip(r, 1 - eps, 1 + eps) * adv
    active = unclipped | ((r >= 1 - eps) & (r <= 1 + eps))
    return np.where(active, r * adv, 0.0) / len(adv)

def kl_estimators(logp, logq):
    logr = logp - logq
    r = np.exp(logr)
    return -logr, 0.5 * logr ** 2, (r - 1) - logr

def kl_categorical(p, q):
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def fisher_softmax(pi):
    return np.diag(pi) - np.outer(pi, pi)

def natural_gradient(pi, grad):
    return np.linalg.pinv(fisher_softmax(pi)) @ grad

def backtracking_step(f, kl, x, direction, max_kl, shrink=0.5, max_iter=20):
    f0, step = f(x), 1.0
    for _ in range(max_iter):
        cand = x + step * direction
        if kl(x, cand) <= max_kl and f(cand) > f0:
            return cand, step
        step *= shrink
    return x, 0.0
