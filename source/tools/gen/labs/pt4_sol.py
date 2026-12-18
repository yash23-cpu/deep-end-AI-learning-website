import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def log_softmax(z):
    m = z.max()
    return z - m - np.log(np.sum(np.exp(z - m)))

def dpo_loss(logp_c, logp_r, ref_c, ref_r, beta):
    m = beta * ((logp_c - ref_c) - (logp_r - ref_r))
    loss = float(np.mean(np.logaddexp(0, -m)))
    g = -beta * sigmoid(-m) / len(m)
    return loss, g, -g

def implicit_reward(logp, ref_logp, beta):
    return beta * (logp - ref_logp)

def expected_dpo_loss_grad(theta, logp_ref, pref, beta):
    lp = log_softmax(theta)
    h = lp - logp_ref
    K = len(theta)
    pi = np.exp(lp)
    loss, gh = 0.0, np.zeros(K)
    for i in range(K):
        for j in range(i + 1, K):
            m = beta * (h[i] - h[j])
            loss += pref[i, j] * np.logaddexp(0, -m) + (1 - pref[i, j]) * np.logaddexp(0, m)
            d = beta * (-pref[i, j] * sigmoid(-m) + (1 - pref[i, j]) * sigmoid(m))
            gh[i] += d
            gh[j] -= d
    return float(loss), gh - pi * gh.sum()

def dpo_tabular_fit(logp_ref, pref, beta, steps, lr):
    theta = logp_ref.copy()
    for _ in range(steps):
        theta = theta - lr * expected_dpo_loss_grad(theta, logp_ref, pref, beta)[1]
    return log_softmax(theta)
