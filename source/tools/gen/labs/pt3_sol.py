import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def kl(p, q):
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))

def kl_reg_objective(pi, pi_ref, r, beta):
    return float(pi @ r - beta * kl(pi, pi_ref))

def optimal_policy(pi_ref, r, beta):
    return softmax(np.log(pi_ref) + r / beta)

def optimal_value(pi_ref, r, beta):
    z = np.log(pi_ref) + r / beta
    m = z.max()
    return float(beta * (m + np.log(np.sum(np.exp(z - m)))))

def kl_reg_grad(theta, pi_ref, r, beta):
    pi = softmax(theta)
    adv = r - beta * (np.log(pi) - np.log(pi_ref))
    return pi * (adv - pi @ adv)

def shaped_token_rewards(logp, logp_ref, final_reward, beta):
    rw = -beta * (np.asarray(logp) - np.asarray(logp_ref))
    rw[-1] += final_reward
    return rw
