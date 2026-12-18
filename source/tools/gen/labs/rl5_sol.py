import numpy as np

def softmax_policy(theta):
    z = theta - theta.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def exact_return(P, R, mu0, gamma, theta):
    pi = softmax_policy(theta)
    P_pi = np.einsum('sa,sat->st', pi, P)
    r_pi = (pi * R).sum(1)
    v = np.linalg.solve(np.eye(len(r_pi)) - gamma * P_pi, r_pi)
    return float(mu0 @ v)

def policy_gradient(P, R, mu0, gamma, theta):
    pi = softmax_policy(theta)
    S = len(mu0)
    P_pi = np.einsum('sa,sat->st', pi, P)
    r_pi = (pi * R).sum(1)
    v = np.linalg.solve(np.eye(S) - gamma * P_pi, r_pi)
    Q = R + gamma * P @ v
    d = np.linalg.solve((np.eye(S) - gamma * P_pi).T, mu0)
    return d[:, None] * pi * (Q - v[:, None])

def discounted_returns(rewards, gamma):
    G = np.zeros(len(rewards))
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        G[t] = acc
    return G

def gae(rewards, values, last_value, gamma, lam):
    T = len(rewards)
    v_next = np.append(values[1:], last_value)
    delta = rewards + gamma * v_next - values
    adv = np.zeros(T)
    acc = 0.0
    for t in range(T - 1, -1, -1):
        acc = delta[t] + gamma * lam * acc
        adv[t] = acc
    return adv

def reinforce_bandit_grads(theta, means, n, rng, baseline=0.0):
    pi = softmax_policy(theta)
    a = rng.choice(len(pi), size=n, p=pi)
    r = means[a] + rng.standard_normal(n)
    score = np.eye(len(pi))[a] - pi
    return (r - baseline)[:, None] * score
