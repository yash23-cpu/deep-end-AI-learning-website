import numpy as np


def select_by_proxy(true, noise):
    proxy = true + noise
    i = np.argmax(proxy, axis=-1)
    return np.take_along_axis(true, i[..., None], -1)[..., 0], np.take_along_axis(proxy, i[..., None], -1)[..., 0]


def regressional_slope(sigma_true, sigma_noise):
    return sigma_true ** 2 / (sigma_true ** 2 + sigma_noise ** 2)


def goodhart_curve(ns, noise_sampler, trials, rng):
    out = []
    for n in ns:
        true = rng.standard_normal((trials, n))
        noise = noise_sampler(rng, (trials, n))
        t, _ = select_by_proxy(true, noise)
        out.append(t.mean())
    return np.array(out)


def value_iteration(P, R, gamma, tol=1e-10):
    S, A, _ = P.shape
    V = np.zeros(S)
    while True:
        Q = R + gamma * P @ V
        Vn = Q.max(1)
        if np.max(np.abs(Vn - V)) < tol:
            return Vn, Q.argmax(1)
        V = Vn


def policy_return(P, R, policy, gamma, start, horizon):
    s, total = start, 0.0
    for t in range(horizon):
        a = policy[s]
        total += gamma ** t * R[s, a]
        s = int(np.argmax(P[s, a]))
    return total


def race_mdp(n=6, loop_state=2, goal_reward=10.0, loop_reward=1.0):
    S = n + 1
    P = np.zeros((S, 2, S))
    R_true = np.zeros((S, 2))
    R_proxy = np.zeros((S, 2))
    for s in range(n):
        P[s, 0, s + 1] = 1.0
        P[s, 1, s] = 1.0
        if s + 1 == n:
            R_true[s, 0] = goal_reward
            R_proxy[s, 0] = goal_reward
        if s == loop_state:
            R_proxy[s, 1] = loop_reward
    P[n, :, n] = 1.0
    return P, R_true, R_proxy
