import numpy as np

def mc_prediction(episodes, n_states, gamma):
    total = np.zeros(n_states)
    count = np.zeros(n_states)
    for ep in episodes:
        G = 0.0
        first = {}
        for i, (s, r) in enumerate(ep):
            first.setdefault(s, i)
        for i in range(len(ep) - 1, -1, -1):
            s, r = ep[i]
            G = r + gamma * G
            if first[s] == i:
                total[s] += G
                count[s] += 1
    return np.where(count > 0, total / np.maximum(count, 1), 0.0)

def td0_prediction(episodes, n_states, alpha, gamma):
    V = np.zeros(n_states)
    for ep in episodes:
        for s, r, s2, done in ep:
            target = r + (0.0 if done else gamma * V[s2])
            V[s] += alpha * (target - V[s])
    return V

def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))

def sarsa(step, start, nS, nA, episodes, alpha, gamma, eps, rng, max_steps=1000):
    Q = np.zeros((nS, nA))
    returns = []
    for _ in range(episodes):
        s, G = start, 0.0
        a = eps_greedy(Q, s, eps, rng)
        for _ in range(max_steps):
            s2, r, done = step(s, a)
            G += r
            if done:
                Q[s, a] += alpha * (r - Q[s, a])
                break
            a2 = eps_greedy(Q, s2, eps, rng)
            Q[s, a] += alpha * (r + gamma * Q[s2, a2] - Q[s, a])
            s, a = s2, a2
        returns.append(G)
    return Q, np.array(returns)

def q_learning(step, start, nS, nA, episodes, alpha, gamma, eps, rng, max_steps=1000):
    Q = np.zeros((nS, nA))
    returns = []
    for _ in range(episodes):
        s, G = start, 0.0
        for _ in range(max_steps):
            a = eps_greedy(Q, s, eps, rng)
            s2, r, done = step(s, a)
            G += r
            target = r if done else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
            if done:
                break
        returns.append(G)
    return Q, np.array(returns)

def greedy_rollout(step, start, Q, max_steps=200):
    s, G, path = start, 0.0, [start]
    for _ in range(max_steps):
        s, r, done = step(s, int(Q[s].argmax()))
        G += r
        path.append(s)
        if done:
            break
    return G, path
