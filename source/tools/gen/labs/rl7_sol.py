import numpy as np

def eps_greedy(q, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(q)))
    return int(rng.choice(np.flatnonzero(q == q.max())))

def dyna_q(step, start, nS, nA, episodes, n_plan, alpha, gamma, eps, rng, max_steps=5000):
    Q = np.zeros((nS, nA))
    model = {}
    lengths = []
    for _ in range(episodes):
        s = start
        for t in range(1, max_steps + 1):
            a = eps_greedy(Q[s], eps, rng)
            s2, r, done = step(s, a)
            Q[s, a] += alpha * (r + (0 if done else gamma * Q[s2].max()) - Q[s, a])
            model[(s, a)] = (s2, r, done)
            keys = list(model.keys())
            for _ in range(n_plan):
                ps, pa = keys[int(rng.integers(len(keys)))]
                ps2, pr, pd = model[(ps, pa)]
                Q[ps, pa] += alpha * (pr + (0 if pd else gamma * Q[ps2].max()) - Q[ps, pa])
            s = s2
            if done:
                break
        lengths.append(t)
    return Q, np.array(lengths)

def puct_score(Q, N, P, N_parent, c=1.5):
    return Q + c * P * np.sqrt(N_parent) / (1 + N)

def nim_moves(pile):
    return [k for k in (1, 2, 3) if k <= pile]

def mcts_nim(pile, n_sims, rng, c=1.4):
    N, W = {}, {}

    def rollout(p):
        player = 0
        while True:
            p -= int(rng.choice(nim_moves(p)))
            if p == 0:
                return 1.0 if player == 0 else 0.0
            player = 1 - player

    def simulate(p):
        if p == 0:
            return 0.0
        if p not in N:
            N[p] = np.zeros(3)
            W[p] = np.zeros(3)
            m = nim_moves(p)
            k = int(rng.choice(m))
            v = 1.0 if p - k == 0 else 1.0 - rollout(p - k)
            N[p][k - 1] += 1
            W[p][k - 1] += v
            return v
        m = nim_moves(p)
        n = N[p][:len(m)]
        if np.any(n == 0):
            k = int(np.flatnonzero(n == 0)[0]) + 1
        else:
            ucb = W[p][:len(m)] / n + c * np.sqrt(np.log(n.sum()) / n)
            k = int(np.argmax(ucb)) + 1
        v = 1.0 if p - k == 0 else 1.0 - simulate(p - k)
        N[p][k - 1] += 1
        W[p][k - 1] += v
        return v

    for _ in range(n_sims):
        simulate(pile)
    m = nim_moves(pile)
    return int(np.argmax(N[pile][:len(m)])) + 1
