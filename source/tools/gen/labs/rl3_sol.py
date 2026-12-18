import numpy as np

def pull(means, a, rng):
    return float(rng.random() < means[a])

def eps_greedy_bandit(means, T, eps, rng):
    K = len(means)
    n, s = np.zeros(K), np.zeros(K)
    pulls = np.zeros(T, int)
    for t in range(T):
        if rng.random() < eps or t < K:
            a = t if t < K else int(rng.integers(K))
        else:
            a = int(np.argmax(s / n))
        r = pull(means, a, rng)
        n[a] += 1
        s[a] += r
        pulls[t] = a
    return pulls

def ucb_index(sums, counts, t, c=2.0):
    return sums / counts + np.sqrt(c * np.log(t) / counts)

def ucb1(means, T, rng):
    K = len(means)
    n, s = np.zeros(K), np.zeros(K)
    pulls = np.zeros(T, int)
    for t in range(T):
        a = t if t < K else int(np.argmax(ucb_index(s, n, t + 1)))
        r = pull(means, a, rng)
        n[a] += 1
        s[a] += r
        pulls[t] = a
    return pulls

def thompson(means, T, rng):
    K = len(means)
    alpha, beta = np.ones(K), np.ones(K)
    pulls = np.zeros(T, int)
    for t in range(T):
        a = int(np.argmax(rng.beta(alpha, beta)))
        r = pull(means, a, rng)
        alpha[a] += r
        beta[a] += 1 - r
        pulls[t] = a
    return pulls

def regret(means, pulls):
    gaps = np.max(means) - np.asarray(means)
    return np.cumsum(gaps[pulls])
