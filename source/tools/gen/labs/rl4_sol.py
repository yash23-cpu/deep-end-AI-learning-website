import numpy as np

def eps_greedy(q, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(q)))
    return int(rng.choice(np.flatnonzero(q == q.max())))

def maximization_bias_run(episodes, rng, double, n_b=10, alpha=0.1, eps=0.1):
    QA = [np.zeros(2), np.zeros(2)]
    QB = [np.zeros(n_b), np.zeros(n_b)]
    left = np.zeros(episodes)
    for e in range(episodes):
        qa = QA[0] + QA[1] if double else QA[0]
        a = eps_greedy(qa, eps, rng)
        left[e] = a == 0
        i = int(rng.integers(2)) if double else 0
        j = 1 - i if double else 0
        if a == 1:
            QA[i][1] += alpha * (0 - QA[i][1])
            continue
        if double:
            target = QB[j][int(np.argmax(QB[i]))]
        else:
            target = QB[0].max()
        QA[i][0] += alpha * (target - QA[i][0])
        qb = QB[0] + QB[1] if double else QB[0]
        b = eps_greedy(qb, eps, rng)
        r = rng.normal(-0.1, 1.0)
        k = int(rng.integers(2)) if double else 0
        QB[k][b] += alpha * (r - QB[k][b])
    return left

def baird_features():
    X = np.zeros((7, 8))
    for s in range(6):
        X[s, s] = 2
        X[s, 7] = 1
    X[6, 6] = 1
    X[6, 7] = 2
    return X

def baird_expected_td(w, alpha, gamma):
    X = baird_features()
    v = X @ w
    delta = gamma * v[6] - v
    return w + alpha / 7 * X.T @ delta

def td_fixed_point(Phi, P, r, d, gamma):
    D = np.diag(d)
    A = Phi.T @ D @ (np.eye(len(r)) - gamma * P) @ Phi
    return np.linalg.solve(A, Phi.T @ D @ r)

def expected_linear_td(Phi, P, r, d, gamma, alpha, iters):
    w = np.zeros(Phi.shape[1])
    D = np.diag(d)
    for _ in range(iters):
        delta = r + gamma * P @ Phi @ w - Phi @ w
        w = w + alpha * Phi.T @ D @ delta
    return w
