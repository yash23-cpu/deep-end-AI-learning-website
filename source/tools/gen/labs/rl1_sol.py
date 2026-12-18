import numpy as np

def policy_matrices(P, R, pi):
    P_pi = np.einsum('sa,sat->st', pi, P)
    r_pi = np.sum(pi * R, axis=1)
    return P_pi, r_pi

def evaluate_policy(P, R, pi, gamma):
    P_pi, r_pi = policy_matrices(P, R, pi)
    return np.linalg.solve(np.eye(len(r_pi)) - gamma * P_pi, r_pi)

def q_from_v(P, R, v, gamma):
    return R + gamma * P @ v

def bellman_optimality(P, R, v, gamma):
    return q_from_v(P, R, v, gamma).max(axis=1)

def greedy(Q):
    pi = np.zeros_like(Q)
    pi[np.arange(len(Q)), Q.argmax(axis=1)] = 1.0
    return pi

def value_iteration(P, R, gamma, tol=1e-10, max_iter=100000):
    v = np.zeros(P.shape[0])
    for k in range(1, max_iter + 1):
        v_new = bellman_optimality(P, R, v, gamma)
        if np.max(np.abs(v_new - v)) < tol:
            return v_new, greedy(q_from_v(P, R, v_new, gamma)), k
        v = v_new
    return v, greedy(q_from_v(P, R, v, gamma)), max_iter

def policy_iteration(P, R, gamma):
    S, A = R.shape
    pi = np.full((S, A), 1.0 / A)
    k = 0
    while True:
        k += 1
        v = evaluate_policy(P, R, pi, gamma)
        Q = q_from_v(P, R, v, gamma)
        new = greedy(Q)
        if np.all(Q[np.arange(S), new.argmax(1)] <= Q[np.arange(S), pi.argmax(1)] + 1e-12) and k > 1:
            return pi, v, k
        pi = new

def gridworld(rows, cols, goal, pits=(), step_reward=-1.0, goal_reward=0.0, pit_reward=-10.0, slip=0.0):
    S, A = rows * cols, 4
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    P = np.zeros((S, A, S))
    R = np.full((S, A), step_reward)
    terminal = {goal} | set(pits)
    for s in range(S):
        if s in terminal:
            P[s, :, s] = 1.0
            R[s, :] = 0.0
            continue
        r, c = divmod(s, cols)
        for a in range(A):
            for b, p in ((a, 1 - slip), ((a + 1) % 4, slip / 2), ((a + 3) % 4, slip / 2)):
                if p == 0:
                    continue
                nr, nc = r + moves[b][0], c + moves[b][1]
                t = nr * cols + nc if 0 <= nr < rows and 0 <= nc < cols else s
                P[s, a, t] += p
                if t == goal:
                    R[s, a] += p * (goal_reward - step_reward) + 0.0
                elif t in pits:
                    R[s, a] += p * (pit_reward - step_reward)
    return P, R
