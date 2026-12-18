import numpy as np
rng = np.random.default_rng(0)
def random_walk_episode(rng):
    s, ep, ep_mc = 2, [], []
    while True:
        s2 = s + (1 if rng.random() < 0.5 else -1)
        r = 1.0 if s2 == 5 else 0.0
        done = s2 in (-1, 5)
        ep.append((s, r, s2, done)); ep_mc.append((s, r)); s = s2
        if done: return ep, ep_mc
eps_ = [random_walk_episode(rng) for _ in range(3000)]
true = np.arange(1, 6) / 6
mc = mc_prediction([e[1] for e in eps_], 5, 1.0)
assert np.allclose(mc, true, atol=0.03), "Monte Carlo estimates the random walk's values"
assert np.isclose(mc_prediction([[(0, 1.0), (1, 0.0), (0, 2.0)]], 2, 0.5)[0], 1.0 + 0.5 * 0 + 0.25 * 2), "first-visit return uses gamma"
td = td0_prediction([e[0] for e in eps_], 5, 0.02, 1.0)
assert np.allclose(td, true, atol=0.06), "TD(0) learns them too, by bootstrapping"
assert np.isclose(td0_prediction([[(0, 1.0, 1, False)]], 2, 0.5, 0.9)[0], 0.5)
Q = np.array([[0.0, 1.0, 1.0]]); picks = [eps_greedy(Q, 0, 0.0, rng) for _ in range(200)]
assert set(picks) == {1, 2}, "break ties at random"
R4, C12 = 4, 12; START, GOAL = 36, 47
def cliff(s, a):
    r, c = divmod(s, C12); dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][a]
    nr, nc = min(max(r + dr, 0), R4 - 1), min(max(c + dc, 0), C12 - 1); s2 = nr * C12 + nc
    if nr == 3 and 0 < nc < 11: return START, -100.0, False
    return s2, -1.0, s2 == GOAL
Qs, rs = sarsa(cliff, START, 48, 4, 500, 0.5, 1.0, 0.1, np.random.default_rng(1))
Qq, rq = q_learning(cliff, START, 48, 4, 500, 0.5, 1.0, 0.1, np.random.default_rng(1))
Gq, pq = greedy_rollout(cliff, START, Qq)
Gs, ps = greedy_rollout(cliff, START, Qs)
assert Gq == -13, "Q-learning learns the optimal path along the cliff edge"
assert Gs < -13 and Gs > -20, "SARSA learns a safer, longer path"
assert rs[100:].mean() > rq[100:].mean() + 10, "but SARSA earns more while exploring, because Q-learning keeps falling off"
print("all good")
