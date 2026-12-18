import numpy as np
ROWS, COLS = 6, 9
WALLS = {(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)}
START, GOAL = 2 * COLS + 0, 0 * COLS + 8
def maze(s, a):
    r, c = divmod(s, COLS); dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][a]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS) or (nr, nc) in WALLS: nr, nc = r, c
    s2 = nr * COLS + nc
    return s2, (1.0 if s2 == GOAL else 0.0), s2 == GOAL
L0 = np.mean([dyna_q(maze, START, 54, 4, 30, 0, 0.1, 0.95, 0.1, np.random.default_rng(i))[1] for i in range(5)], axis=0)
L20 = np.mean([dyna_q(maze, START, 54, 4, 30, 20, 0.1, 0.95, 0.1, np.random.default_rng(i))[1] for i in range(5)], axis=0)
assert L20[1:10].sum() < 0.5 * L0[1:10].sum(), "planning with a learned model makes each real step count for far more"
assert L20[-5:].mean() < 20, "Dyna-Q finds a near-shortest path (14 steps) within a few episodes"
assert np.isclose(puct_score(np.array([0.5]), np.array([3]), np.array([0.2]), 16, 1.5)[0], 0.5 + 1.5 * 0.2 * 4 / 4)
s = puct_score(np.zeros(3), np.zeros(3), np.array([0.6, 0.3, 0.1]), 1)
assert s.argmax() == 0, "with no visits, PUCT follows the prior"
assert nim_moves(2) == [1, 2] and nim_moves(7) == [1, 2, 3]
for pile in (5, 6, 7, 9, 10, 11):
    mv = mcts_nim(pile, 1500, np.random.default_rng(pile))
    assert (pile - mv) % 4 == 0, "MCTS finds the winning move: leave the opponent a multiple of 4"
print("all good")
