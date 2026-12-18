import random
from collections import deque
rng = random.Random(1)
def bfs_len(s):
    seen = {s: 0}; q = deque([s])
    while q:
        u = q.popleft()
        if u == GOAL: return seen[u]
        for v, _ in puzzle_moves(u):
            if v not in seen:
                seen[v] = seen[u] + 1; q.append(v)
assert len(puzzle_moves(GOAL)) == 2, "the blank in a corner has 2 moves"
assert len(puzzle_moves((1, 2, 3, 4, 0, 5, 6, 7, 8))) == 4
assert misplaced(GOAL) == 0 and manhattan(GOAL) == 0
s = (8, 6, 7, 2, 5, 4, 3, 0, 1)
assert misplaced(s) == 7 and manhattan(s) == 21, "check your heuristics on (8,6,7,2,5,4,3,0,1)"
def scramble(k):
    s = GOAL
    for _ in range(k):
        s = rng.choice(puzzle_moves(s))[0]
    return s
tot_mis = tot_man = 0
for _ in range(12):
    s = scramble(rng.randint(10, 40))
    true = bfs_len(s)
    for h in (misplaced, manhattan):
        assert h(s) <= true, "heuristics must be admissible"
    p1, c1, e1 = astar(s, lambda x: x == GOAL, puzzle_moves, misplaced)
    p2, c2, e2 = astar(s, lambda x: x == GOAL, puzzle_moves, manhattan)
    assert c1 == true and c2 == true, "A* with an admissible heuristic must return an optimal cost"
    assert p2[0] == s and p2[-1] == GOAL and len(p2) == c2 + 1, "the path must run from start to goal"
    for a, b in zip(p2, p2[1:]):
        assert b in [t for t, _ in puzzle_moves(a)], "every step of the path must be a legal move"
    tot_mis += e1; tot_man += e2
assert tot_man < tot_mis, "Manhattan distance dominates misplaced tiles, so it should expand fewer nodes"
hard = (8, 6, 7, 2, 5, 4, 3, 0, 1)
p, c, e = astar(hard, lambda x: x == GOAL, puzzle_moves, manhattan)
assert c == 31, "this is one of the hardest 8-puzzle instances: 31 moves"
g = {"S": [("A", 1), ("B", 4)], "A": [("B", 2), ("G", 12)], "B": [("G", 3)], "G": []}
p, c, e = astar("S", lambda x: x == "G", lambda x: g[x], lambda x: 0)
assert p == ["S", "A", "B", "G"] and c == 6, "with h = 0, A* is uniform-cost search"
print("all good")
