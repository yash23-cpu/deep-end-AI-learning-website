import random
from collections import deque
assert len(blocks_actions(["A", "B", "C"])) == 18, "3 blocks: 6 moves to the table, 6 from the table, 6 between blocks"
def simulate(init, goal, acts, p):
    by = {a[0]: a for a in acts}
    s = frozenset(init)
    for name in p:
        a = by[name]
        assert applicable(s, a), f"{name} is not applicable"
        s = frozenset(apply(s, a))
    assert goal <= s, "the plan does not reach the goal"
def bfs_len(init, goal, acts):
    s0 = frozenset(init); seen = {s0: 0}; q = deque([s0])
    while q:
        s = q.popleft()
        if goal <= s: return seen[s]
        for a in acts:
            if applicable(s, a):
                t = frozenset(apply(s, a))
                if t not in seen: seen[t] = seen[s] + 1; q.append(t)
acts = blocks_actions(["A", "B", "C"])
init = {("on", "C", "A"), ("ontable", "A"), ("ontable", "B"), ("clear", "C"), ("clear", "B")}
goal = frozenset({("on", "A", "B"), ("on", "B", "C")})
assert h_max(frozenset(init), goal, acts) == 2 and h_add(frozenset(init), goal, acts) == 3
p = plan(init, goal, acts, h_max)
simulate(init, goal, acts, p)
assert len(p) == 3, "the Sussman anomaly takes 3 moves"
rng = random.Random(5)
B4 = ["A", "B", "C", "D"]; acts4 = blocks_actions(B4)
def random_state():
    bl = B4[:]; rng.shuffle(bl); s = set(); towers = [[]]
    for b in bl:
        if towers[-1] and rng.random() < 0.4: towers.append([])
        towers[-1].append(b)
    for t in towers:
        if not t: continue
        s.add(("ontable", t[0])); s.add(("clear", t[-1]))
        for x, y in zip(t, t[1:]): s.add(("on", y, x))
    return s
for _ in range(8):
    i, gstate = random_state(), random_state()
    goal = frozenset(f for f in gstate if f[0] == "on")
    if not goal: continue
    true = bfs_len(i, goal, acts4)
    hm = h_max(frozenset(i), goal, acts4); ha = h_add(frozenset(i), goal, acts4)
    assert hm <= true, "h_max must be admissible"
    assert ha >= hm, "h_add is never below h_max"
    p = plan(i, goal, acts4, h_max)
    simulate(i, goal, acts4, p)
    assert len(p) == true, "A* with the admissible h_max must find an optimal plan"
bl = ["A", "B", "C", "D", "E", "F"]
acts6 = blocks_actions(bl)
init = {("ontable", "A"), ("clear", "F")} | {("on", bl[k + 1], bl[k]) for k in range(5)}
goal = frozenset({("on", bl[k], bl[k + 1]) for k in range(5)})
p = plan(init, goal, acts6, h_add)
simulate(init, goal, acts6, p)
print("all good")
