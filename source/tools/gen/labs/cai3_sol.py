import random
from collections import deque

def ac3(domains, neighbors, constraint):
    queue = deque((x, y) for x in domains for y in neighbors[x])
    while queue:
        x, y = queue.popleft()
        removed = {a for a in domains[x] if not any(constraint(x, a, y, b) for b in domains[y])}
        if removed:
            domains[x] -= removed
            if not domains[x]:
                return False
            for z in neighbors[x]:
                if z != y:
                    queue.append((z, x))
    return True

def backtrack(domains, neighbors, constraint):
    nodes = [0]
    def rec(doms):
        if all(len(d) == 1 for d in doms.values()):
            return {v: next(iter(d)) for v, d in doms.items()}
        var = min((v for v in doms if len(doms[v]) > 1), key=lambda v: len(doms[v]))
        for val in sorted(doms[var]):
            nodes[0] += 1
            new = {v: set(d) for v, d in doms.items()}
            new[var] = {val}
            if ac3(new, neighbors, constraint):
                res = rec(new)
                if res is not None:
                    return res
        return None
    start = {v: set(d) for v, d in domains.items()}
    if not ac3(start, neighbors, constraint):
        return None, 0
    return rec(start), nodes[0]

def sudoku_csp(grid):
    cells = [(r, c) for r in range(9) for c in range(9)]
    domains = {}
    for (r, c) in cells:
        v = grid[r][c]
        domains[(r, c)] = {v} if v else set(range(1, 10))
    neighbors = {}
    for (r, c) in cells:
        n = {(r, k) for k in range(9)} | {(k, c) for k in range(9)}
        br, bc = 3 * (r // 3), 3 * (c // 3)
        n |= {(br + i, bc + j) for i in range(3) for j in range(3)}
        n.discard((r, c))
        neighbors[(r, c)] = n
    return domains, neighbors

def queens_csp(n):
    domains = {r: set(range(n)) for r in range(n)}
    neighbors = {r: set(range(n)) - {r} for r in range(n)}
    def ok(r1, c1, r2, c2):
        return c1 != c2 and abs(c1 - c2) != abs(r1 - r2)
    return domains, neighbors, ok

def conflicts(cols, r, c):
    return sum(1 for r2, c2 in enumerate(cols) if r2 != r and (c2 == c or abs(c2 - c) == abs(r2 - r)))

def min_conflicts_queens(n, max_steps=100000, seed=0):
    rng = random.Random(seed)
    cols = []
    for r in range(n):
        cols.append(0)
        best = min(conflicts(cols, r, c) for c in range(n))
        cols[r] = rng.choice([c for c in range(n) if conflicts(cols, r, c) == best])
    for step in range(max_steps):
        bad = [r for r in range(n) if conflicts(cols, r, cols[r]) > 0]
        if not bad:
            return cols, step
        r = rng.choice(bad)
        scores = [conflicts(cols, r, c) for c in range(n)]
        m = min(scores)
        cols[r] = rng.choice([c for c in range(n) if scores[c] == m])
    return None, max_steps
