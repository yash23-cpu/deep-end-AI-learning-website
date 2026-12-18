import heapq, itertools

def astar(start, is_goal, successors, h):
    tie = itertools.count()
    frontier = [(h(start), next(tie), 0, start)]
    parent = {start: None}
    g = {start: 0}
    expanded = 0
    while frontier:
        f, _, gs, s = heapq.heappop(frontier)
        if gs > g[s]:
            continue
        if is_goal(s):
            path = []
            while s is not None:
                path.append(s); s = parent[s]
            return path[::-1], gs, expanded
        expanded += 1
        for t, c in successors(s):
            ng = gs + c
            if t not in g or ng < g[t]:
                g[t] = ng
                parent[t] = s
                heapq.heappush(frontier, (ng + h(t), next(tie), ng, t))
    return None, float("inf"), expanded

GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)

def puzzle_moves(s):
    i = s.index(0)
    r, c = divmod(i, 3)
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < 3 and 0 <= cc < 3:
            j = rr * 3 + cc
            t = list(s); t[i], t[j] = t[j], t[i]
            out.append((tuple(t), 1))
    return out

def misplaced(s):
    return sum(1 for i, v in enumerate(s) if v and v != GOAL[i])

def manhattan(s):
    d = 0
    for i, v in enumerate(s):
        if v:
            gi = v - 1
            d += abs(i // 3 - gi // 3) + abs(i % 3 - gi % 3)
    return d
