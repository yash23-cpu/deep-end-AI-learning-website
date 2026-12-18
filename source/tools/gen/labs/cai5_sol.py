import heapq, itertools

def applicable(state, a):
    return a[1] <= state

def apply(state, a):
    return (state - a[3]) | a[2]

def relaxed_costs(state, actions, combine):
    cost = {f: 0 for f in state}
    changed = True
    while changed:
        changed = False
        for name, pre, add, dele in actions:
            if all(p in cost for p in pre):
                c = 1 + combine([cost[p] for p in pre])
                for f in add:
                    if c < cost.get(f, float("inf")):
                        cost[f] = c
                        changed = True
    return cost

def h_max(state, goal, actions):
    cost = relaxed_costs(state, actions, lambda xs: max(xs, default=0))
    return max((cost.get(g, float("inf")) for g in goal), default=0)

def h_add(state, goal, actions):
    cost = relaxed_costs(state, actions, lambda xs: sum(xs))
    return sum(cost.get(g, float("inf")) for g in goal)

def plan(init, goal, actions, h, weight=1.0):
    tie = itertools.count()
    start = frozenset(init)
    g = {start: 0}
    parent = {start: None}
    pq = [(weight * h(start, goal, actions), next(tie), start)]
    while pq:
        _, _, s = heapq.heappop(pq)
        if goal <= s:
            out = []
            while parent[s] is not None:
                s, name = parent[s]
                out.append(name)
            return out[::-1]
        for a in actions:
            if applicable(s, a):
                t = frozenset(apply(s, a))
                if t not in g or g[s] + 1 < g[t]:
                    g[t] = g[s] + 1
                    parent[t] = (s, a[0])
                    hv = h(t, goal, actions)
                    if hv < float("inf"):
                        heapq.heappush(pq, (g[t] + weight * hv, next(tie), t))
    return None

def blocks_actions(blocks):
    acts = []
    for b in blocks:
        for x in blocks:
            if x == b:
                continue
            acts.append((f"move({b},{x},table)", frozenset({("on", b, x), ("clear", b)}),
                         frozenset({("ontable", b), ("clear", x)}), frozenset({("on", b, x)})))
            acts.append((f"move({b},table,{x})", frozenset({("ontable", b), ("clear", b), ("clear", x)}),
                         frozenset({("on", b, x)}), frozenset({("ontable", b), ("clear", x)})))
            for y in blocks:
                if y in (b, x):
                    continue
                acts.append((f"move({b},{x},{y})", frozenset({("on", b, x), ("clear", b), ("clear", y)}),
                             frozenset({("on", b, y), ("clear", x)}), frozenset({("on", b, x), ("clear", y)})))
    return acts
