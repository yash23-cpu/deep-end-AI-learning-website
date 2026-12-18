def simplify(clauses, lit):
    out = []
    for c in clauses:
        if lit in c:
            continue
        nc = [l for l in c if l != -lit]
        if not nc:
            return None
        out.append(nc)
    return out

def dpll(clauses, n):
    def solve(cls, assign):
        while True:
            unit = next((c[0] for c in cls if len(c) == 1), None)
            if unit is None:
                break
            assign = {**assign, abs(unit): unit > 0}
            cls = simplify(cls, unit)
            if cls is None:
                return None
        if not cls:
            return assign
        lit = cls[0][0]
        for choice in (lit, -lit):
            nc = simplify(cls, choice)
            if nc is not None:
                res = solve(nc, {**assign, abs(choice): choice > 0})
                if res is not None:
                    return res
        return None
    res = solve([list(c) for c in clauses], {})
    if res is None:
        return None
    return {v: res.get(v, False) for v in range(1, n + 1)}

def greedy_set_cover(universe, sets):
    left = set(universe)
    chosen = []
    while left:
        i = max(range(len(sets)), key=lambda j: len(left & sets[j]))
        if not left & sets[i]:
            return None
        chosen.append(i)
        left -= sets[i]
    return chosen
