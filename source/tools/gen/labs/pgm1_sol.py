import itertools

def joint_prob(bn, assignment):
    p = 1.0
    for var, (parents, cpt) in bn.items():
        key = tuple(assignment[q] for q in parents)
        p1 = cpt[key]
        p *= p1 if assignment[var] else 1 - p1
    return p

def topo_order(bn):
    order, seen = [], set()
    def visit(v):
        if v in seen:
            return
        seen.add(v)
        for q in bn[v][0]:
            visit(q)
        order.append(v)
    for v in sorted(bn):
        visit(v)
    return order

def marginal(bn, query, evidence):
    vars_ = sorted(bn)
    num = den = 0.0
    for vals in itertools.product([False, True], repeat=len(vars_)):
        a = dict(zip(vars_, vals))
        if any(a[k] != v for k, v in evidence.items()):
            continue
        p = joint_prob(bn, a)
        den += p
        if a[query]:
            num += p
    return num / den

def d_separated(bn, x, y, given):
    children = {v: [] for v in bn}
    for v, (ps, _) in bn.items():
        for p in ps:
            children[p].append(v)
    anc = set()
    stack = list(given)
    while stack:
        v = stack.pop()
        if v not in anc:
            anc.add(v)
            stack.extend(bn[v][0])
    visited = set()
    stack = [(x, "up")]
    while stack:
        v, d = stack.pop()
        if (v, d) in visited:
            continue
        visited.add((v, d))
        if v == y and v not in given:
            return False
        if d == "up" and v not in given:
            for p in bn[v][0]:
                stack.append((p, "up"))
            for c in children[v]:
                stack.append((c, "down"))
        elif d == "down":
            if v not in given:
                for c in children[v]:
                    stack.append((c, "down"))
            if v in anc:
                for p in bn[v][0]:
                    stack.append((p, "up"))
    return True
