import math, random

def topo_order(bn):
    order, seen = [], set()
    def visit(v):
        if v not in seen:
            seen.add(v)
            for q in bn[v][0]:
                visit(q)
            order.append(v)
    for v in sorted(bn):
        visit(v)
    return order

def p_true(bn, var, a):
    parents, cpt = bn[var]
    return cpt[tuple(a[q] for q in parents)]

def prior_sample(bn, rng):
    a = {}
    for v in topo_order(bn):
        a[v] = rng.random() < p_true(bn, v, a)
    return a

def rejection_sampling(bn, q, ev, n, seed=0):
    rng = random.Random(seed)
    hit = kept = 0
    for _ in range(n):
        a = prior_sample(bn, rng)
        if all(a[k] == v for k, v in ev.items()):
            kept += 1
            hit += a[q]
    return (hit / kept if kept else float("nan")), kept

def likelihood_weighting(bn, q, ev, n, seed=0):
    rng = random.Random(seed)
    order = topo_order(bn)
    num = den = 0.0
    for _ in range(n):
        a, w = {}, 1.0
        for v in order:
            p = p_true(bn, v, a)
            if v in ev:
                a[v] = ev[v]
                w *= p if ev[v] else 1 - p
            else:
                a[v] = rng.random() < p
        den += w
        if a[q]:
            num += w
    return num / den

def gibbs(bn, q, ev, n, seed=0, burn=1000):
    rng = random.Random(seed)
    children = {v: [c for c in bn if v in bn[c][0]] for v in bn}
    a = prior_sample(bn, rng)
    a.update(ev)
    free = [v for v in sorted(bn) if v not in ev]
    hits = 0
    for t in range(burn + n):
        for v in free:
            w = []
            for val in (True, False):
                a[v] = val
                p = p_true(bn, v, a)
                s = p if val else 1 - p
                for c in children[v]:
                    pc = p_true(bn, c, a)
                    s *= pc if a[c] else 1 - pc
                w.append(s)
            a[v] = rng.random() < w[0] / (w[0] + w[1])
        if t >= burn:
            hits += a[q]
    return hits / n

def metropolis_hastings(logp, x0, step, n, seed=0):
    rng = random.Random(seed)
    x, lx = x0, logp(x0)
    out, acc = [], 0
    for _ in range(n):
        y = x + rng.gauss(0, step)
        ly = logp(y)
        if math.log(rng.random() + 1e-300) < ly - lx:
            x, lx = y, ly
            acc += 1
        out.append(x)
    return out, acc / n
