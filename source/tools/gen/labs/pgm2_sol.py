import itertools

def cpt_factor(bn, var):
    parents, cpt = bn[var]
    scope = tuple(parents) + (var,)
    table = {}
    for vals in itertools.product([False, True], repeat=len(scope)):
        p1 = cpt[vals[:-1]]
        table[vals] = p1 if vals[-1] else 1 - p1
    return (scope, table)

def restrict(f, evidence):
    scope, table = f
    keep = tuple(v for v in scope if v not in evidence)
    out = {}
    for vals, p in table.items():
        a = dict(zip(scope, vals))
        if all(a[v] == evidence[v] for v in scope if v in evidence):
            out[tuple(a[v] for v in keep)] = p
    return (keep, out)

def multiply(f, g):
    fs, ft = f
    gs, gt = g
    scope = tuple(fs) + tuple(v for v in gs if v not in fs)
    out = {}
    for vals in itertools.product([False, True], repeat=len(scope)):
        a = dict(zip(scope, vals))
        out[vals] = ft[tuple(a[v] for v in fs)] * gt[tuple(a[v] for v in gs)]
    return (scope, out)

def sum_out(var, f):
    scope, table = f
    i = scope.index(var)
    keep = scope[:i] + scope[i + 1:]
    out = {}
    for vals, p in table.items():
        k = vals[:i] + vals[i + 1:]
        out[k] = out.get(k, 0.0) + p
    return (keep, out)

def variable_elimination(bn, query, evidence, order=None):
    factors = [restrict(cpt_factor(bn, v), evidence) for v in bn]
    hidden = [v for v in bn if v != query and v not in evidence]
    if order is None:
        order = sorted(hidden)
    for v in order:
        if v not in hidden:
            continue
        rel = [f for f in factors if v in f[0]]
        if not rel:
            continue
        factors = [f for f in factors if v not in f[0]]
        prod = rel[0]
        for g in rel[1:]:
            prod = multiply(prod, g)
        factors.append(sum_out(v, prod))
    prod = factors[0]
    for g in factors[1:]:
        prod = multiply(prod, g)
    for v in prod[0]:
        if v != query:
            prod = sum_out(v, prod)
    t = prod[1]
    return t[(True,)] / (t[(True,)] + t[(False,)])

def elim_width(bn, order):
    scopes = [set(bn[v][0]) | {v} for v in bn]
    width = 0
    for v in order:
        rel = [s for s in scopes if v in s]
        scopes = [s for s in scopes if v not in s]
        new = set().union(*rel) if rel else set()
        width = max(width, len(new))
        new.discard(v)
        scopes.append(new)
    return width
