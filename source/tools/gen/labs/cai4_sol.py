import itertools

def symbols(f):
    if f[0] == "var":
        return {f[1]}
    return set().union(*(symbols(g) for g in f[1:]))

def evaluate(f, m):
    op = f[0]
    if op == "var":
        return m[f[1]]
    if op == "not":
        return not evaluate(f[1], m)
    a, b = evaluate(f[1], m), evaluate(f[2], m)
    if op == "and":
        return a and b
    if op == "or":
        return a or b
    if op == "imp":
        return (not a) or b
    if op == "iff":
        return a == b
    raise ValueError(op)

def tt_entails(kb, q):
    syms = sorted(symbols(kb) | symbols(q))
    for vals in itertools.product([False, True], repeat=len(syms)):
        m = dict(zip(syms, vals))
        if evaluate(kb, m) and not evaluate(q, m):
            return False
    return True

def _elim(f):
    op = f[0]
    if op == "var":
        return f
    if op == "not":
        return ("not", _elim(f[1]))
    a, b = _elim(f[1]), _elim(f[2])
    if op == "imp":
        return ("or", ("not", a), b)
    if op == "iff":
        return ("and", ("or", ("not", a), b), ("or", ("not", b), a))
    return (op, a, b)

def _nnf(f):
    op = f[0]
    if op == "var":
        return f
    if op == "not":
        g = f[1]
        if g[0] == "var":
            return f
        if g[0] == "not":
            return _nnf(g[1])
        if g[0] == "and":
            return ("or", _nnf(("not", g[1])), _nnf(("not", g[2])))
        if g[0] == "or":
            return ("and", _nnf(("not", g[1])), _nnf(("not", g[2])))
    return (op, _nnf(f[1]), _nnf(f[2]))

def _clauses(f):
    op = f[0]
    if op == "var":
        return [frozenset([f[1]])]
    if op == "not":
        return [frozenset(["-" + f[1][1]])]
    if op == "and":
        return _clauses(f[1]) + _clauses(f[2])
    left, right = _clauses(f[1]), _clauses(f[2])
    return [a | b for a in left for b in right]

def neg(l):
    return l[1:] if l.startswith("-") else "-" + l

def to_cnf(f):
    out = set()
    for c in _clauses(_nnf(_elim(f))):
        if not any(neg(l) in c for l in c):
            out.add(c)
    return list(out)

def pl_resolution(kb, q):
    clauses = set(to_cnf(("and", kb, ("not", q))))
    while True:
        new = set()
        cl = list(clauses)
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                for l in cl[i]:
                    if neg(l) in cl[j]:
                        r = (cl[i] - {l}) | (cl[j] - {neg(l)})
                        if not r:
                            return True
                        if not any(neg(x) in r for x in r):
                            new.add(frozenset(r))
        if new <= clauses:
            return False
        clauses |= new
