import random, itertools
V = lambda s: ("var", s)
def AND(*fs):
    out = fs[0]
    for f in fs[1:]: out = ("and", out, f)
    return out
def OR(*fs):
    out = fs[0]
    for f in fs[1:]: out = ("or", out, f)
    return out
P11, P12, P21, P22, P31, B11, B21 = map(V, ["P11", "P12", "P21", "P22", "P31", "B11", "B21"])
kb = AND(("not", P11), ("iff", B11, OR(P12, P21)), ("iff", B21, OR(P11, P22, P31)), ("not", B11), B21)
assert tt_entails(kb, ("not", P12)), "AIMA's wumpus world: no pit in [1,2]"
assert not tt_entails(kb, P22), "the KB does not tell you whether [2,2] has a pit"
assert tt_entails(kb, OR(P22, P31)), "but there is a pit in [2,2] or [3,1]"
assert pl_resolution(kb, ("not", P12)) and not pl_resolution(kb, P22) and pl_resolution(kb, OR(P22, P31))
rng = random.Random(4)
def rand_formula(d, syms):
    if d == 0 or rng.random() < 0.25: return V(rng.choice(syms))
    op = rng.choice(["not", "and", "or", "imp", "iff"])
    if op == "not": return ("not", rand_formula(d - 1, syms))
    return (op, rand_formula(d - 1, syms), rand_formula(d - 1, syms))
def cnf_eval(cnf, m):
    return all(any((not m[l[1:]]) if l.startswith("-") else m[l] for l in c) for c in cnf)
syms = ["A", "B", "C", "D"]
for _ in range(60):
    f = rand_formula(4, syms)
    cnf = to_cnf(f)
    assert all(isinstance(c, frozenset) for c in cnf), "to_cnf returns a list of frozensets of literals"
    for vals in itertools.product([False, True], repeat=4):
        m = dict(zip(syms, vals))
        assert cnf_eval(cnf, m) == evaluate(f, m), f"to_cnf changed the meaning of {f}"
for _ in range(40):
    k = rand_formula(3, syms[:3]); q = rand_formula(2, syms[:3])
    assert pl_resolution(k, q) == tt_entails(k, q), "resolution must agree with model checking (it is sound and complete)"
print("all good")
