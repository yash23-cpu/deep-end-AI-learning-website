import itertools, random
T, F = True, False
alarm = {"B": ((), {(): 0.001}), "E": ((), {(): 0.002}),
         "A": (("B", "E"), {(T, T): 0.95, (T, F): 0.94, (F, T): 0.29, (F, F): 0.001}),
         "J": (("A",), {(T,): 0.90, (F,): 0.05}), "M": (("A",), {(T,): 0.70, (F,): 0.01})}
f = cpt_factor(alarm, "J")
assert f[0] == ("A", "J") and abs(f[1][(T, F)] - 0.1) < 1e-12, "cpt_factor scope is parents then the variable"
g = multiply(cpt_factor(alarm, "B"), cpt_factor(alarm, "A"))
assert set(g[0]) == {"B", "E", "A"} and len(g[1]) == 8
s = sum_out("A", g)
assert set(s[0]) == {"B", "E"} and all(abs(s[1][k] - (0.001 if k[s[0].index("B")] else 0.999)) < 1e-12 for k in s[1]), "summing out A from P(B)P(A|B,E) leaves P(B)"
r = restrict(cpt_factor(alarm, "M"), {"A": T})
assert r[0] == ("M",) and abs(r[1][(T,)] - 0.7) < 1e-12
assert abs(variable_elimination(alarm, "B", {"J": T, "M": T}) - 0.2841718) < 1e-6
assert abs(variable_elimination(alarm, "E", {"J": T, "M": T}) - 0.1760668) < 1e-6
assert abs(variable_elimination(alarm, "A", {"B": T}) - (0.95 * 0.002 + 0.94 * 0.998)) < 1e-9
rng = random.Random(2)
def brute(bn, q, ev):
    vs = sorted(bn); num = den = 0.0
    for vals in itertools.product([F, T], repeat=len(vs)):
        a = dict(zip(vs, vals))
        if any(a[k] != v for k, v in ev.items()): continue
        p = 1.0
        for v, (ps, cpt) in bn.items():
            p1 = cpt[tuple(a[x] for x in ps)]; p *= p1 if a[v] else 1 - p1
        den += p; num += p if a[q] else 0
    return num / den
for _ in range(25):
    names = [f"X{i}" for i in range(7)]; bn = {}
    for i, v in enumerate(names):
        ps = tuple(p for p in names[:i] if rng.random() < 0.3)
        bn[v] = (ps, {k: rng.uniform(0.05, 0.95) for k in itertools.product([F, T], repeat=len(ps))})
    q = rng.choice(names); ev = {v: rng.random() < 0.5 for v in rng.sample([x for x in names if x != q], 2)}
    order = [v for v in names if v != q and v not in ev]; rng.shuffle(order)
    assert abs(variable_elimination(bn, q, ev, order) - brute(bn, q, ev)) < 1e-9, "VE must agree with enumeration, for any elimination order"
n = 40
chain = {"X0": ((), {(): 0.5})}
for i in range(1, n):
    chain[f"X{i}"] = ((f"X{i-1}",), {(T,): 0.9, (F,): 0.2})
p = 1.0
for _ in range(n - 1):
    p = 0.9 * p + 0.2 * (1 - p)
order = [f"X{i}" for i in range(1, n - 1)]
assert abs(variable_elimination(chain, f"X{n-1}", {"X0": T}, order) - p) < 1e-9, "a 40-variable chain: enumeration would need 2^40 terms, VE needs a few hundred operations"
star = {"H": ((), {(): 0.5})}
for i in range(8):
    star[f"L{i}"] = (("H",), {(T,): 0.7, (F,): 0.3})
assert elim_width(star, ["H"] + [f"L{i}" for i in range(8)]) == 9, "eliminating the hub first creates a factor over all 9 variables"
assert elim_width(star, [f"L{i}" for i in range(8)] + ["H"]) == 2, "eliminating the leaves first keeps every factor tiny"
print("all good")
