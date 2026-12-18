import random, itertools
T, F = True, False
alarm = {"B": ((), {(): 0.001}), "E": ((), {(): 0.002}),
         "A": (("B", "E"), {(T, T): 0.95, (T, F): 0.94, (F, T): 0.29, (F, F): 0.001}),
         "J": (("A",), {(T,): 0.90, (F,): 0.05}), "M": (("A",), {(T,): 0.70, (F,): 0.01})}
assert abs(joint_prob(alarm, {"B": F, "E": F, "A": T, "J": T, "M": T}) - 0.000628111) < 1e-9, "AIMA's example joint entry"
order = topo_order(alarm)
assert sorted(order) == sorted(alarm) and all(order.index(p) < order.index(v) for v in alarm for p in alarm[v][0]), "parents must come before children"
assert abs(marginal(alarm, "B", {"J": T, "M": T}) - 0.2841718) < 1e-6, "P(burglary | both neighbours call) is about 0.284"
assert abs(marginal(alarm, "B", {}) - 0.001) < 1e-12
assert d_separated(alarm, "B", "E", set()), "burglary and earthquake are marginally independent"
assert not d_separated(alarm, "B", "E", {"A"}), "observing the alarm couples its causes (explaining away)"
assert not d_separated(alarm, "B", "E", {"J"}), "observing a descendant of the collider also couples them"
assert d_separated(alarm, "J", "M", {"A"}) and not d_separated(alarm, "J", "M", set())
rng = random.Random(1)
def indep_numeric(bn, x, y, Z):
    Z = sorted(Z)
    for zv in itertools.product([F, T], repeat=len(Z)):
        ev = dict(zip(Z, zv))
        vars_ = sorted(bn)
        tot = {}
        for vals in itertools.product([F, T], repeat=len(vars_)):
            a = dict(zip(vars_, vals))
            if any(a[k] != v for k, v in ev.items()): continue
            p = joint_prob(bn, a)
            tot[(a[x], a[y])] = tot.get((a[x], a[y]), 0) + p
        s = sum(tot.values())
        pxy = tot.get((T, T), 0) / s
        px = (tot.get((T, T), 0) + tot.get((T, F), 0)) / s
        py = (tot.get((T, T), 0) + tot.get((F, T), 0)) / s
        if abs(pxy - px * py) > 1e-9: return False
    return True
for trial in range(40):
    n = 6
    names = [f"X{i}" for i in range(n)]
    bn = {}
    for i, v in enumerate(names):
        ps = tuple(p for p in names[:i] if rng.random() < 0.35)
        bn[v] = (ps, {k: rng.uniform(0.05, 0.95) for k in itertools.product([F, T], repeat=len(ps))})
    x, y = rng.sample(names, 2)
    Z = set(rng.sample([v for v in names if v not in (x, y)], rng.randint(0, 2)))
    assert d_separated(bn, x, y, Z) == indep_numeric(bn, x, y, Z), f"d-separation of {x} and {y} given {Z} disagrees with the numbers in {bn}"
print("all good")
