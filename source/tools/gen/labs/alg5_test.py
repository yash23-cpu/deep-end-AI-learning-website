import random, itertools, time
rng = random.Random(5)
def sat(clauses, a):
    return all(any(a[abs(l)] == (l > 0) for l in c) for c in clauses)
def brute(clauses, n):
    for bits in itertools.product([False, True], repeat=n):
        a = {i + 1: bits[i] for i in range(n)}
        if sat(clauses, a):
            return True
    return False
assert dpll([[1], [-1]], 1) is None
a = dpll([[1, 2], [-1], [2, 3]], 3)
assert a is not None and sat([[1, 2], [-1], [2, 3]], a) and set(a) == {1, 2, 3}, "return a full assignment over variables 1..n"
for _ in range(60):
    n = rng.randint(3, 10)
    m = rng.randint(1, int(5 * n))
    cl = [[rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), 3)] for _ in range(m)]
    a = dpll(cl, n)
    if a is None:
        assert not brute(cl, n), "dpll said UNSAT but a satisfying assignment exists"
    else:
        assert sat(cl, a), "the returned assignment does not satisfy every clause"
n = 60
planted = {v: rng.random() < 0.5 for v in range(1, n + 1)}
cl = []
while len(cl) < 220:
    c = [rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), 3)]
    if sat([c], planted):
        cl.append(c)
t = time.time()
a = dpll(cl, n)
assert a is not None and sat(cl, a), "a planted 60-variable instance is satisfiable"
assert time.time() - t < 20, "too slow: you need unit propagation (2^60 assignments is not an option)"
# pigeonhole: 5 pigeons, 4 holes, unsatisfiable; variable p*4 + h + 1 means pigeon p sits in hole h
P, H = 5, 4
var = lambda p, h: p * H + h + 1
php = [[var(p, h) for h in range(H)] for p in range(P)]
php += [[-var(p, h), -var(q, h)] for h in range(H) for p in range(P) for q in range(p + 1, P)]
assert dpll(php, P * H) is None, "five pigeons do not fit in four holes"
U = set(range(1, 11))
S = [set(range(1, 6)), set(range(6, 11)), {1, 2, 3, 6, 7, 8}, {4, 9}, {5, 10}]
ch = greedy_set_cover(U, S)
assert ch is not None and set().union(*[S[i] for i in ch]) == U
assert ch[0] == 2, "greedy must start with the set covering the most uncovered elements"
assert greedy_set_cover({1, 2, 3}, [{1}, {2}]) is None, "return None when the sets cannot cover the universe"
for _ in range(30):
    U = set(range(rng.randint(3, 12)))
    S = [set(rng.sample(sorted(U), rng.randint(1, len(U)))) for _ in range(rng.randint(2, 7))]
    if set().union(*S) != U:
        continue
    ch = greedy_set_cover(U, S)
    assert set().union(*[S[i] for i in ch]) == U
    opt = next(k for k in range(1, len(S) + 1) if any(set().union(*c) == U for c in itertools.combinations(S, k)))
    d = max(len(s) for s in S)
    Hd = sum(1 / i for i in range(1, d + 1))
    assert len(ch) <= Hd * opt + 1e-9, "greedy broke the H(d) approximation bound, so it is not greedy"
print("all good")
