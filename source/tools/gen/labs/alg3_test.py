import random, itertools, math, ast
rng = random.Random(3)
def apply(a, b, ops):
    i = j = 0; cost = 0
    for op in ops:
        if op == "M":
            assert a[i] == b[j], "M must align equal characters"; i += 1; j += 1
        elif op == "S":
            assert a[i] != b[j], "S must align different characters"; i += 1; j += 1; cost += 1
        elif op == "D":
            i += 1; cost += 1
        elif op == "I":
            j += 1; cost += 1
        else:
            raise AssertionError("ops must be M, S, D or I")
    assert i == len(a) and j == len(b), "the alignment must consume both strings"
    return cost
d, ops = edit_distance("kitten", "sitting")
assert d == 3 and apply("kitten", "sitting", ops) == 3
assert edit_distance("", "abc")[0] == 3 and edit_distance("abc", "abc")[0] == 0
def brute_ed(a, b):
    if not a: return len(b)
    if not b: return len(a)
    return min(brute_ed(a[1:], b) + 1, brute_ed(a, b[1:]) + 1, brute_ed(a[1:], b[1:]) + (a[0] != b[0]))
for _ in range(40):
    a = "".join(rng.choice("acgt") for _ in range(rng.randint(0, 6)))
    b = "".join(rng.choice("acgt") for _ in range(rng.randint(0, 6)))
    d, ops = edit_distance(a, b)
    assert d == brute_ed(a, b), f"edit_distance({a!r}, {b!r}) should be {brute_ed(a, b)}"
    assert apply(a, b, ops) == d, "the backtrace must cost exactly the distance"
def brute_lis(a):
    best = [1] * len(a)
    for i in range(len(a)):
        for j in range(i):
            if a[j] < a[i]: best[i] = max(best[i], best[j] + 1)
    return max(best, default=0)
assert lis_length([]) == 0 and lis_length([5, 5, 5]) == 1, "LIS is strictly increasing"
for _ in range(40):
    a = [rng.randint(0, 30) for _ in range(rng.randint(1, 40))]
    assert lis_length(a) == brute_lis(a)
big = [rng.random() for _ in range(200000)]
assert lis_length(sorted(big)) == 200000, "lis_length must run in O(n log n)"
for _ in range(15):
    S, V, T = rng.randint(2, 3), rng.randint(2, 3), rng.randint(1, 5)
    def dist(k):
        w = [rng.random() + 0.05 for _ in range(k)]; z = sum(w)
        return [math.log(x / z) for x in w]
    lp = dist(S); lA = [dist(S) for _ in range(S)]; lB = [dist(V) for _ in range(S)]
    obs = [rng.randrange(V) for _ in range(T)]
    def score(p):
        return lp[p[0]] + lB[p[0]][obs[0]] + sum(lA[p[t - 1]][p[t]] + lB[p[t]][obs[t]] for t in range(1, T))
    best = max(itertools.product(range(S), repeat=T), key=score)
    path, lpv = viterbi(lp, lA, lB, obs)
    assert len(path) == T, "the path must have one state per observation"
    assert abs(lpv - score(best)) < 1e-9, "viterbi must return the log-probability of the best path"
    assert abs(score(path) - lpv) < 1e-9, "the returned path must achieve the returned score"
print("all good")
