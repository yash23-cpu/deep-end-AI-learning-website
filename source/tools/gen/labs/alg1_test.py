import random, ast
rng = random.Random(1)
s, inv = sort_count([3, 1, 2])
assert s == [1, 2, 3] and inv == 2
for n in [0, 1, 2, 7, 50]:
    a = [rng.randint(0, 20) for _ in range(n)]
    s, inv = sort_count(a)
    brute = sum(1 for i in range(n) for j in range(i + 1, n) if a[i] > a[j])
    assert s == sorted(a), "sort_count must sort"
    assert inv == brute, f"inversions: expected {brute}, got {inv}"
big = list(range(20000, 0, -1))
s, inv = sort_count(big)
assert inv == 20000 * 19999 // 2, "a reversed list has n(n-1)/2 inversions (and this must run in O(n log n))"
for _ in range(30):
    a = [rng.randint(-100, 100) for _ in range(rng.randint(1, 60))]
    k = rng.randrange(len(a))
    assert quickselect(a, k) == sorted(a)[k], "quickselect must return the k-th smallest (0-based)"
tree = ast.parse(__src__)
qs = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "quickselect"][0]
names = {n.func.id for n in ast.walk(qs) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
assert "sorted" not in names, "quickselect must not sort the whole list"
for _ in range(30):
    x, y = rng.randint(0, 10**40), rng.randint(0, 10**40)
    assert karatsuba(x, y) == x * y
print("all good")
