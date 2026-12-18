import numpy as np
t = list(range(10))
c = chunk(t, 4, 1)
assert c == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]], c
assert chunk(t, 4, 0) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
assert chunk(list(range(3)), 5, 2) == [[0, 1, 2]], "a short document is one chunk"
cc = chunk(list(range(100)), 16, 4)
assert sorted(set(x for ch in cc for x in ch)) == list(range(100)) and all(len(ch) <= 16 for ch in cc)
r = rrf([["a", "b", "c"], ["c", "a", "d"]], k=60)
assert r[0] == "a" and set(r) == {"a", "b", "c", "d"}
assert r.index("c") < r.index("b"), "appearing in both lists beats a single second place"
assert rrf([["x", "y"], ["y", "x"]]) == ["x", "y"], "break ties by id"
rng = np.random.default_rng(0)
q = np.array([1.0, 0, 0, 0])
D = np.array([[1, 0.10, 0, 0], [1, 0.11, 0, 0], [1, 0.12, 0, 0], [0.8, 0, 0.6, 0], [0.7, 0, 0, 0.7]])
assert mmr(q, D, 1.0, 3) == [0, 1, 2], "lambda = 1 is pure relevance"
m = mmr(q, D, 0.5, 3)
assert m[0] == 0 and 3 in m and 4 in m, "lambda < 1 trades relevance for diversity: skip the near-duplicates"
assert len(set(mmr(q, D, 0.3, 5))) == 5
assert pack_context([0.9, 0.8, 0.7, 0.6], [500, 400, 200, 100], 800) == [0, 2, 3], "skip what does not fit, keep going"
assert pack_context([0.1, 0.2], [10, 10], 5) == []
assert edges_first([1, 2, 3, 4, 5]) == [1, 3, 5, 4, 2], "best at the start, second best at the end, weakest in the middle"
assert edges_first(["a", "b"]) == ["a", "b"]
V = 6
p_lm = np.full(V, 1 / V)
p = knn_lm(p_lm, [1.0, 1.0, 50.0], [2, 2, 4], lam=0.5)
assert np.isclose(p.sum(), 1.0)
assert np.isclose(p[2], 0.5 + 0.5 / V, atol=1e-6), "two close neighbours vote for token 2"
assert np.isclose(p[4], 0.5 / V, atol=1e-6), "a distant neighbour gets almost no weight"
p2 = knn_lm(p_lm, [1000.0, 1001.0], [0, 1], lam=0.25, temp=1.0)
assert np.isclose(p2[0], 0.25 / (1 + np.exp(-1)) + 0.75 / V), "subtract the minimum distance before exponentiating"
print("all good")
