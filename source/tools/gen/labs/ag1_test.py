import numpy as np
assert tokenize("Attention, is ALL you-need!") == ["attention", "is", "all", "you", "need"]
docs = [tokenize(t) for t in [
    "the cat sat on the mat",
    "dogs and cats living together",
    "the transformer uses attention attention attention",
    "attention is all you need",
    "a very long document about many things that mentions attention once among a great many other words",
]]
s = bm25_scores(["attention"], docs)
assert s[0] == 0 and s[1] == 0, "documents without the term score zero"
assert s[2] > s[3] > s[4] > 0, "more occurrences and shorter documents score higher"
N, n = 5, 3
idf = np.log((N - n + 0.5) / (n + 0.5) + 1)
tf, dl, avg = 1, 5, np.mean([len(d) for d in docs])
assert np.isclose(s[3], idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * dl / avg))), "use the Lucene BM25 formula given in the prompt"
s0 = bm25_scores(["attention"], docs, b=0.0)
assert np.isclose(s0[3], s0[4]), "with b = 0 there is no length normalisation"
s_sat = [bm25_scores(["x"], [["x"] * t + ["y"] * (10 - t), ["y"] * 10])[0] for t in (1, 2, 5, 9)]
assert all(np.diff(s_sat) > 0) and s_sat[-1] < 2.5 * np.log((2 - 1 + 0.5) / 1.5 + 1) + 1e-9, "term frequency saturates at (k1 + 1) * idf"
rng = np.random.default_rng(0)
D = rng.standard_normal((20, 8))
q = D[7] * 3.0
ds = dense_scores(q, D)
assert np.argmax(ds) == 7 and np.isclose(ds[7], 1.0), "cosine similarity ignores scale"
assert recall_at_k([3, 1, 4, 5, 9], [1, 9, 2], 3) == 1 / 3
assert recall_at_k([3, 1, 4, 5, 9], [1, 9, 2], 5) == 2 / 3
assert np.isclose(mrr([[3, 1, 4], [2, 7, 8], [5, 6, 0]], [{1}, {2}, {9}]), (0.5 + 1 + 0) / 3), "a query with no relevant result contributes zero"
assert np.isclose(average_precision([1, 2, 3, 4], {1, 3}), (1 + 2 / 3) / 2)
g = {"a": 3, "b": 2, "c": 1}
assert np.isclose(ndcg_at_k(["a", "b", "c"], g, 3), 1.0)
v = ndcg_at_k(["c", "b", "a"], g, 3)
assert np.isclose(v, (1 + 2 / np.log2(3) + 3 / 2) / (3 + 2 / np.log2(3) + 1 / 2))
assert ndcg_at_k(["x", "a"], g, 1) == 0.0
print("all good")
