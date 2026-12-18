import numpy as np
toks = "a b a c".split()
C = cooccurrence(toks, ["a", "b", "c"], 1)
assert C.tolist() == [[0, 2, 1], [2, 0, 0], [1, 0, 0]], "symmetric window counts"
P = ppmi(np.array([[0, 4.0], [4.0, 2.0]]))
assert abs(P[0, 1] - np.log((4 / 10) / ((4 / 10) * (6 / 10)))) < 1e-12 and P[1, 1] == 0 and P[0, 0] == 0, "PPMI: clip negative PMI and treat zero counts as 0"
rng = np.random.default_rng(0)
v = rng.normal(size=5); up = rng.normal(size=5); Un = rng.normal(size=(3, 5))
L, dv, du, dU = sgns_loss_grad(v, up, Un)
def num(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        e = np.zeros_like(x); e[i] = h; g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g
assert np.allclose(dv, num(lambda z: sgns_loss_grad(z, up, Un)[0], v), atol=1e-7), "dv"
assert np.allclose(du, num(lambda z: sgns_loss_grad(v, z, Un)[0], up), atol=1e-7), "du_pos"
assert np.allclose(dU, num(lambda z: sgns_loss_grad(v, up, z)[0], Un), atol=1e-7), "dU_neg"
groups = [["cat", "dog", "horse", "cow"], ["red", "green", "blue", "pink"], ["run", "walk", "swim", "jump"]]
vocab = [w for g in groups for w in g]
idx = {w: i for i, w in enumerate(vocab)}
corpus = []
for _ in range(600):
    g = groups[rng.integers(3)]
    corpus += list(rng.choice(g, 5))
C = cooccurrence(corpus, vocab, 2)
E = svd_embeddings(ppmi(C), 3)
S = cosine_sim(E)
same = np.mean([S[idx[a], idx[b]] for g in groups for a in g for b in g if a != b])
diff = np.mean([S[idx[a], idx[b]] for g1 in groups for g2 in groups if g1 is not g2 for a in g1 for b in g2])
assert same > diff + 0.5, f"PPMI-SVD embeddings should cluster by co-occurrence group: {same:.2f} vs {diff:.2f}"
ids = [idx[w] for w in corpus]
pairs = [(ids[i], ids[j]) for i in range(len(ids)) for j in range(max(0, i - 2), min(len(ids), i + 3)) if j != i][:6000]
freq = np.bincount(ids, minlength=len(vocab)) ** 0.75; noise = freq / freq.sum()
Win, Wout = train_sgns(pairs, len(vocab), 8, 3, 0.05, 2, 1, noise)
S2 = cosine_sim(Win)
same2 = np.mean([S2[idx[a], idx[b]] for g in groups for a in g for b in g if a != b])
diff2 = np.mean([S2[idx[a], idx[b]] for g1 in groups for g2 in groups if g1 is not g2 for a in g1 for b in g2])
assert same2 > diff2 + 0.3, f"skip-gram embeddings should cluster too: {same2:.2f} vs {diff2:.2f}"
vv = ["man", "woman", "king", "queen", "apple"]
Em = np.array([[1, 0, 0.1], [1, 1, 0.1], [0, 0, 1.0], [0, 1, 1.0], [0.3, -0.2, -1.0]]) + np.array([2, 0, 0])
assert analogy(Em, vv, "man", "woman", "king") == "queen", "b - a + c, excluding the query words"
print("all good")
