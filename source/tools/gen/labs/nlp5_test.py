import numpy as np
rng = np.random.default_rng(0)
toks = rng.integers(5, 1000, size=(50, 200))
inp, lab = mlm_mask(toks, np.random.default_rng(1), 4, 1000)
sel = lab != -100
assert abs(sel.mean() - 0.15) < 0.01, "select 15% of positions"
assert np.all(lab[sel] == toks[sel]) and np.all(inp[~sel] == toks[~sel]), "labels only at selected positions; unselected inputs unchanged"
fr_mask = np.mean(inp[sel] == 4); fr_same = np.mean(inp[sel] == toks[sel])
assert abs(fr_mask - 0.8) < 0.03 and abs(fr_same - 0.1) < 0.03, f"80% [MASK], 10% random, 10% unchanged: {fr_mask:.3f}, {fr_same:.3f}"
M = attention_mask([3, 5], 5, causal=True)
assert M.shape == (2, 5, 5) and M[0, 4, 2] == 0 and M[0, 4, 3] == -np.inf and M[1, 1, 2] == -np.inf and M[1, 4, 4] == 0, "padding and causal masks combine"
assert np.all(attention_mask([3, 5], 5, causal=False)[0, 0, :3] == 0), "without the causal mask, position 0 may attend to later real tokens"
H = rng.normal(size=(2, 4, 3))
assert np.allclose(masked_mean_pool(H, [2, 4]), np.stack([H[0, :2].mean(0), H[1].mean(0)])), "average over real tokens only"
assert abs(perplexity(np.log([0.5, 0.25])) - np.sqrt(8)) < 1e-12, "perplexity is exp of the mean negative log-likelihood"
X, y = make_windows([1, 2, 3, 4, 5], 2)
assert X.tolist() == [[1, 2], [2, 3], [3, 4]] and y.tolist() == [3, 4, 5]
P = init_lm(6, 2, 3, 5, 0)
Xs, ys = make_windows(rng.integers(0, 6, 30), 2)
L, G = lm_loss_grad(P, Xs, ys)
for name in ["E", "W1", "b1", "W2", "b2"]:
    A = P[name]; i = tuple(0 for _ in A.shape)
    if name == "E": i = (int(Xs[0, 0]), 1)
    old = A[i]; A[i] = old + 1e-6; lp = lm_loss_grad(P, Xs, ys)[0]; A[i] = old - 1e-6; lm = lm_loss_grad(P, Xs, ys)[0]; A[i] = old
    assert abs((lp - lm) / 2e-6 - G[name][i]) < 1e-6, f"gradient for {name}"
V = 8
r = np.random.default_rng(3)
T = r.dirichlet(np.full(V, 0.3), size=(V, V))
cum = T.cumsum(axis=2)
def sample(n, rr):
    s = [0, 1]; u = rr.random(n)
    for i in range(n - 2): s.append(min(int(np.searchsorted(cum[s[-2], s[-1]], u[i])), V - 1))
    return np.array(s)
tr = sample(4000, r); va = sample(2000, np.random.default_rng(9))
Hrate = -np.mean([np.log(T[va[i - 2], va[i - 1], va[i]]) for i in range(2, len(va))])
P2 = train_lm(tr, V, 2, 8, 32, 150, 0.03, 0)
Xv, yv = make_windows(va, 2)
L2 = lm_loss_grad(P2, Xv, yv)[0]
assert L2 - Hrate < 0.1, f"the neural trigram model should come within 0.1 nats of the source's entropy rate ({Hrate:.3f}): {L2:.3f}"
P1 = train_lm(tr, V, 1, 8, 32, 100, 0.03, 0)
Xv1, yv1 = make_windows(va, 1)
assert lm_loss_grad(P1, Xv1, yv1)[0] > Hrate + 0.3, "with one token of context it cannot: the source is second-order"
print("all good")
