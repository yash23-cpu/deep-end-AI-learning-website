import numpy as np
docs = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10]]
T, I = pack_sequences(docs, 4, 0)
assert T.tolist() == [[1, 2, 3, 0], [4, 5, 0, 6], [7, 8, 9, 0]], "documents are joined with EOS and chopped into rows; the remainder is dropped"
assert I.tolist() == [[0, 0, 0, 0], [1, 1, 1, 2], [2, 2, 2, 2]], "each EOS belongs to the document it ends"
M = document_mask(I[1])
assert M.dtype == bool and M.tolist() == [[True, False, False, False], [True, True, False, False], [True, True, True, False], [False, False, False, True]]
rng = np.random.default_rng(1)
L = rng.normal(size=(6, 5)); t = rng.integers(0, 5, 6); m = np.array([1, 1, 0, 1, 0, 1], float)
loss, g = masked_xent(L, t, m)
lp = L - np.log(np.exp(L).sum(1, keepdims=True))
assert np.isclose(loss, -(lp[[0, 1, 3, 5], t[[0, 1, 3, 5]]]).mean()), "average only over unmasked positions"
assert np.allclose(g[2], 0) and np.allclose(g[4], 0)
num = np.zeros_like(L); e = 1e-6
for i in range(6):
    for j in range(5):
        Lp = L.copy(); Lp[i, j] += e; Lm = L.copy(); Lm[i, j] -= e
        num[i, j] = (masked_xent(Lp, t, m)[0] - masked_xent(Lm, t, m)[0]) / (2 * e)
assert np.allclose(g, num, atol=1e-6), "gradient checks against finite differences"
# gradient accumulation with uneven micro-batches (padding/masks make token counts differ)
W = rng.normal(size=(4, 5)) * 0.1
X = rng.normal(size=(30, 4)); Y = rng.integers(0, 5, 30); MK = (rng.random(30) < 0.7).astype(float)
def grad(Xb, Yb, Mb):
    _, gl = masked_xent(Xb @ W, Yb, Mb); return Xb.T @ gl
full = grad(X, Y, MK)
parts = [(0, 7), (7, 20), (20, 30)]
gs = [grad(X[a:b], Y[a:b], MK[a:b]) for a, b in parts]; ns = [MK[a:b].sum() for a, b in parts]
assert np.allclose(combine_microbatch_grads(gs, ns), full), "weighting by token count reproduces the full-batch gradient"
assert not np.allclose(sum(gs) / 3, full), "a plain average of micro-batch gradients is biased"
# bfloat16
assert bf16_round(np.float32(1.0)) == 1.0 and bf16_round(np.float32(3.0)) == 3.0
assert bf16_round(np.float32(1 + 2 ** -8)) == 1.0, "exact ties round to even"
assert bf16_round(np.float32(1 + 3 * 2 ** -8)) == np.float32(1 + 2 ** -6)
assert bf16_round(np.float32(1 + 2 ** -8 + 2 ** -12)) == np.float32(1 + 2 ** -7), "above the tie rounds up"
assert bf16_round(np.float32(-1 - 3 * 2 ** -8)) == np.float32(-1 - 2 ** -6)
v = rng.normal(size=1000).astype(np.float32); r = bf16_round(v)
assert r.dtype == np.float32 and np.all(np.abs(r - v) <= np.abs(v) * 2 ** -8 + 1e-30), "relative error at most 2^-8"
assert bf16_accumulate(1.0, 0.001, 1000) == 1.0, "small updates vanish entirely in bf16: weight stagnation"
assert abs(bf16_accumulate(0.0, 0.001, 100) - 0.1) < 0.01
assert train_flops(1e9, 2e10) == 1.2e20
print("all good")
