import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=(6, 16)); W1 = rng.normal(size=(16, 64)) / 4; W2 = rng.normal(size=(64, 16)) / 8
for P in (1, 2, 4, 8):
    shards = column_parallel(x, W1, P)
    assert len(shards) == P and np.allclose(np.concatenate(shards, 1), x @ W1)
    assert np.allclose(tp_mlp(x, W1, W2, P), gelu(x @ W1) @ W2), "column then row parallelism needs no communication between the two matmuls"
y, n = row_parallel(np.array_split(x, 2, axis=1), rng.normal(size=(16, 3)), 2)
assert n == 2
Wq, Wk, Wv, Wo = (rng.normal(size=(16, 16)) / 4 for _ in range(4))
def full_attn(x):
    return tp_attention(x, Wq, Wk, Wv, Wo, 4, 1)
T, d, H = 6, 16, 4; dh = 4; ref = np.zeros((T, d))
for h in range(H):
    sl = slice(h * dh, (h + 1) * dh)
    S = (x @ Wq[:, sl]) @ (x @ Wk[:, sl]).T / 2; S[np.triu_indices(T, 1)] = -np.inf
    A = np.exp(S - S.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
    ref[:, sl] = A @ (x @ Wv[:, sl])
ref = ref @ Wo
for P in (1, 2, 4):
    assert np.allclose(tp_attention(x, Wq, Wk, Wv, Wo, 4, P), ref), "splitting heads across ranks needs one all-reduce after the output projection"
assert np.isclose(gpipe_bubble(4, 4), 3 / 7) and np.isclose(gpipe_bubble(8, 64), 7 / 71)
for p, m in [(4, 4), (4, 16), (8, 32)]:
    ops = gpipe_schedule(p, m)
    assert len(ops) == 2 * p * m
    when = {(st, j, k): t for t, st, j, k in ops}
    assert len({(t, st) for t, st, _, _ in ops}) == len(ops), "a stage does one thing at a time"
    for st in range(1, p):
        for j in range(m):
            assert when[(st, j, "F")] > when[(st - 1, j, "F")], "a stage runs a forward only after the previous stage has"
            assert when[(st - 1, j, "B")] > when[(st, j, "B")], "and a backward only after the next stage has"
    assert np.isclose(schedule_bubble(ops, p), gpipe_bubble(p, m)), "the simulated schedule's idle fraction matches (p-1)/(m+p-1)"
Q, K, V = rng.normal(size=(24, 8)), rng.normal(size=(24, 8)), rng.normal(size=(24, 5))
S = Q @ K.T / np.sqrt(8); A = np.exp(S - S.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
for P in (1, 2, 3, 4):
    assert np.allclose(ring_attention(Q, K, V, P), A @ V), "rotating key/value blocks around a ring and merging softmax states is exact"
print("all good")
