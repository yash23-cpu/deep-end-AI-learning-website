import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=50) * 30
m, l = online_softmax_stats(x)
assert np.isclose(m, x.max()) and np.isclose(l, np.exp(x - x.max()).sum()), "one pass gives the max and the normaliser"
assert np.isfinite(online_softmax_stats(np.array([1000.0, 999.0, 1001.0]))[1]), "no overflow"
o1, o2 = rng.normal(size=3), rng.normal(size=3)
m3, l3, o3 = merge_states((np.float64(2.0), np.float64(3.0), o1), (np.float64(5.0), np.float64(1.0), o2))
w1, w2 = 3 * np.exp(-3.0), 1.0
assert np.isclose(m3, 5) and np.isclose(l3, w1 + w2) and np.allclose(o3, (w1 * o1 + w2 * o2) / (w1 + w2))
e = (np.float64(-np.inf), np.float64(0.0), np.zeros(3))
assert np.allclose(merge_states(e, (np.float64(1.0), np.float64(2.0), o1))[2], o1), "an empty state is the identity"
T, d = 37, 8
Q, K, V = rng.normal(size=(T, d)), rng.normal(size=(T, d)), rng.normal(size=(T, 5))
for causal in (False, True):
    ref = naive_attention(Q, K, V, causal)
    for Bq, Bk in [(8, 8), (5, 16), (37, 37), (1, 3)]:
        assert np.allclose(tiled_attention(Q, K, V, Bq, Bk, causal), ref), (causal, Bq, Bk)
Qb = Q * 100
assert np.allclose(tiled_attention(Qb, K, V, 8, 8), naive_attention(Qb, K, V)), "stable with large logits"
biggest = [0]
class Spy(np.ndarray):
    def __matmul__(self, other):
        out = np.ndarray.__matmul__(self, other)
        if getattr(out, "ndim", 0) == 2: biggest[0] = max(biggest[0], out.shape[0] * out.shape[1])
        return out
tiled_attention(Q.view(Spy), K.view(Spy), V.view(Spy), 8, 8)
assert biggest[0] <= 64, "never form a score block larger than Bq x Bk (here 8 x 8), let alone the full T x T matrix"
qv = rng.normal(size=d); Kd, Vd = rng.normal(size=(100, d)), rng.normal(size=(100, 6))
ref = naive_attention(qv[None], Kd, Vd)[0]
for sp in (1, 3, 7):
    assert np.allclose(split_kv_decode(qv, Kd, Vd, sp), ref), "split-K decoding merges partial softmaxes exactly"
print("all good")
