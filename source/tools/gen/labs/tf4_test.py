import numpy as np
rng = np.random.default_rng(0)
T, d, H = 7, 16, 4; dh = d // H
x = rng.normal(size=(T, d))
Wq, Wk, Wv = (rng.normal(size=(d, d)) / 4 for _ in range(3))
def ref(x, Wq, Wk, Wv, H):
    out = []
    for h in range(H):
        sl = slice(h * dh, (h + 1) * dh)
        Q, K, V = x @ Wq[:, sl], x @ Wk[:, sl], x @ Wv[:, sl]
        S = Q @ K.T / np.sqrt(dh); S[np.triu_indices(T, 1)] = -np.inf
        P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); out.append(P @ V)
    return np.concatenate(out, 1)
assert np.allclose(gqa_attention(x, Wq, Wk, Wv, H, H), ref(x, Wq, Wk, Wv, H)), "with n_kv = n_heads GQA is ordinary multi-head attention"
Wk1, Wv1 = Wk[:, :dh], Wv[:, :dh]
o = gqa_attention(x, Wq, Wk1, Wv1, H, 1)
assert np.allclose(o, ref(x, Wq, np.tile(Wk1, H), np.tile(Wv1, H), H)), "with n_kv = 1 every query head shares one key/value head (MQA)"
Wk2, Wv2 = Wk[:, :2 * dh], Wv[:, :2 * dh]
o2 = gqa_attention(x, Wq, Wk2, Wv2, H, 2)
assert np.allclose(o2, ref(x, Wq, np.concatenate([Wk2[:, :dh]] * 2 + [Wk2[:, dh:]] * 2, 1), np.concatenate([Wv2[:, :dh]] * 2 + [Wv2[:, dh:]] * 2, 1), H)), "heads 0,1 share kv group 0; heads 2,3 share group 1"
c = KVCache(); Q, K, V = x @ Wq[:, :dh], x @ Wk[:, :dh], x @ Wv[:, :dh]
outs = np.array([c.step(Q[t], K[t], V[t]) for t in range(T)])
assert np.allclose(outs, ref(x, Wq[:, :dh], Wk[:, :dh], Wv[:, :dh], 1)), "incremental decoding with a cache equals full causal attention"
assert len(c.K) == T
assert kv_cache_bytes(32, 8, 128, 8192, 1) == 1073741824, "Llama-3-8B-like: 1 GiB of cache per 8k-token sequence in bf16"
assert kv_cache_bytes(32, 32, 128, 8192, 1) == 4 * 1073741824
W = rng.normal(size=(64, 32)); W[:, 3] *= 10; W[:, 5] = 0
q, s = quantize_int8(W, axis=0)
assert q.dtype == np.int8 and s.shape == (1, 32) and np.abs(q).max() <= 127
Wd = dequantize(q, s)
assert np.all(np.abs(Wd - W) <= s / 2 + 1e-12), "error at most half a quantisation step"
assert np.allclose(Wd[:, 5], 0)
assert np.all(np.abs(q).max(axis=0)[np.arange(32) != 5] == 127), "absmax maps to 127"
qt, st = quantize_int8(W, axis=None)
assert np.abs(Wd - W).mean() < np.abs(dequantize(qt, st) - W).mean(), "per-channel scales beat a single tensor scale when one column is an outlier"
p = np.array([0.5, 0.3, 0.15, 0.05]); qd = np.array([0.25, 0.25, 0.25, 0.25])
assert np.allclose(residual_dist(p, qd), [0.25 / 0.3, 0.05 / 0.3, 0, 0])
assert np.isclose(acceptance_rate(p, qd), 0.25 + 0.25 + 0.15 + 0.05)
r2 = np.random.default_rng(3); N = 20000; cnt = np.zeros(4); acc = 0
for _ in range(N):
    t, a = spec_sample_one(p, qd, r2); cnt[t] += 1; acc += a
assert np.abs(cnt / N - p).max() < 0.015, "speculative sampling must reproduce the target distribution exactly"
assert abs(acc / N - 0.7) < 0.015
assert np.isclose(expected_tokens(0.8, 4), (1 - 0.8 ** 5) / 0.2) and expected_tokens(1, 4) == 5
print("all good")
