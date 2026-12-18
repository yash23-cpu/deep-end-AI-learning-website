import numpy as np
rng = np.random.default_rng(0)
V, d, dh = 12, 16, 4
W_E = rng.normal(size=(V, d)) / np.sqrt(d)
W_U = rng.normal(size=(d, V))
def head():
    return tuple(rng.normal(size=s) / np.sqrt(d) for s in [(d, dh), (d, dh), (d, dh), (dh, d)])
layers = [[head(), head()], [head()]]
toks = rng.integers(0, V, 7)
X = W_E[toks]
out, A = attn_head(X, *layers[0][0])
assert np.allclose(A.sum(1), 1) and np.allclose(np.triu(A, 1), 0), "causal attention"
assert np.allclose(out[0], X[0] @ layers[0][0][2] @ layers[0][0][3]), "the first position can only attend to itself"
logits, cache = run_attn_only(toks, W_E, layers, W_U)
assert logits.shape == (7, V)
r1 = cache[("resid", 0)]
assert np.allclose(r1, X + cache[(0, 0)] + cache[(0, 1)]), "heads in a layer read the same residual stream and add to it"
tg = rng.integers(0, V, 7)
dla = direct_logit_attribution(cache, W_U, tg)
assert set(dla) == {"embed", (0, 0), (0, 1), (1, 0)}
total = sum(dla.values())
assert np.allclose(total, logits[np.arange(7), tg]), "with no layer norm, the logit is exactly the sum of the components' direct contributions"
ll = logit_lens(cache, W_U, 2)
assert len(ll) == 3 and np.allclose(ll[-1], logits) and np.allclose(ll[0], W_E[toks] @ W_U)
Wv, Wo, Wq, Wk = layers[0][0][2], layers[0][0][3], layers[0][0][0], layers[0][0][1]
assert np.allclose(ov_circuit(W_E, Wv, Wo, W_U), W_E @ Wv @ Wo @ W_U) and ov_circuit(W_E, Wv, Wo, W_U).shape == (V, V)
Q = qk_circuit(W_E, Wq, Wk)
assert np.isclose(Q[toks[3], toks[1]], (X[3] @ Wq) @ (X[1] @ Wk)), "entry [i, j] is the score of query token i on key token j, before scaling"
assert np.isclose(copying_score(np.eye(5)), 1) and np.isclose(copying_score(-np.eye(5)), -1)
assert abs(copying_score(np.array([[0, 1], [-1, 0.0]]))) < 1e-12, "a rotation neither copies nor suppresses"
W_Ec = np.eye(V, d)
Wv_c = np.eye(d, dh); Wo_c = np.eye(dh, d)
W_Uc = np.eye(d, V)
assert copying_score(ov_circuit(W_Ec, Wv_c, Wo_c, W_Uc)) > 0.99, "a head that moves token identity unchanged copies"
assert copying_score(ov_circuit(W_E, Wv, Wo, W_U)) < 0.9
print("all good")
