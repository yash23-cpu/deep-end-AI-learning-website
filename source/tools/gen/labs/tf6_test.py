import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=(10, 6)); Wg = rng.normal(size=(6, 4))
idx, w, probs = topk_router(x, Wg, 2)
L = x @ Wg
assert idx.shape == (10, 2) and np.all(idx[:, 0] == L.argmax(1)) and np.all(L[np.arange(10), idx[:, 0]] >= L[np.arange(10), idx[:, 1]])
assert np.allclose(w.sum(1), 1) and np.all(w[:, 0] >= w[:, 1]), "renormalise over the chosen experts"
assert np.allclose(w[:, 0] / w[:, 1], np.exp(L[np.arange(10), idx[:, 0]] - L[np.arange(10), idx[:, 1]]))
assert np.allclose(probs.sum(1), 1)
E = 4
pu = np.full((8, E), 0.25); t1 = np.array([0, 1, 2, 3, 0, 1, 2, 3])
assert np.isclose(switch_aux_loss(pu, t1), 1.0), "balanced routing gives the minimum value 1"
pc = np.tile([0.97, 0.01, 0.01, 0.01], (8, 1))
assert np.isclose(switch_aux_loss(pc, np.zeros(8, int)), 4 * 0.97), "collapse onto one expert is penalised"
s = capacity_dispatch(np.array([0, 0, 1, 0, 2, 0, 1]), 3, 2)
assert s.tolist() == [0, 1, 0, -1, 0, -1, 1], "first come first served; overflow tokens are dropped (-1)"
experts = [(rng.normal(size=(6, 8)), rng.normal(size=(8, 5))) for _ in range(4)]
y = moe_forward(x, Wg, experts, 2)
ref = np.zeros((10, 5))
for t in range(10):
    for j in range(2):
        W1, W2 = experts[idx[t, j]]; ref[t] += w[t, j] * (np.maximum(x[t] @ W1, 0) @ W2)
assert np.allclose(y, ref)
y1 = moe_forward(x, Wg, experts, 1)
assert np.allclose(y1[0], np.maximum(x[0] @ experts[idx[0, 0]][0], 0) @ experts[idx[0, 0]][1]), "top-1 uses weight 1"
a = rng.uniform(0.5, 1.0, size=(13, 3)); b = rng.normal(size=(13, 3))
h = linear_recurrence(a, b)
assert np.isclose(h[1, 0], a[1, 0] * b[0, 0] + b[1, 0])
for T in (1, 2, 5, 8, 13):
    hs, r = parallel_scan(a[:T], b[:T])
    assert np.allclose(hs, linear_recurrence(a[:T], b[:T])), T
    assert r == int(np.ceil(np.log2(T))) if T > 1 else r == 0, "the scan needs ceil(log2 T) rounds"
e1, e2, e3 = [(rng.normal(), rng.normal()) for _ in range(3)]
lhs = combine(combine(e1, e2), e3); rhs = combine(e1, combine(e2, e3))
assert np.allclose(lhs, rhs), "the operator must be associative, or the parallel scan is wrong"
print("all good")
