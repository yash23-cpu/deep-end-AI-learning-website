import numpy as np
rng = np.random.default_rng(0)
planes = rng.standard_normal((4000, 16))
u = rng.standard_normal(16)
w = rng.standard_normal(16)
w -= (w @ u) / (u @ u) * u
for theta in (0.3, 1.0, 2.0):
    v = np.cos(theta) * u / np.linalg.norm(u) + np.sin(theta) * w / np.linalg.norm(w)
    S = lsh_signatures(np.stack([u, v]), planes)
    assert S.shape == (2, 4000) and set(np.unique(S)) <= {0, 1}
    emp = np.mean(S[0] == S[1])
    assert abs(emp - lsh_collision_prob(theta)) < 0.03, "random hyperplanes agree with probability 1 - theta / pi"
centres = rng.standard_normal((16, 12)) * 4
X = np.concatenate([c + rng.standard_normal((150, 12)) for c in centres])
Qs = X[rng.choice(len(X), 40, replace=False)] + 0.3 * rng.standard_normal((40, 12))
C, lists = ivf_build(X, 16, np.random.default_rng(1))
assert C.shape == (16, 12) and sum(len(l) for l in lists) == len(X), "every vector belongs to exactly one list"
def recall(nprobe):
    r, scanned = 0, 0
    for q in Qs:
        exact = set(np.argsort(((X - q) ** 2).sum(1))[:10])
        got, n = ivf_search(q, X, C, lists, nprobe, 10)
        r += len(exact & set(got)) / 10
        scanned += n
    return r / len(Qs), scanned / len(Qs)
r1, n1 = recall(1)
r4, n4 = recall(4)
r16, n16 = recall(16)
assert np.isclose(r16, 1.0) and n16 == len(X), "probing every list is exact search"
assert r1 <= r4 <= r16 and n1 < n4 < n16, "more probes: higher recall, more work"
assert r1 > 0.6 and n1 < 0.2 * len(X), "one probe already finds most neighbours while scanning a small fraction"
cbs = pq_train(X, 4, 32, np.random.default_rng(2))
assert len(cbs) == 4 and cbs[0].shape == (32, 3)
codes = pq_encode(X, cbs)
assert codes.shape == (len(X), 4) and codes.max() < 32
recon = np.concatenate([cbs[i][codes[:, i]] for i in range(4)], axis=1)
q = Qs[0]
adc = pq_adc(q, codes, cbs)
assert np.allclose(adc, ((recon - q) ** 2).sum(1)), "ADC equals the distance to the reconstructed vector"
true = ((X - q) ** 2).sum(1)
assert np.corrcoef(adc, true)[0, 1] > 0.95
assert len(set(np.argsort(adc)[:50]) & set(np.argsort(true)[:10])) >= 8, "re-rank a short PQ list to recover the true neighbours"
B = 8
E = rng.standard_normal((B, 32))
l, a = info_nce(E, E, 0.05)
assert a == 1.0 and l < 0.01, "perfectly aligned pairs"
l2, _ = info_nce(np.ones((B, 4)), np.ones((B, 4)), 1.0)
assert np.isclose(l2, np.log(B)), "indistinguishable candidates give log B"
Qn = E / np.linalg.norm(E, axis=1, keepdims=True)
Pn = rng.standard_normal((B, 32)); Pn /= np.linalg.norm(Pn, axis=1, keepdims=True)
S = Qn @ Pn.T / 0.1
ref = np.mean([-S[i, i] + np.log(np.exp(S[i]).sum()) for i in range(B)])
assert np.isclose(info_nce(E, Pn * 3, 0.1)[0], ref), "normalise both sides, then softmax over in-batch candidates"
print("all good")
