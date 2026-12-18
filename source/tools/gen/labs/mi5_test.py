import numpy as np
rng = np.random.default_rng(0)
P = {"W1": rng.normal(size=(12, 6)) / np.sqrt(6), "W2": rng.normal(size=(8, 12)) / np.sqrt(12), "u": rng.normal(size=8)}
xc, xr = rng.normal(size=6), rng.normal(size=6)
m, c = run(P, xc)
assert np.isclose(m, P["u"] @ np.tanh(P["W2"] @ np.maximum(P["W1"] @ xc, 0)))
m2, c2 = run(P, xc, {("a1", 3): 5.0})
assert c2["a1"][3] == 5.0 and not np.isclose(m2, m), "a patched activation propagates downstream"
ap2 = activation_patching(P, xc, xr, "a2")
assert np.isclose(patch_set(P, xc, xr, [("a2", i) for i in range(8)]), 1.0), "patching a whole layer restores the clean metric"
assert np.isclose(ap2.sum(), 1.0), "the metric is linear in a2, so single-unit effects add up"
assert np.allclose(attribution_patching(P, xc, xr, "a2"), ap2), "where the metric is linear, attribution patching is exact"
g = grad_metric(P, xr)
e = 1e-6
m0 = run(P, xr)[0]
for i in (0, 5):
    a1 = run(P, xr)[1]["a1"].copy()
    num = (run(P, xr, {("a1", i): a1[i] + e})[0] - m0) / e
    assert abs(num - g["a1"][i]) < 1e-4, "backpropagate through tanh by hand"
ap1, at1 = activation_patching(P, xc, xr, "a1"), attribution_patching(P, xc, xr, "a1")
assert np.corrcoef(ap1, at1)[0, 1] > 0.9 and not np.allclose(ap1, at1, atol=0.05), "through a nonlinearity it is only a first-order approximation"
xn = xc + 0.05 * rng.normal(size=6)
assert np.corrcoef(activation_patching(P, xc, xn, "a1"), attribution_patching(P, xc, xn, "a1"))[0, 1] > 0.999, "and a very good one for small differences"
OR = {"W1": np.eye(2), "W2": np.array([[10.0, 10.0]]), "u": np.array([1.0])}
clean, corr = np.array([1.0, 1.0]), np.array([0.0, 0.0])
den = activation_patching(OR, clean, corr, "a1", "denoise")
noi = activation_patching(OR, clean, corr, "a1", "noise")
assert np.all(den > 0.99), "either unit alone is sufficient"
assert np.all(noi < 0.01), "neither unit alone is necessary"
assert patch_set(OR, clean, corr, [("a1", 0), ("a1", 1)], "noise") > 0.99, "only removing both breaks it: redundancy hides from single-unit ablation"
print("all good")
