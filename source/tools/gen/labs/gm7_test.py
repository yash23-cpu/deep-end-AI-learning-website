import numpy as np
rng = np.random.default_rng(0)
A = rng.normal(size=(4, 4)); S = A @ A.T + 0.1 * np.eye(4)
R = sqrtm_psd(S); assert np.allclose(R @ R, S) and np.allclose(R, R.T)
assert np.isclose(frechet_distance(np.zeros(1), np.eye(1) * 4.0, np.ones(1) * 3, np.eye(1) * 9.0), 9 + 1), "in 1-D the Frechet distance is (m1-m2)^2 + (s1-s2)^2"
d1, d2 = np.array([1.0, 4.0, 9.0]), np.array([4.0, 1.0, 1.0])
assert np.isclose(frechet_distance(np.zeros(3), np.diag(d1), np.zeros(3), np.diag(d2)), np.sum((np.sqrt(d1) - np.sqrt(d2)) ** 2))
B = rng.normal(size=(4, 4)); S2 = B @ B.T + 0.1 * np.eye(4); m1, m2 = rng.normal(size=4), rng.normal(size=4)
f = frechet_distance(m1, S, m2, S2)
assert f > 0 and np.isclose(f, frechet_distance(m2, S2, m1, S)), "symmetric"
assert abs(frechet_distance(m1, S, m1, S)) < 1e-8
small = [fid_from_features(rng.normal(size=(50, 8)), rng.normal(size=(50, 8))) for _ in range(20)]
big = [fid_from_features(rng.normal(size=(2000, 8)), rng.normal(size=(2000, 8))) for _ in range(5)]
assert np.mean(small) > 5 * np.mean(big) > 0, "FID is biased upward at small sample sizes: compare only at equal n"
P = np.eye(10)[rng.integers(0, 10, 5000)]
assert abs(inception_score(P) - 10) < 0.1, "confident and evenly spread over 10 classes gives IS near 10"
assert np.isclose(inception_score(np.tile(np.eye(10)[3], (100, 1))), 1.0), "all one class gives IS 1"
assert np.isclose(inception_score(np.full((100, 10), 0.1)), 1.0), "unconfident predictions give IS 1"
centers = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], float)
real = centers[rng.integers(0, 4, 800)] + rng.normal(size=(800, 2))
dropped = centers[rng.integers(0, 2, 800)] + rng.normal(size=(800, 2))
blurry = centers[rng.integers(0, 4, 800)] + 3 * rng.normal(size=(800, 2))
p1, r1 = precision_recall(real, dropped)
p2, r2 = precision_recall(real, blurry)
p3, r3 = precision_recall(real, centers[rng.integers(0, 4, 800)] + rng.normal(size=(800, 2)))
assert p1 > 0.9 and r1 < 0.6, "mode dropping: high precision, low recall"
assert p2 < 0.6 and r2 > 0.8, "blurry samples: low precision, high recall"
assert p3 > 0.9 and r3 > 0.9
train = rng.normal(size=(300, 16))
gen = np.vstack([train[:30] + 0.01 * rng.normal(size=(30, 16)), rng.normal(size=(170, 16))])
assert abs(copy_fraction(gen, train) - 0.15) < 0.02, "near-copies of training points are flagged; fresh samples are not"
print("all good")
