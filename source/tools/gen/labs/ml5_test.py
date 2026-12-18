import numpy as np
rng = np.random.default_rng(9)
centers = np.array([[0, 0], [6, 0], [0, 6], [6, 6]], float)
X = np.vstack([c + rng.normal(size=(100, 2)) for c in centers])
C0 = kmeans_pp_init(X, 4, np.random.default_rng(0))
assert C0.shape == (4, 2) and all(any(np.allclose(c, x) for x in X) for c in C0), "k-means++ picks data points as initial centres"
hits = 0
for s in range(100):
    Ci = kmeans_pp_init(X, 4, np.random.default_rng(s))
    hits += len(set(sq_dists(Ci, centers).argmin(axis=1))) == 4
assert hits > 40, f"k-means++ should often seed one centre per cluster; did so {hits} times in 100 (uniform seeding manages about 9)"
C, lab, hist = kmeans(X, 4, 1)
assert all(b <= a + 1e-9 for a, b in zip(hist, hist[1:])), "Lloyd's algorithm never increases the inertia"
assert sorted(map(tuple, np.round(C[np.lexsort(C.T[::-1])]))) == sorted(map(tuple, centers)), f"should recover the four centres: {C}"
assert len(np.unique(lab)) == 4
cov = np.array([[3.0, 1.2, 0.0], [1.2, 1.0, 0.3], [0.0, 0.3, 0.5]])
Y = rng.multivariate_normal([1, -2, 0.5], cov, size=2000)
comps, ev, mean = pca(Y, 3)
assert np.allclose(comps @ comps.T, np.eye(3), atol=1e-10), "principal components are orthonormal"
lam = np.sort(np.linalg.eigvalsh(np.cov(Y.T)))[::-1]
assert np.allclose(ev, lam), "explained variances are the eigenvalues of the sample covariance"
assert np.all(np.diff(ev) <= 0), "sorted by decreasing variance"
c1, ev1, m1 = pca(Y, 1)
err = np.mean(np.sum((Y - reconstruct(Y, c1, m1)) ** 2, axis=1))
assert abs(err - lam[1:].sum() * (len(Y) - 1) / len(Y)) < 1e-8, "reconstruction error = sum of the discarded eigenvalues (times (n-1)/n)"
assert np.allclose(reconstruct(Y, comps, mean), Y), "keeping every component reconstructs perfectly"
print("all good")
