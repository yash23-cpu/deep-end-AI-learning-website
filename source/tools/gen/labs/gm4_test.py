import numpy as np
p = np.array([0.5, 0.3, 0.2, 0.0]); q = np.array([0.1, 0.2, 0.3, 0.4])
Ds = optimal_discriminator(p, q)
assert np.allclose(Ds, [5 / 6, 0.6, 0.4, 0.0])
V = gan_value(p, q, Ds)
assert np.isclose(V, -np.log(4) + 2 * jsd(p, q)), "at the optimal discriminator the GAN value is -log 4 + 2 JSD"
rng = np.random.default_rng(0)
for _ in range(20):
    Dr = rng.uniform(0.01, 0.99, 4)
    assert gan_value(p, q, Dr) <= V + 1e-12, "no discriminator beats the optimal one"
assert np.isclose(jsd(p, p), 0) and np.isclose(jsd(np.array([1.0, 0, 0]), np.array([0, 0, 1.0])), np.log(2))
assert np.isclose(jsd(np.array([1.0, 0, 0]), np.array([0, 1.0, 0])), jsd(np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))), "JSD between disjoint supports is log 2, however far apart"
a = -8.0
assert abs(saturating_grad(a)) < 1e-3 and abs(nonsaturating_grad(a)) > 0.99, "when D confidently rejects fakes, only the non-saturating loss still gives gradient"
assert np.isclose(saturating_grad(0.0), -0.5) and np.isclose(nonsaturating_grad(0.0), -0.5)
r = lambda P: np.hypot(P[:, 0], P[:, 1])
s = simultaneous_gda(1.0, 1.0, 0.1, 200)
assert s.shape == (201, 2) and r(s)[-1] > 2 * r(s)[0] and np.all(np.diff(r(s)) > 0), "simultaneous gradient descent-ascent spirals outward on xy"
al = alternating_gda(1.0, 1.0, 0.1, 2000)
assert r(al).max() < 1.2 * r(al)[0] and r(al).min() > 0.8 * r(al)[0], "alternating updates orbit without converging"
eg = extragradient(1.0, 1.0, 0.1, 2000)
assert r(eg)[-1] < 1e-3, "extragradient converges to the equilibrium"
x1 = rng.normal(size=500)
assert np.isclose(wasserstein1_1d(x1, x1 + 3.0), 3.0), "W1 grows with the distance between distributions"
assert np.isclose(wasserstein1_1d(np.zeros(4), np.array([0, 0, 1.0, 3.0])), 1.0)
print("all good")
