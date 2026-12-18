import numpy as np
rng = np.random.default_rng(0)
p = project_simplex([1.0, 0.5, 0.2])
assert np.allclose(p, [0.75, 0.25, 0.0]), f"projection of (1, 0.5, 0.2) should be (0.75, 0.25, 0), got {p}"
for _ in range(200):
    v = rng.normal(size=6) * 2
    p = project_simplex(v)
    assert abs(p.sum() - 1) < 1e-12 and (p >= 0).all(), "the projection must lie on the simplex"
    for _ in range(20):
        q = rng.dirichlet(np.ones(6))
        assert np.sum((v - p) ** 2) <= np.sum((v - q) ** 2) + 1e-12, "some simplex point is closer than your projection"
assert np.allclose(project_simplex([0.2, 0.3, 0.5]), [0.2, 0.3, 0.5]), "points already on the simplex stay put"
A = rng.normal(size=(30, 8)); x_true = np.array([0.5, 0.3, 0.2, 0, 0, 0, 0, 0])
b = A @ x_true + 0.3 * rng.normal(size=30)
x = simplex_lsq(A, b)
g = A.T @ (A @ x - b)
assert abs(x.sum() - 1) < 1e-9 and (x >= 0).all()
gap = kkt_gap(g, x, tol=1e-8)
assert gap < 1e-6, f"KKT conditions should hold at the solution, gap = {gap:.2e}"
assert kkt_gap(g, np.full(8, 1 / 8)) > 1e-2, "the uniform point is not optimal, so the gap should be large"
ref = np.array([0.5, 0.3, 0.2]); r = np.array([1.0, 2.0, 0.0])
for beta in [0.1, 1.0, 10.0]:
    pi = kl_regularized_policy(ref, r, beta)
    J = lambda q: q @ r - beta * np.sum(q * np.log(q / ref))
    for _ in range(300):
        q = rng.dirichlet(np.ones(3))
        assert J(pi) >= J(q) - 1e-12, "the closed form should maximise E[r] - beta * KL(q || ref)"
assert np.allclose(kl_regularized_policy(ref, r, 1e6), ref, atol=1e-5), "huge beta keeps the reference policy"
assert kl_regularized_policy(ref, np.array([1000.0, 0, 0]), 0.01).max() <= 1.0, "must be numerically stable"
print("projection, KKT check and KL-regularised policy all verified")
print("all good")
