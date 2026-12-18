import numpy as np
rng = np.random.default_rng(5)
u = maxent_die(3.5)
assert np.allclose(u, np.ones(6) / 6, atol=1e-6), "with mean 3.5 the maximum-entropy die is fair"
p = maxent_die(4.5)
assert np.allclose(p, [0.0544, 0.0788, 0.1142, 0.1654, 0.2398, 0.3475], atol=2e-4), "Jaynes's Brandeis dice: mean 4.5"
assert abs(p @ np.arange(1, 7) - 4.5) < 1e-8 and abs(p.sum() - 1) < 1e-12
r = p[1:] / p[:-1]
assert np.allclose(r, r[0]), "the solution must have exponential-family form p_k proportional to exp(lambda k)"
H = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
k = np.arange(1, 7)
A = np.vstack([np.ones(6), k])
null = np.linalg.svd(A)[2][2:]
for _ in range(200):
    q = p + null.T @ rng.normal(0, 0.02, 4)
    if (q > 0).all():
        assert H(q) <= H(p) + 1e-12, "no other distribution with mean 4.5 may have higher entropy"
assert abs(infonce(np.zeros((8, 8))) - np.log(8)) < 1e-12, "uninformative scores give loss log N"
big = np.full((16, 16), -1000.0); np.fill_diagonal(big, 1000.0)
assert abs(infonce(big)) < 1e-9, "infonce must be numerically stable for huge scores"
assert abs(mi_lower_bound(big) - np.log(16)) < 1e-9
def batch(rho, N):
    x = rng.standard_normal(N); y = rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal(N)
    return -0.5 * (y[None, :] - rho * x[:, None]) ** 2 / (1 - rho ** 2) + 0.5 * y[None, :] ** 2
true = -0.5 * np.log(1 - 0.5 ** 2)
est = np.mean([mi_lower_bound(batch(0.5, 128)) for _ in range(100)])
assert abs(est - true) < 0.03, f"with the optimal critic and rho = 0.5, the bound should be near the true MI {true:.3f} nats (got {est:.3f})"
rho = 0.99999
true_hi = -0.5 * np.log(1 - rho ** 2)
est_hi = np.mean([mi_lower_bound(batch(rho, 64)) for _ in range(20)])
assert true_hi > np.log(64) and est_hi <= np.log(64) + 1e-9, "InfoNCE can never certify more than log N nats"
print("all good")
