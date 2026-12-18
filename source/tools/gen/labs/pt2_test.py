import numpy as np
rng = np.random.default_rng(0)
assert np.isclose(bt_prob(1.0, 0.0), 1 / (1 + np.exp(-1))) and np.isclose(bt_prob(2.0, 2.0), 0.5)
rc, rr = rng.normal(size=6), rng.normal(size=6)
loss, gc, gr = rm_loss_grad(rc, rr)
assert np.isclose(loss, np.mean(-np.log(bt_prob(rc, rr))))
num = np.array([(rm_loss_grad(rc + 1e-6 * np.eye(6)[i], rr)[0] - rm_loss_grad(rc - 1e-6 * np.eye(6)[i], rr)[0]) / 2e-6 for i in range(6)])
assert np.allclose(gc, num, atol=1e-7) and np.allclose(gr, -gc)
assert np.isfinite(rm_loss_grad(np.array([-800.0]), np.array([800.0]))[0]), "stable for large margins"
true = np.array([1.5, 0.5, 0.0, -0.5, -1.5])
comps = []
for _ in range(6000):
    i, j = rng.choice(5, 2, replace=False)
    comps.append((i, j) if rng.random() < bt_prob(true[i], true[j]) else (j, i))
s = fit_bradley_terry(5, comps)
assert np.isclose(s.mean(), 0) and np.allclose(s, true, atol=0.15), "Bradley-Terry recovers latent scores from noisy pairwise preferences"
assert np.isclose(best_of_n_kl(1), 0) and np.isclose(best_of_n_kl(16), np.log(16) - 15 / 16)
light = [best_of_n_gold(n, 3000, np.random.default_rng(n)) for n in (1, 4, 16, 64)]
assert np.all(np.diff(light) > 0), "with well-behaved proxy errors, more selection keeps improving the true reward"
h16 = best_of_n_gold(16, 3000, np.random.default_rng(1), heavy_tail=True)
h1024 = best_of_n_gold(1024, 400, np.random.default_rng(2), heavy_tail=True)
assert h16 > 0.7 and h1024 < 0.4, "with heavy-tailed proxy errors, hard optimisation selects for the error: Goodhart's law"
print("all good")
