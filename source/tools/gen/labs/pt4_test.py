import numpy as np
rng = np.random.default_rng(0)
lc, lr_, rc, rr = (rng.normal(size=5) for _ in range(4)); beta = 0.1
loss, gc, gr = dpo_loss(lc, lr_, rc, rr, beta)
assert np.isclose(loss, np.mean(-np.log(sigmoid(beta * ((lc - rc) - (lr_ - rr))))))
num = np.array([(dpo_loss(lc + 1e-6 * np.eye(5)[i], lr_, rc, rr, beta)[0] - dpo_loss(lc - 1e-6 * np.eye(5)[i], lr_, rc, rr, beta)[0]) / 2e-6 for i in range(5)])
assert np.allclose(gc, num, atol=1e-8) and np.allclose(gr, -gc)
assert np.isclose(dpo_loss(rc, rr, rc, rr, beta)[0], np.log(2)), "at the reference policy the loss is log 2"
assert np.allclose(implicit_reward(np.array([-1.0, -3.0]), np.array([-2.0, -2.0]), 0.5), [0.5, -0.5])
K = 5; logp_ref = np.log(np.full(K, 1 / K) + rng.random(K) * 0.1); logp_ref -= np.log(np.exp(logp_ref).sum())
r = np.array([1.0, 0.5, 0.0, -0.3, -1.0]); beta = 0.5
pref = sigmoid(r[:, None] - r[None, :])
th = rng.normal(size=K)
L, g = expected_dpo_loss_grad(th, logp_ref, pref, beta)
f = lambda t: expected_dpo_loss_grad(t, logp_ref, pref, beta)[0]
num = np.array([(f(th + 1e-6 * np.eye(K)[i]) - f(th - 1e-6 * np.eye(K)[i])) / 2e-6 for i in range(K)])
assert np.allclose(g, num, atol=1e-6), "gradient through the log-softmax matches finite differences"
lp = dpo_tabular_fit(logp_ref, pref, beta, 3000, 2.0)
target = logp_ref + r / beta; target -= np.log(np.exp(target).sum())
assert np.allclose(lp, target, atol=1e-3), "with Bradley-Terry preferences from r, DPO's optimum is the RLHF optimum pi_ref exp(r / beta) / Z"
hard = (r[:, None] > r[None, :]).astype(float)
gap = lambda s: (lambda x: (x - logp_ref)[0] - (x - logp_ref)[-1])(dpo_tabular_fit(logp_ref, hard, beta, s, 2.0))
assert gap(2000) > gap(500) + 1, "with deterministic preferences there is no finite optimum: DPO keeps pushing probabilities apart"
print("all good")
