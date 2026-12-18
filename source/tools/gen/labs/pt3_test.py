import numpy as np
rng = np.random.default_rng(0)
K = 6
pi_ref = softmax(rng.normal(size=K)); r = rng.normal(size=K); beta = 0.5
ps = optimal_policy(pi_ref, r, beta)
assert np.isclose(ps.sum(), 1)
best = kl_reg_objective(ps, pi_ref, r, beta)
assert np.isclose(best, optimal_value(pi_ref, r, beta)), "the optimal value is beta log Z"
for _ in range(200):
    q = softmax(rng.normal(size=K) * 2)
    assert kl_reg_objective(q, pi_ref, r, beta) <= best + 1e-12, "no policy beats pi_ref exp(r / beta) / Z"
assert np.allclose(optimal_policy(pi_ref, r, 1e3), pi_ref, atol=1e-2), "large beta stays at the reference"
assert optimal_policy(pi_ref, r, 1e-3).argmax() == r.argmax() and optimal_policy(pi_ref, r, 1e-3).max() > 0.99, "small beta becomes greedy"
assert np.isfinite(optimal_value(pi_ref, r * 1000, 0.01))
th = np.log(pi_ref).copy()
g = kl_reg_grad(th, pi_ref, r, beta)
f = lambda t: kl_reg_objective(softmax(t), pi_ref, r, beta)
num = np.array([(f(th + 1e-6 * np.eye(K)[i]) - f(th - 1e-6 * np.eye(K)[i])) / 2e-6 for i in range(K)])
th2 = rng.normal(size=K)
num2 = np.array([(f(th2 + 1e-6 * np.eye(K)[i]) - f(th2 - 1e-6 * np.eye(K)[i])) / 2e-6 for i in range(K)])
assert np.allclose(g, num, atol=1e-6) and np.allclose(kl_reg_grad(th2, pi_ref, r, beta), num2, atol=1e-6)
for _ in range(3000): th = th + 0.5 * kl_reg_grad(th, pi_ref, r, beta)
assert np.allclose(softmax(th), ps, atol=1e-4), "policy-gradient ascent on the regularised objective converges to the closed form"
lp, lr_ = np.log([0.5, 0.2, 0.9]), np.log([0.4, 0.4, 0.9])
sr = shaped_token_rewards(lp, lr_, 2.0, 0.1)
assert np.allclose(sr, [-0.1 * np.log(1.25), -0.1 * np.log(0.5), 2.0])
assert np.isclose(sr.sum(), 2.0 - 0.1 * np.sum(lp - lr_)), "summed shaped rewards are the sequence reward minus beta times the sampled log-ratio"
print("all good")
