import numpy as np
rng = np.random.default_rng(0)
n, t = 100, 0.1
assert np.isclose(hoeffding_bound(n, t), np.exp(-2))
means = rng.binomial(n, 0.5, 200000) / n
emp = np.mean(means - 0.5 >= t)
assert emp <= hoeffding_bound(n, t) and emp > hoeffding_bound(n, t) / 10, "Hoeffding is valid, and not absurdly loose here"
assert np.isclose(hoeffding_bound(n, t, -1, 1), np.exp(-0.5)), "a wider range weakens the bound"
assert np.isclose(mcdiarmid_bound(np.full(n, 1 / n), t), hoeffding_bound(n, t)), "the sample mean has bounded differences 1/n: McDiarmid recovers Hoeffding"
X = rng.normal(size=(50, 5))
sig = rng.choice([-1.0, 1.0], size=(20000, 50))
er = empirical_rademacher_linear(X, 2.0, sig)
assert er <= rademacher_bound_linear(X, 2.0) + 1e-12, "Jensen's inequality gives the bound"
assert er > 0.8 * rademacher_bound_linear(X, 2.0), "and it is nearly tight"
s1 = sig[0]
w = s1 @ X; w = 2.0 * w / np.linalg.norm(w)
assert np.isclose((s1 @ X @ w) / 50, 2.0 * np.linalg.norm(s1 @ X) / 50), "the supremum over the ball is attained along the signed sum"
A = rng.choice([-1.0, 1.0], size=(64, 30))
assert empirical_rademacher_finite(A, sig[:, :30]) <= massart_bound(A) + 1e-12, "Massart's finite-class lemma"
assert np.isclose(massart_bound(A), np.sqrt(30) * np.sqrt(2 * np.log(64)) / 30)
assert np.isclose(empirical_rademacher_finite(np.ones((1, 30)), sig[:, :30]), 0, atol=0.01), "a single function cannot fit noise"
assert np.isclose(generalization_bound(0.1, 0.05, 1000, 0.05), 0.2 + np.sqrt(np.log(20) / 2000))
print("all good")
