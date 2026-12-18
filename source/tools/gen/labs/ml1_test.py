import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(50, 4)); wt = np.array([1.0, -2.0, 0.5, 3.0])
assert np.allclose(ols(X, X @ wt), wt), "ols should recover noiseless weights"
assert poly_features([2.0, 3.0], 3).tolist() == [[2, 4, 8], [3, 9, 27]], "poly_features: columns x, x^2, ..., x^d"
y = X @ wt + 4.0 + 0.1 * rng.normal(size=50)
b0, w0 = ridge(X, y, 0.0)
assert np.allclose(ols(np.hstack([np.ones((50, 1)), X]), y), np.r_[b0, w0]), "ridge with lam = 0 should equal least squares with an intercept"
norms = [np.linalg.norm(ridge(X, y, l)[1]) for l in (0.0, 1.0, 10.0, 100.0)]
assert all(a > b for a, b in zip(norms, norms[1:])), "the weight norm should shrink as lam grows"
bh, wh = ridge(X, y, 1e9)
assert np.allclose(wh, 0, atol=1e-5) and abs(bh - y.mean()) < 1e-4, "the intercept must not be penalised: huge lam gives w = 0 and b = mean(y)"
f = lambda x: np.sin(3 * x)
x = rng.uniform(-1, 1, 40); yy = f(x) + 0.3 * rng.normal(size=40)
P = poly_features(x, 12)
cv = {l: kfold_cv_mse(P, yy, l, 5, 1) for l in (1e-9, 1e-3, 1e3)}
assert cv[1e-3] < cv[1e-9] and cv[1e-3] < cv[1e3], f"moderate regularisation should win cross-validation: {cv}"
assert abs(kfold_cv_mse(P, yy, 1e-3, 5, 1) - cv[1e-3]) < 1e-12, "use the seed so results are reproducible"
xt = np.linspace(-0.9, 0.9, 25)
b_lo, v_lo = bias_variance(f, xt, 30, 0.3, 10, 1e-6, 200, 2)
b_hi, v_hi = bias_variance(f, xt, 30, 0.3, 10, 10.0, 200, 2)
assert v_hi < v_lo / 5, f"strong regularisation should cut variance: {v_lo} vs {v_hi}"
assert b_hi > b_lo * 5, f"strong regularisation should raise bias: {b_lo} vs {b_hi}"
print("all good")
