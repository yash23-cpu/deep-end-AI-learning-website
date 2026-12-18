import numpy as np
assert np.isclose(bon_kl(1), 0) and np.isclose(bon_kl(16), np.log(16) - 15 / 16)
assert np.isclose(gao_bon(2.0, 1.0, 0.1), 2 * (1 - 0.2)) and np.isclose(gao_rl(np.e, 1.0, 0.5), np.e * 0.5)
d = np.linspace(0.01, 40, 40000)
assert abs(d[np.argmax(gao_bon(d, 1.0, 0.1))] - peak_bon(1.0, 0.1)) < 0.01, "best-of-n gold reward peaks at alpha / 2 beta"
assert abs(d[np.argmax(gao_rl(d, 1.0, 0.4))] - peak_rl(1.0, 0.4)) < 0.01
assert gao_bon(12.0, 1.0, 0.1) < 0, "push far enough and the gold reward falls below the starting policy"
rng = np.random.default_rng(0)
dd, n = 40, 6000
w = rng.normal(size=dd)
X = rng.normal(size=(n, dd)); y = ((X @ w + 0.5 * rng.normal(size=n)) > 0).astype(float)
tr, te = slice(0, 3000), slice(3000, None)
ww, bw = train_logreg(X[tr][:, :16], y[tr])
weak = accuracy(ww, bw, X[te][:, :16], y[te])
assert 0.65 < weak < 0.85, "the weak supervisor sees only 16 of 40 features"
ceiling = student_accuracy(X[tr], y[tr], X[te], y[te])
systematic = ((X[tr][:, :16] @ ww + bw) > 0).astype(float)
flip = rng.random(3000) < 1 - weak
random_err = np.where(flip, 1 - y[tr], y[tr])
s_sys = student_accuracy(X[tr], systematic, X[te], y[te])
s_rnd = student_accuracy(X[tr], random_err, X[te], y[te])
assert np.isclose(pgr(0.6, 0.8, 1.0), 0.5)
assert pgr(weak, s_rnd, ceiling) > 0.6, "errors the student cannot imitate get averaged away"
assert pgr(weak, s_sys, ceiling) < 0.15, "errors the student can imitate are learned faithfully"
assert np.isclose(flip_rate([1, 2, 3, 4], [1, 0, 3, 0], [1, 2, 3, 0]), 1 / 3), "only initially correct answers can be talked out of being right"
print("all good")
