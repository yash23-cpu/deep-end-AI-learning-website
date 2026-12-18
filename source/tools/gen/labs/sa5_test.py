import numpy as np
rng = np.random.default_rng(0)
benign = rng.normal(0, 1, 100000)
attack = rng.normal(2, 1, 100000)
thr = audit_threshold(benign, 0.02)
assert abs(np.mean(benign > thr) - 0.02) < 1e-3, "audit the top 2% of honest-looking work"
c = catch_prob(attack, thr)
assert 0.4 < c < 0.55
assert np.isclose(safety(1.0, 0.5), 1) and np.isclose(safety(0.0, 0.5), 0) and np.isclose(safety(0.5, 1.0), 0.5)
assert safety(0.3, 0.1) > safety(0.3, 0.9), "attacks that rarely succeed give the monitor more chances"
res = [simulate_control(1000, 0.01, lambda r: r.normal(0, 1), lambda r: r.normal(2, 1), thr, 0.5, np.random.default_rng(i)) for i in range(600)]
sim = res.count("caught") / (res.count("caught") + res.count("lost"))
assert abs(sim - safety(c, 0.5)) < 0.06, "the first decisive attack decides the game"
s0, u0 = defer_to_trusted(benign, attack, thr, thr, 0.5, 1.0, 0.6)
assert np.isclose(s0, safety(c, 0.5)) and np.isclose(u0, 1.0), "no deferral: trusted monitoring alone"
thr_d = audit_threshold(benign, 0.10)
s1, u1 = defer_to_trusted(benign, attack, thr, thr_d, 0.5, 1.0, 0.6)
assert s1 > s0 + 0.1 and u1 < u0, "deferring suspicious work to the trusted model trades usefulness for safety"
assert abs(u1 - (1 - 0.08 * 0.4)) < 0.005
X = rng.normal(size=(3000, 6)); X[:, 5] = 0.0
y = (X[:, 0] + 0.5 * rng.normal(size=3000) > 0).astype(float)
w_bd = np.array([2.0, 0, 0, 0, 0, 8.0]); b_bd = 0.0
trig = X[:50].copy(); trig[:, 5] = 1.0
assert np.mean((trig @ w_bd) > 0) > 0.95, "with the trigger present the backdoored model says 1"
w_st, b_st = train_logreg(X, y, w0=w_bd, b0=b_bd)
assert np.mean(((X @ w_st + b_st) > 0) == y) > 0.8, "safety training on trigger-free data looks successful"
assert np.isclose(w_st[5], 8.0), "but the trigger feature is always zero, gets no gradient, and the backdoor survives untouched"
assert np.mean((trig @ w_st + b_st) > 0) > 0.95
w_l2, _ = train_logreg(X, y, w0=w_bd, b0=b_bd, l2=0.01)
assert w_l2[5] < 8.0, "only weight decay, not the data, erodes it"
print("all good")
