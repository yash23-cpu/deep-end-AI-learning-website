import numpy as np
w = np.array([1.0, -2.0, 3.0]); g = np.array([0.5, -4.0, 1e-3])
s = {}
w1 = adam_step(w, g, s, lr=0.01)
assert np.allclose(w1, w - 0.01 * np.sign(g), atol=1e-6), "with bias correction, Adam's first step is lr * sign(g) per coordinate"
s2 = {}
assert np.allclose(adam_step(w, 1000 * g, s2, lr=0.01), w1, atol=1e-6), "Adam is invariant to rescaling the gradient"
s = {}
for _ in range(500):
    wm = momentum_step(np.zeros(1), np.ones(1), s, lr=1.0)
assert abs(s["v"][0] - 10.0) < 1e-6, "with constant gradient the velocity tends to 1/(1 - beta)"
z = np.zeros(3)
sd, sc = {}, {}
wd_ = adam_step(w, z, sd, lr=0.1, wd=0.5, decoupled=True)
assert np.allclose(wd_, w * (1 - 0.1 * 0.5)), "decoupled decay with zero gradient shrinks w by (1 - lr * wd)"
wc = adam_step(w, z, sc, lr=0.1, wd=0.5, decoupled=False)
assert np.allclose(wc, w - 0.1 * np.sign(w), atol=1e-6), "L2-in-the-gradient is normalised away by Adam: every weight moves by lr"
rng = np.random.default_rng(0)
n, d = 2000, 10
X = rng.normal(size=(n, d)) * np.linspace(0.1, 3, d)
w_true = rng.normal(size=d)
y = (rng.random(n) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
_, l_adam = train_logreg(X, y, "adam", 0.05, 10, 32, np.random.default_rng(1))
_, l_mom = train_logreg(X, y, "momentum", 0.01, 10, 32, np.random.default_rng(1))
_, l_sgd = train_logreg(X, y, "sgd", 0.01, 10, 32, np.random.default_rng(1))
l0 = np.log(2)
assert l_adam < 0.5 * l0 and l_mom < 0.6 * l0, f"training should reduce the loss well below log 2: adam {l_adam:.3f}, momentum {l_mom:.3f}"
print(f"final loss after 10 epochs: SGD {l_sgd:.4f}, momentum {l_mom:.4f}, Adam {l_adam:.4f}")
print("all good")
