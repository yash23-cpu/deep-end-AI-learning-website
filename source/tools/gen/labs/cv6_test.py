import numpy as np
rng = np.random.default_rng(0)
d = 100
w = rng.normal(size=d); b = -0.5
sig = lambda z: 1 / (1 + np.exp(-z))
x = np.clip(0.5 + 0.1 * rng.normal(size=d), 0, 1)
y = 1.0 if w @ x + b > 0 else 0.0
grad = lambda z: (sig(w @ z + b) - y) * w
dist = linf_flip_distance(w, b, x)
assert abs(dist - abs(w @ x + b) / np.abs(w).sum()) < 1e-12
assert dist < 0.1, f"in 100 dimensions a tiny L-infinity budget flips a linear classifier: {dist}"
xa = fgsm(x, grad(x), dist * 1.05, -10, 10)
assert ((w @ xa + b > 0) != (y == 1)) and np.max(np.abs(xa - x)) <= dist * 1.05 + 1e-12, "FGSM just above the flip distance flips the prediction"
xb = fgsm(x, grad(x), dist * 0.95, -10, 10)
assert (w @ xb + b > 0) == (y == 1), "and just below it cannot"
assert np.all(fgsm(np.array([0.99, 0.01]), np.array([1.0, -1.0]), 0.1) == np.array([1.0, 0.0])), "clip to the valid pixel range"
W1 = rng.normal(size=(2, 16)); w2 = rng.normal(size=16)
f2 = lambda z: w2 @ np.tanh(z @ W1)
g2 = lambda z: W1 @ (w2 * (1 - np.tanh(z @ W1) ** 2))
x0 = np.array([0.3, -0.2])
xp = pgd(x0, g2, 0.2, 0.05, 40, np.random.default_rng(1), -5, 5)
assert np.max(np.abs(xp - x0)) <= 0.2 + 1e-12, "PGD must stay inside the eps-ball"
grid = max(f2(x0 + np.array([u, v])) for u in np.linspace(-0.2, 0.2, 41) for v in np.linspace(-0.2, 0.2, 41))
assert f2(xp) > grid - 0.02, "PGD (ascending the loss) should find nearly the best point in the ball"
xi = rng.normal(size=2); base = np.zeros(2)
ig = integrated_gradients(g2, xi, base, 200)
assert abs(ig.sum() - (f2(xi) - f2(base))) < 1e-3, "completeness: attributions sum to f(x) - f(baseline)"
lin = integrated_gradients(lambda z: w, x, np.zeros(d), 10)
assert np.allclose(lin, w * x), "for a linear model, integrated gradients are weight times input"
img = rng.random((8, 8)); Wm = rng.normal(size=(8, 8))
om = occlusion_map(lambda z: np.sum(Wm * z), img, 4)
assert om.shape == (2, 2) and abs(om[1, 0] - np.sum((Wm * img)[4:8, 0:4])) < 1e-12, "occlusion of a patch in a linear model removes exactly that patch's contribution"
print("all good")
