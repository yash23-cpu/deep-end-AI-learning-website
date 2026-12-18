import numpy as np
rng = np.random.default_rng(0)
X = sample_features(6, 20000, 0.8, rng)
assert X.shape == (20000, 6) and abs(np.mean(X == 0) - 0.8) < 0.01 and X.max() <= 1, "each feature is zero with probability S, else uniform on [0, 1]"
W = rng.normal(size=(2, 5)); b = rng.normal(size=5) * 0.1
Xs = sample_features(5, 9, 0.3, rng)
imp = 0.9 ** np.arange(5)
assert np.allclose(forward(W, b, Xs), np.maximum(Xs @ W.T @ W + b, 0))
l, gW, gb = loss_and_grads(W, b, Xs, imp)
assert np.isclose(l, np.sum(imp * (forward(W, b, Xs) - Xs) ** 2) / 9), "importance-weighted squared error, averaged over the batch"
e = 1e-6
for (i, j) in [(0, 0), (1, 3)]:
    W2 = W.copy(); W2[i, j] += e
    assert abs((loss_and_grads(W2, b, Xs, imp)[0] - l) / e - gW[i, j]) < 1e-4, "W gets gradient through both the encoder and the decoder"
b2 = b.copy(); b2[2] += e
assert abs((loss_and_grads(W, b2, Xs, imp)[0] - l) / e - gb[2]) < 1e-4
Wd, bd = train_toy(5, 2, 0.0, imp, 3000, 0.01, np.random.default_rng(0))
assert features_represented(Wd) == 2, "dense features: keep only as many as there are dimensions"
nd = np.linalg.norm(Wd, axis=0)
assert nd[0] > 0.9 and nd[1] > 0.9 and abs(Wd[:, 0] @ Wd[:, 1]) < 0.05, "the two most important features, orthogonal"
Ws, bs = train_toy(5, 2, 0.9, imp, 3000, 0.01, np.random.default_rng(0))
assert features_represented(Ws) == 5, "sparse features: all five squeezed into two dimensions"
ang = np.sort(np.arctan2(Ws[1], Ws[0]))
gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
assert np.allclose(gaps, 2 * np.pi / 5, atol=0.15), "a regular pentagon"
assert np.all(bs < 0), "negative biases filter out the small interference"
assert np.allclose(interference(np.eye(3)), 0) and np.isclose(interference(np.array([[1.0, 1.0]]))[0], 1.0)
assert interference(Ws).mean() > 1.0 > interference(Wd)[:2].mean()
print("all good")
