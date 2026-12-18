import numpy as np
rng = np.random.default_rng(0)
F, d = 48, 16
D = rng.normal(size=(F, d)); D /= np.linalg.norm(D, axis=1, keepdims=True)
X = make_data(D, 20000, 0.04, rng)
assert X.shape == (20000, d)
pre = np.array([[3.0, -1.0, 2.0, 0.5], [-1.0, -2.0, 0.3, -0.1]])
z = topk_relu(pre, 2)
assert np.allclose(z, [[3.0, 0, 2.0, 0], [0, 0, 0.3, 0]]), "keep the k largest, then apply ReLU"
P = init_sae(d, 20, rng)
assert np.allclose(np.linalg.norm(P["W_dec"], axis=1), 1) and P["W_enc"].shape == (d, 20)
P["b_dec"] = rng.normal(size=d) * 0.1; P["b_enc"] = rng.normal(size=20) * 0.1
Xs = X[:5]
Z, Xh = sae_forward(P, Xs, 3)
assert np.all((Z > 0).sum(1) <= 3) and np.allclose(Xh, Z @ P["W_dec"] + P["b_dec"])
l, g = sae_loss_grads(P, Xs, 3)
assert np.isclose(l, np.sum((Xh - Xs) ** 2) / 5)
e = 1e-6
for key, ix in [("W_enc", (2, 3)), ("b_enc", (4,)), ("W_dec", (1, 2)), ("b_dec", (5,))]:
    Q = {k2: v.copy() for k2, v in P.items()}; Q[key][ix] += e
    num = (sae_loss_grads(Q, Xs, 3)[0] - l) / e
    assert abs(num - g[key][ix]) < 1e-4 * max(1, abs(num)), key + ": the decoder bias is subtracted at the input too"
S = train_sae(X, 96, 4, 3000, 3e-3, np.random.default_rng(1))
assert np.allclose(np.linalg.norm(S["W_dec"], axis=1), 1), "renormalise decoder rows after every step"
fvu = fraction_variance_unexplained(S, X[:4000], 4)
mmc = mean_max_cosine(D, S["W_dec"])
R = np.random.default_rng(2).normal(size=(96, d))
assert fvu < 0.15, fvu
assert mmc > 0.95 and mean_max_cosine(D, R) < 0.8, "the learned dictionary recovers the true features; a random one does not"
assert dead_fraction(S, X[:4000], 4) < 0.2
print("all good")
