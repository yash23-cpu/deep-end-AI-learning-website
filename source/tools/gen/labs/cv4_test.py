import numpy as np
rng = np.random.default_rng(0)
img = rng.normal(size=(3, 8, 12))
P = patchify(img, 4)
assert P.shape == (6, 48), "(H/p)(W/p) patches, each of p*p*C values"
assert np.allclose(P[4].reshape(4, 4, 3), img[:, 4:8, 4:8].transpose(1, 2, 0)), "patches are ordered row by row; each is flattened in (row, column, channel) order"
assert np.allclose(unpatchify(P, 4, 3, 8, 12), img), "unpatchify must invert patchify"
E = sincos_1d(np.arange(50), 64)
assert E.shape == (50, 64) and np.all(np.abs(E) <= 1)
G = E @ E.T
assert np.allclose(G[3, 10], G[20, 27]) and np.allclose(G[0, 5], G[30, 35]), "sinusoidal embeddings: the inner product depends only on the offset"
assert G[0, 1] > G[0, 10], "nearby positions are more similar"
E2 = sincos_2d(4, 6, 32)
assert E2.shape == (24, 32) and np.allclose(E2[7, :16], sincos_1d([1], 16)[0]) and np.allclose(E2[7, 16:], sincos_1d([1], 16)[0])
Q = rng.normal(size=(5, 8)); K = rng.normal(size=(7, 8)); V = rng.normal(size=(7, 3))
S = Q @ K.T / np.sqrt(8); A = np.exp(S) / np.exp(S).sum(1, keepdims=True)
assert np.allclose(attention(Q, K, V), A @ V), "softmax(QK^T / sqrt(d)) V"
assert np.all(np.isfinite(attention(1e3 * Q, K, V))), "use a stable softmax"
d, n = 16, 6
x = rng.normal(size=(n, d)); Wqkv = rng.normal(size=(d, 3 * d)) / 4; Wo = rng.normal(size=(d, d)) / 4
perm = rng.permutation(n)
assert np.allclose(mhsa(x[perm], Wqkv, Wo, 4), mhsa(x, Wqkv, Wo, 4)[perm]), "self-attention without positions is permutation-equivariant"
q, k, v = np.split(x @ Wqkv, 3, axis=1)
assert np.allclose(mhsa(x, Wqkv, Wo, 1), attention(q, k, v) @ Wo), "one head is plain attention"
h2 = np.concatenate([attention(q[:, :8], k[:, :8], v[:, :8]), attention(q[:, 8:], k[:, 8:], v[:, 8:])], axis=1) @ Wo
assert np.allclose(mhsa(x, Wqkv, Wo, 2), h2), "heads split the feature dimension into contiguous blocks"
assert vit_params(224, 16, 768, 12, 4, 1000) == 86567656, "ViT-B/16 has about 86.6 million parameters"
print("all good")
