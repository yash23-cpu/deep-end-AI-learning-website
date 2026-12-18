import numpy as np
rng = np.random.default_rng(0)
x = l2_normalize(rng.normal(size=(5, 8)))
assert np.allclose(np.linalg.norm(x, axis=1), 1)
N, d = 64, 32
a = l2_normalize(rng.normal(size=(N, d))); b = l2_normalize(rng.normal(size=(N, d)))
L, _, _ = clip_loss(a, b, 1.0)
assert abs(L - np.log(N)) < 0.15, f"for unrelated embeddings and tau = 1 the loss is close to log N = {np.log(N):.3f}: got {L}"
assert clip_loss(a, a, 0.01)[0] < 1e-3, "perfectly aligned pairs at low temperature give near-zero loss"
img = l2_normalize(rng.normal(size=(6, 5))); txt = l2_normalize(rng.normal(size=(6, 5)))
L, gi, gt = clip_loss(img, txt, 0.1)
for M, G, which in ((img, gi, 0), (txt, gt, 1)):
    e = np.zeros_like(M); e[2, 3] = 1e-6
    args_p = (M + e, txt) if which == 0 else (img, M + e)
    args_m = (M - e, txt) if which == 0 else (img, M - e)
    num = (clip_loss(*args_p, 0.1)[0] - clip_loss(*args_m, 0.1)[0]) / 2e-6
    assert abs(num - G[2, 3]) < 1e-6, "CLIP loss gradient (with respect to the normalised embeddings)"
z = l2_normalize(rng.normal(size=(8, 64)))
zz = np.vstack([z, z])
assert nt_xent(zz, 0.05) < 1e-3, "identical views: NT-Xent near zero"
S = zz @ zz.T / 0.5
ref = np.mean([np.log(sum(np.exp(S[i, j]) for j in range(16) if j != i)) - S[i, (i + 8) % 16] for i in range(16)])
assert abs(nt_xent(zz, 0.5) - ref) < 1e-10, "NT-Xent: each of the 2N views has one positive and 2N - 2 negatives; exclude self-similarity"
protos = l2_normalize(rng.normal(size=(4, 16)))
yt = rng.integers(0, 4, 200)
emb = protos[yt] + 0.2 * rng.normal(size=(200, 16))
assert np.mean(zero_shot_classify(emb, protos) == yt) > 0.9, "zero-shot: nearest class embedding by cosine similarity"
assert np.mean(knn_classify(emb[:150], yt[:150], emb[150:], 5) == yt[150:]) > 0.9, "k-NN on cosine similarity"
assert np.mean(linear_probe(emb[:150], yt[:150], emb[150:], 1e-3) == yt[150:]) > 0.9, "linear probe"
v = knn_classify(np.array([[1, 0], [0.9, 0.1], [0, 1.0]]), np.array([0, 0, 1]), np.array([[0.1, 1.0]]), 1)
assert v.tolist() == [1]
print("all good")
