import numpy as np
rng = np.random.default_rng(0)
d = 16
a = rope_angles([0, 1, 3], d)
assert a.shape == (3, 8) and np.allclose(a[0], 0) and np.isclose(a[1, 0], 1.0) and np.isclose(a[2, 0], 3.0)
assert np.isclose(a[1, -1], 10000.0 ** (-14 / 16)), "frequency i is base^(-2i/d)"
x = rng.normal(size=(5, d))
r = apply_rope(x, np.arange(5))
assert np.allclose(r[0], x[0]), "position 0 is unrotated"
assert np.allclose(np.linalg.norm(r, axis=1), np.linalg.norm(x, axis=1)), "RoPE is a rotation, so norms are preserved"
x2 = x[:1]; r2 = apply_rope(x2, [1])
assert np.isclose(r2[0, 0], x2[0, 0] * np.cos(1) - x2[0, 1] * np.sin(1)) and np.isclose(r2[0, 1], x2[0, 0] * np.sin(1) + x2[0, 1] * np.cos(1)), "pairs are (0,1), (2,3), ... rotated counter-clockwise"
q, k = rng.normal(size=d), rng.normal(size=d)
def dot(m, n): return apply_rope(q[None], [m])[0] @ apply_rope(k[None], [n])[0]
for (m, n, c) in [(7, 3, 11), (2, 9, 40), (0, 0, 123)]:
    assert np.isclose(dot(m, n), dot(m + c, n + c)), "scores must depend only on the offset m - n"
assert not np.isclose(dot(7, 3), dot(3, 7)), "the score is not symmetric in the offset"
Q, K = rng.normal(size=(6, d)), rng.normal(size=(6, d))
S = rope_scores(Q, K)
assert S.shape == (6, 6) and np.isclose(S[4, 1], apply_rope(Q[4:5], [4])[0] @ apply_rope(K[1:2], [1])[0])
p = apply_rope(x2, [4000], scale=4.0); assert np.allclose(p, apply_rope(x2, [1000])), "position interpolation divides positions by the scale"
s = alibi_slopes(8)
assert np.allclose(s, [1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 1/128, 1/256])
assert np.isclose(alibi_slopes(4)[0], 0.25)
B = alibi_bias(5, 8)
assert B.shape == (8, 5, 5) and np.isneginf(B[0, 1, 2]) and B[0, 3, 3] == 0 and np.isclose(B[0, 4, 1], -1.5) and np.isclose(B[2, 4, 0], -0.5)
b2 = ntk_base(10000.0, 64, 8.0)
w0, w1 = rope_wavelengths(64), rope_wavelengths(64, b2)
assert np.isclose(w0[0], w1[0]), "NTK scaling leaves the highest frequency alone"
assert np.isclose(w1[-1] / w0[-1], 8.0), "and stretches the lowest frequency by exactly s"
assert np.isclose(rope_wavelengths(64)[0], 2 * np.pi)
print("all good")
