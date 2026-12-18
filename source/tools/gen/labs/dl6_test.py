import numpy as np
rng = np.random.default_rng(0)
def ref(x, w, b, s, p):
    N, C, H, W = x.shape; F, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    Ho, Wo = (H + 2 * p - kh) // s + 1, (W + 2 * p - kw) // s + 1
    o = np.zeros((N, F, Ho, Wo))
    for n in range(N):
        for f in range(F):
            for i in range(Ho):
                for j in range(Wo):
                    o[n, f, i, j] = np.sum(xp[n, :, i * s:i * s + kh, j * s:j * s + kw] * w[f]) + b[f]
    return o
for (s, p) in [(1, 0), (1, 1), (2, 1), (2, 0)]:
    x = rng.normal(size=(2, 3, 7, 6)); w = rng.normal(size=(4, 3, 3, 3)); b = rng.normal(size=4)
    assert np.allclose(conv2d(x, w, b, s, p)[0], ref(x, w, b, s, p)), f"conv2d with stride {s} and padding {p}"
assert im2col(np.arange(16.0).reshape(1, 1, 4, 4), 2, 2, 2, 0).tolist() == [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]], "im2col row order: positions row by row, each row holding (channel, kh, kw)"
x = rng.normal(size=(2, 2, 5, 5)); w = rng.normal(size=(3, 2, 3, 3)); b = rng.normal(size=3)
out, cache = conv2d(x, w, b, 2, 1)
G = rng.normal(size=out.shape)
dx, dw, db = conv2d_backward(G, cache)
def num(f, a, h=1e-6):
    g = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        e = np.zeros_like(a); e[i] = h
        g[i] = (f(a + e) - f(a - e)) / (2 * h)
    return g
assert np.allclose(dx, num(lambda v: np.sum(conv2d(v, w, b, 2, 1)[0] * G), x), atol=1e-6), "conv dx"
assert np.allclose(dw, num(lambda v: np.sum(conv2d(x, v, b, 2, 1)[0] * G), w), atol=1e-6), "conv dw"
assert np.allclose(db, G.sum(axis=(0, 2, 3))), "conv db"
img = np.zeros((1, 1, 12, 12)); img[0, 0, 3:6, 2:5] = rng.normal(size=(3, 3))
sh = np.roll(img, (2, 3), axis=(2, 3))
k = rng.normal(size=(2, 1, 3, 3))
o1, o2 = conv2d(img, k, np.zeros(2), 1, 1)[0], conv2d(sh, k, np.zeros(2), 1, 1)[0]
assert np.allclose(np.roll(o1, (2, 3), axis=(2, 3)), o2), "convolution is translation-equivariant: shift the input, the output shifts the same way"
x = rng.normal(size=(2, 3, 6, 6))
o, c = maxpool2d(x, 2)
assert o.shape == (2, 3, 3, 3) and o[1, 2, 1, 2] == x[1, 2, 2:4, 4:6].max()
G = rng.normal(size=o.shape)
assert np.allclose(maxpool2d_backward(G, c), num(lambda v: np.sum(maxpool2d(v, 2)[0] * G), x), atol=1e-6), "maxpool backward routes the gradient to the max"
t = np.zeros((1, 1, 2, 2)); t[0, 0] = [[1, 1], [0, 0]]
dt = maxpool2d_backward(np.ones((1, 1, 1, 1)), maxpool2d(t, 2)[1])
assert dt.sum() == 1, "with ties, send the gradient to one maximum only"
assert receptive_field([(3, 1)] * 3) == 7, "three 3x3 convolutions see 7x7, like one 7x7 with fewer parameters"
assert receptive_field([(3, 1), (3, 1), (2, 2), (3, 1), (3, 1), (2, 2)]) == 16
assert receptive_field([(7, 2), (3, 2)] + [(3, 1)] * 4) == 43
print("all good")
