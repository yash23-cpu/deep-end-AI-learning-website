import numpy as np
rng = np.random.default_rng(0)
T, D, H = 6, 3, 4
xs = rng.normal(size=(T, D)); h0 = rng.normal(size=H)
Wx = rng.normal(size=(D, H)) * 0.5; Wh = rng.normal(size=(H, H)) * 0.5; b = rng.normal(size=H) * 0.1
hs = rnn_forward(xs, h0, Wx, Wh, b)
assert hs.shape == (T, H) and np.allclose(hs[0], np.tanh(xs[0] @ Wx + h0 @ Wh + b))
G = rng.normal(size=(T, H))
loss = lambda Wx_, Wh_, b_, h0_: np.sum(rnn_forward(xs, h0_, Wx_, Wh_, b_) * G)
dWx, dWh, db, dh0 = rnn_bptt(xs, hs, h0, Wx, Wh, G)
def num(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        e = np.zeros_like(x); e[i] = h; g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g
assert np.allclose(dWx, num(lambda z: loss(z, Wh, b, h0), Wx), atol=1e-6), "dWx"
assert np.allclose(dWh, num(lambda z: loss(Wx, z, b, h0), Wh), atol=1e-6), "dWh"
assert np.allclose(db, num(lambda z: loss(Wx, Wh, z, h0), b), atol=1e-6), "db"
assert np.allclose(dh0, num(lambda z: loss(Wx, Wh, b, z), h0), atol=1e-6), "dh0"
def grad_to_start(scale, T=60):
    r = np.random.default_rng(1)
    Q, _ = np.linalg.qr(r.normal(size=(8, 8)))
    Whs = scale * Q
    x = 0.01 * r.normal(size=(T, 2)); Wxs = r.normal(size=(2, 8)); hz = np.zeros(8)
    h = rnn_forward(x, hz, Wxs, Whs, np.zeros(8))
    d = np.zeros((T, 8)); d[-1] = 1
    return np.linalg.norm(rnn_bptt(x, h, hz, Wxs, Whs, d)[3])
assert grad_to_start(0.5) < 1e-15, "with recurrent gain 0.5, the gradient reaching step 0 vanishes"
assert grad_to_start(1.0) > 0.5, "with an orthogonal recurrence and small activations, it survives"
W = rng.normal(size=(D + H, 4 * H)) * 0.3; bl = rng.normal(size=4 * H) * 0.1
h1, c1 = lstm_step(xs[0], h0, np.ones(H), W, bl)
z = np.concatenate([xs[0], h0]) @ W + bl
s = lambda q: 1 / (1 + np.exp(-q))
cref = s(z[H:2 * H]) * 1 + s(z[:H]) * np.tanh(z[3 * H:])
assert np.allclose(c1, cref) and np.allclose(h1, s(z[2 * H:3 * H]) * np.tanh(cref)), "gate order: input, forget, output, candidate"
bm = np.zeros(4 * H); bm[H:2 * H] = 6; bm[:H] = -6
c = np.full(H, 2.0); h = np.zeros(H)
for t in range(100):
    h, c = lstm_step(0.1 * rng.normal(size=D), h, c, 0.01 * W, bm)
assert np.all(np.abs(c - 2.0) < 1.0), f"with the forget gate open and the input gate shut, the cell remembers for 100 steps: {c}"
g = [np.full((2, 2), 3.0), np.full(3, 4.0)]
cl, tot = clip_grad_norm(g, 1.0)
assert abs(tot - np.sqrt(4 * 9 + 3 * 16)) < 1e-12 and abs(np.sqrt(sum(np.sum(q * q) for q in cl)) - 1) < 1e-12, "rescale all gradients together to the max norm"
assert np.allclose(clip_grad_norm(g, 100.0)[0][1], g[1]) and np.allclose(cl[0] / g[0], cl[1][0] / g[1][0]), "clipping preserves direction"
print("all good")
