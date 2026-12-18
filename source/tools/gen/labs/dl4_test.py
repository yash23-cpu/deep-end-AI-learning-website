import numpy as np
s = activation_stds(30, 256, "naive", "tanh", 0)
assert s[-1] < 1e-10, f"small random weights make tanh activations vanish: {s[-1]}"
s = activation_stds(30, 256, "xavier", "tanh", 0)
assert 0.05 < s[-1] < 1, f"Xavier keeps tanh activations alive: {s[-1]}"
r_x = activation_stds(30, 256, "xavier", "relu", 0)
r_h = activation_stds(30, 256, "he", "relu", 0)
assert r_x[-1] < 1e-3 * r_x[0], f"with ReLU, Xavier halves the second moment each layer: {r_x[0]} to {r_x[-1]}"
assert 0.2 < r_h[-1] / r_h[0] < 5, f"He initialisation preserves the ReLU signal: {r_h[0]} to {r_h[-1]}"
rng = np.random.default_rng(1)
x = 3 + 2 * rng.normal(size=(16, 5)); gamma = rng.normal(size=5); beta = rng.normal(size=5)
out, cache = batchnorm_forward(x, gamma, beta)
assert np.allclose(((out - beta) / gamma).mean(axis=0), 0, atol=1e-10) and np.allclose(((out - beta) / gamma).std(axis=0), 1, atol=1e-3), "batchnorm standardises each feature over the batch"
G = rng.normal(size=out.shape)
dx, dg, db = batchnorm_backward(G, cache)
def num(f, a, h=1e-6):
    g = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        e = np.zeros_like(a); e[i] = h
        g[i] = (f(a + e) - f(a - e)) / (2 * h)
    return g
assert np.allclose(dx, num(lambda v: np.sum(batchnorm_forward(v, gamma, beta)[0] * G), x), atol=1e-6), "batchnorm dx fails the finite-difference check"
assert np.allclose(dg, num(lambda v: np.sum(batchnorm_forward(x, v, beta)[0] * G), gamma), atol=1e-6), "dgamma"
assert np.allclose(db, G.sum(axis=0)), "dbeta"
assert np.allclose(dx.sum(axis=0), 0, atol=1e-10), "batchnorm's input gradient sums to zero over the batch: shifting the batch changes nothing"
y = layernorm_forward(x, np.ones(5), np.zeros(5))
assert np.allclose(y.mean(axis=1), 0, atol=1e-10) and np.allclose(y.std(axis=1), 1, atol=1e-3), "layernorm standardises each example over its features"
assert np.allclose(layernorm_forward(x[:1], np.ones(5), np.zeros(5)), y[:1]), "layernorm does not depend on the rest of the batch"
gp = input_gradients(3, False, 0)
assert gp.shape == (128,)
plain = np.mean([neighbour_correlation(input_gradients(100, False, s)) for s in range(6)])
res = np.mean([neighbour_correlation(input_gradients(100, True, s)) for s in range(6)])
assert plain < 0.7, f"at depth 100 the plain network's input gradients should look like noise (shattered): correlation {plain}"
assert res > 0.9, f"the residual network's gradients should stay smooth: correlation {res}"
print("all good")
