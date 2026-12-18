import numpy as np
rng = np.random.default_rng(0)
def P(d, h, scale=0.8): return {"W1": rng.normal(size=(d, h)) * scale, "b1": rng.normal(size=h) * 0.1, "W2": rng.normal(size=(h, d)) * scale, "b2": rng.normal(size=d) * 0.1}
d = 2
masks = [np.array([1.0, 0.0]), np.array([0.0, 1.0])] * 2
layers = [(m, P(d, 16), P(d, 16)) for m in masks]
x = rng.normal(size=(50, d))
y, ld = coupling_forward(x, masks[0], layers[0][1], layers[0][2])
assert np.allclose(y[:, 0], x[:, 0]), "masked coordinates pass through unchanged"
assert np.allclose(coupling_inverse(y, masks[0], layers[0][1], layers[0][2]), x), "the coupling layer inverts exactly"
z, ldt = flow_forward(x, layers)
assert np.allclose(flow_inverse(z, layers), x)
def jac_logdet(x0):
    e = 1e-6; J = np.zeros((d, d))
    for j in range(d):
        a = x0.copy(); a[j] += e; c = x0.copy(); c[j] -= e
        J[:, j] = (flow_forward(a[None], layers)[0][0] - flow_forward(c[None], layers)[0][0]) / (2 * e)
    return np.log(abs(np.linalg.det(J)))
for i in range(3):
    assert abs(jac_logdet(x[i]) - ldt[i]) < 1e-5, "the log-determinant must match the numerical Jacobian"
g = np.linspace(-16, 16, 321); dx = g[1] - g[0]
G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
mass = np.exp(flow_logprob(G, layers)).sum() * dx * dx
assert abs(mass - 1) < 0.02, "the flow density integrates to one"
ms = made_masks(4, [12, 12])
assert [m.shape for m in ms] == [(4, 12), (12, 12), (12, 4)]
Ws = [rng.normal(size=m.shape) for m in ms]
x0 = rng.normal(size=4); J = np.zeros((4, 4))
for j in range(4):
    a = x0.copy(); a[j] += 1e-6; c = x0.copy(); c[j] -= 1e-6
    J[:, j] = (made_forward(a[None], Ws, ms)[0] - made_forward(c[None], Ws, ms)[0]) / 2e-6
assert np.allclose(np.triu(J), 0, atol=1e-8), "output i may depend only on inputs before i"
assert np.abs(J[3, :3]).min() > 1e-8, "and the last output should actually use all earlier inputs"
assert np.allclose(made_forward(x0[None], Ws, ms)[0, 0], 0), "the first output has no inputs to depend on"
print("all good")
