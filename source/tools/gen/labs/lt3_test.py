import numpy as np
rng = np.random.default_rng(0)
d, n = 3, 8
X = rng.normal(size=(n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
Xt = rng.normal(size=(5, d)); Xt /= np.linalg.norm(Xt, axis=1, keepdims=True)
y = np.sin(3 * X[:, 0]) + X[:, 1]
x = np.array([[1.0, 0, 0]])
assert np.isclose(relu_nngp(x, x)[0, 0], 0.5) and np.isclose(relu_step_kernel(x, x)[0, 0], 0.5), "E[relu(z)^2] = 1/2 and P(z > 0) = 1/2"
assert np.isclose(relu_nngp(x, -x)[0, 0], 0, atol=1e-9) and np.isclose(ntk_two_layer(x, x)[0, 0], 1.0)
Wb = rng.standard_normal((400000, d))
assert np.allclose(random_features_kernel(Wb, X, X), relu_nngp(X, X), atol=0.01), "random features converge to the NNGP kernel"
W, a = init_net(20000, d, rng)
K = empirical_ntk(W, a, X, X)
assert np.allclose(K, ntk_two_layer(X, X), atol=0.04), "a wide network's tangent kernel is the analytic NTK"
J = jacobian(W[:50], a[:50], X)
eps = 1e-6; Wp = W[:50].copy(); Wp[3, 1] += eps
num = (forward(Wp, a[:50], X) - forward(W[:50], a[:50], X)) / eps
assert np.allclose(J[:, 50 + 3 * d + 1], num, atol=1e-4), "the Jacobian matches a finite difference"
lr, steps = 0.5, 400
gaps, moves = [], []
for m in [50, 5000]:
    W0, a0 = init_net(m, d, rng)
    W1, a1 = train_gd(W0, a0, X, y, lr, steps)
    K0 = empirical_ntk(W0, a0, X, X); K0x = empirical_ntk(W0, a0, Xt, X)
    lin = linearized_predict(K0, K0x, forward(W0, a0, X), forward(W0, a0, Xt), y, lr, steps)
    assert np.mean((forward(W1, a1, X) - y) ** 2) < 1e-2, "the network fits the data"
    gaps.append(np.max(np.abs(forward(W1, a1, Xt) - lin)))
    moves.append(relative_change(W0, W1))
assert gaps[1] < gaps[0] / 3 and gaps[1] < 0.1, f"wider nets track their linearisation ({gaps})"
assert moves[1] < moves[0] / 3, f"and their weights barely move: lazy training ({moves})"
print("all good")
