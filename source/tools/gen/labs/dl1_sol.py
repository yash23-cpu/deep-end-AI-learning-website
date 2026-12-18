import numpy as np

def relu(x):
    return np.maximum(x, 0)

def mlp_forward(params, X):
    h = np.asarray(X, float)
    for i, (W, b) in enumerate(params):
        h = h @ W + b
        if i < len(params) - 1:
            h = relu(h)
    return h

def tent_params():
    return [(np.array([[1.0, 1.0]]), np.array([0.0, -0.5])), (np.array([[2.0], [-4.0]]), np.array([0.0]))]

def sawtooth_params(k):
    (W1, b1), (W2, b2) = tent_params()
    params = [(W1, b1)]
    for _ in range(k - 1):
        params.append((W2 @ W1, b2 @ W1 + b1))
    params.append((W2, b2))
    return params

def interp_params(f, n):
    xs = np.linspace(0, 1, n + 1)
    ys = f(xs)
    slopes = np.diff(ys) / np.diff(xs)
    c = np.r_[slopes[0], np.diff(slopes)]
    W1 = np.ones((1, n)); b1 = -xs[:-1]
    W2 = c[:, None]; b2 = np.array([ys[0]])
    return [(W1, b1), (W2, b2)]

def count_pieces(f, a, b, n=16385, tol=1e-6):
    x = np.linspace(a, b, n)
    y = np.asarray(f(x), float).ravel()
    s = np.diff(y) / np.diff(x)
    ch = np.flatnonzero(np.abs(np.diff(s)) > tol * max(1.0, np.abs(s).max()))
    if len(ch) == 0:
        return 1
    groups = 1 + int(np.sum(np.diff(ch) > 1))
    return groups + 1
