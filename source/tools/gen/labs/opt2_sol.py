import numpy as np

def gd(grad, x0, lr, iters):
    x = np.array(x0, dtype=float)
    xs = [x.copy()]
    for _ in range(iters):
        x = x - lr * grad(x)
        xs.append(x.copy())
    return np.array(xs)

def heavy_ball(grad, x0, lr, beta, iters):
    x = np.array(x0, dtype=float)
    v = np.zeros_like(x)
    xs = [x.copy()]
    for _ in range(iters):
        v = beta * v - lr * grad(x)
        x = x + v
        xs.append(x.copy())
    return np.array(xs)

def nesterov(grad, x0, L, mu, iters):
    kappa = L / mu
    beta = (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)
    x = np.array(x0, dtype=float)
    y = x.copy()
    xs = [x.copy()]
    for _ in range(iters):
        x_new = y - grad(y) / L
        y = x_new + beta * (x_new - x)
        x = x_new
        xs.append(x.copy())
    return np.array(xs)

def logistic(w, X, y):
    z = X @ w
    loss = np.mean(np.logaddexp(0, z) - y * z)
    p = 1 / (1 + np.exp(-z))
    return loss, X.T @ (p - y) / len(y)
