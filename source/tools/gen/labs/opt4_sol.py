import numpy as np

def momentum_step(w, g, state, lr, beta=0.9):
    v = beta * state.get("v", np.zeros_like(w)) + g
    state["v"] = v
    return w - lr * v

def adam_step(w, g, state, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, decoupled=False):
    if wd and not decoupled:
        g = g + wd * w
    t = state.get("t", 0) + 1
    m = b1 * state.get("m", np.zeros_like(w)) + (1 - b1) * g
    v = b2 * state.get("v", np.zeros_like(w)) + (1 - b2) * g * g
    state.update(t=t, m=m, v=v)
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    step = lr * m_hat / (np.sqrt(v_hat) + eps)
    if wd and decoupled:
        step = step + lr * wd * w
    return w - step

def logistic_loss_grad(w, X, y):
    z = X @ w
    loss = np.mean(np.logaddexp(0, z) - y * z)
    return loss, X.T @ (1 / (1 + np.exp(-z)) - y) / len(y)

def train_logreg(X, y, method, lr, epochs, batch, rng):
    w = np.zeros(X.shape[1])
    state = {}
    n = len(y)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch):
            b = idx[s:s + batch]
            _, g = logistic_loss_grad(w, X[b], y[b])
            if method == "sgd":
                w = w - lr * g
            elif method == "momentum":
                w = momentum_step(w, g, state, lr)
            elif method == "adam":
                w = adam_step(w, g, state, lr)
            else:
                raise ValueError(method)
    return w, logistic_loss_grad(w, X, y)[0]
