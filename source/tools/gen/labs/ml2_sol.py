import numpy as np

def sigmoid(z):
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1 + e)
    return out

def logistic_loss_grad(w, X, y, lam):
    z = X @ w
    n = len(y)
    loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * lam * w @ w
    grad = X.T @ (sigmoid(z) - y) / n + lam * w
    return float(loss), grad

def logistic_newton(X, y, lam, iters=25):
    n, d = X.shape
    w = np.zeros(d)
    for _ in range(iters):
        p = sigmoid(X @ w)
        g = X.T @ (p - y) / n + lam * w
        H = (X.T * (p * (1 - p))) @ X / n + lam * np.eye(d)
        w = w - np.linalg.solve(H, g)
    return w

def softmax_loss_grad(W, X, y, lam):
    n = len(y)
    Z = X @ W
    Z = Z - Z.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    loss = -logP[np.arange(n), y].mean() + 0.5 * lam * np.sum(W * W)
    G = np.exp(logP)
    G[np.arange(n), y] -= 1
    grad = X.T @ G / n + lam * W
    return float(loss), grad

def softmax_fit(X, y, K, lam, lr, iters):
    W = np.zeros((X.shape[1], K))
    for _ in range(iters):
        W -= lr * softmax_loss_grad(W, X, y, lam)[1]
    return W

def gnb_fit(X, y, K):
    prior = np.array([np.mean(y == k) for k in range(K)])
    mu = np.array([X[y == k].mean(axis=0) for k in range(K)])
    var = np.array([X[y == k].var(axis=0) for k in range(K)]) + 1e-9
    return prior, mu, var

def gnb_predict(params, X):
    prior, mu, var = params
    ll = -0.5 * (np.log(2 * np.pi * var)[None] + (X[:, None, :] - mu[None]) ** 2 / var[None]).sum(axis=2)
    return np.argmax(ll + np.log(prior)[None], axis=1)
