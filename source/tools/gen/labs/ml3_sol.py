import numpy as np

def rbf_kernel(A, B, gamma):
    sq = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(sq, 0))

def kernel_ridge_fit(K, y, lam):
    return np.linalg.solve(K + lam * np.eye(len(y)), y)

def svm_objective(w, X, y, lam):
    return float(0.5 * lam * w @ w + np.mean(np.maximum(0, 1 - y * (X @ w))))

def pegasos(X, y, lam, T, seed):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = np.zeros(d)
    for t in range(1, T + 1):
        i = rng.integers(n)
        eta = 1 / (lam * t)
        if y[i] * (X[i] @ w) < 1:
            w = (1 - eta * lam) * w + eta * y[i] * X[i]
        else:
            w = (1 - eta * lam) * w
    return w

def svm_dual_cd(X, y, C, epochs, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    a = np.zeros(n)
    w = np.zeros(d)
    Q = (X * X).sum(axis=1)
    for _ in range(epochs):
        for i in rng.permutation(n):
            g = y[i] * (X[i] @ w) - 1
            new = min(max(a[i] - g / Q[i], 0.0), C)
            w += (new - a[i]) * y[i] * X[i]
            a[i] = new
    return w, a

def is_psd(K, tol=1e-8):
    return bool(np.linalg.eigvalsh((K + K.T) / 2).min() >= -tol)
