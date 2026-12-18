import numpy as np

def soft_threshold(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)

def lasso_obj(X, y, w, lam):
    r = y - X @ w
    return 0.5 * r @ r + lam * np.abs(w).sum()

def ista(X, y, lam, iters):
    L = np.linalg.norm(X, 2) ** 2
    w = np.zeros(X.shape[1])
    hist = [lasso_obj(X, y, w, lam)]
    for _ in range(iters):
        w = soft_threshold(w - X.T @ (X @ w - y) / L, lam / L)
        hist.append(lasso_obj(X, y, w, lam))
    return w, np.array(hist)

def fista(X, y, lam, iters):
    L = np.linalg.norm(X, 2) ** 2
    w = np.zeros(X.shape[1]); z = w.copy(); t = 1.0
    hist = [lasso_obj(X, y, w, lam)]
    for _ in range(iters):
        w_new = soft_threshold(z - X.T @ (X @ z - y) / L, lam / L)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = w_new + (t - 1) / t_new * (w_new - w)
        w, t = w_new, t_new
        hist.append(lasso_obj(X, y, w, lam))
    return w, np.array(hist)
