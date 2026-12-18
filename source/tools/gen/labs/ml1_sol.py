import numpy as np

def poly_features(x, d):
    x = np.asarray(x, float)
    return np.stack([x ** k for k in range(1, d + 1)], axis=1)

def ols(X, y):
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return w

def ridge(X, y, lam):
    xm = X.mean(axis=0)
    ym = y.mean()
    Xc = X - xm
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    b = ym - xm @ w
    return b, w

def kfold_cv_mse(X, y, lam, k, seed):
    idx = np.random.default_rng(seed).permutation(len(y))
    errs = []
    for test in np.array_split(idx, k):
        train = np.setdiff1d(idx, test)
        b, w = ridge(X[train], y[train], lam)
        errs.append(np.mean((y[test] - b - X[test] @ w) ** 2))
    return float(np.mean(errs))

def bias_variance(f, x_test, n, sigma, d, lam, trials, seed):
    rng = np.random.default_rng(seed)
    Pt = poly_features(x_test, d)
    preds = np.empty((trials, len(x_test)))
    for t in range(trials):
        x = rng.uniform(-1, 1, n)
        y = f(x) + sigma * rng.normal(size=n)
        b, w = ridge(poly_features(x, d), y, lam)
        preds[t] = b + Pt @ w
    mean = preds.mean(axis=0)
    bias2 = float(np.mean((mean - f(x_test)) ** 2))
    var = float(np.mean(preds.var(axis=0)))
    return bias2, var
