import numpy as np

def gini(y):
    _, c = np.unique(y, return_counts=True)
    p = c / c.sum()
    return float(1 - np.sum(p * p))

def best_stump(X, y, w):
    best = (np.inf, 0, -np.inf, 1)
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j], kind="stable")
        xs, ys, ws = X[o, j], y[o], w[o]
        pos_left = np.r_[0, np.cumsum(ws * (ys > 0))]
        neg_left = np.r_[0, np.cumsum(ws * (ys < 0))]
        neg_right = neg_left[-1] - neg_left
        err = pos_left + neg_right
        thr = np.r_[-np.inf, (xs[:-1] + xs[1:]) / 2, np.inf]
        ok = np.r_[True, xs[:-1] < xs[1:], True]
        for s, e in ((1, err), (-1, ws.sum() - err)):
            e = np.where(ok, e, np.inf)
            k = int(np.argmin(e))
            if e[k] < best[0]:
                best = (float(e[k]), j, float(thr[k]), s)
    err, j, t, s = best
    return j, t, s, err

def stump_predict(stump, X):
    j, t, s = stump[:3]
    return np.where(X[:, j] > t, s, -s).astype(float)

def adaboost(X, y, T):
    n = len(y)
    w = np.full(n, 1 / n)
    model = []
    for _ in range(T):
        j, t, s, err = best_stump(X, y, w)
        err = min(max(err, 1e-12), 1 - 1e-12)
        a = 0.5 * np.log((1 - err) / err)
        h = stump_predict((j, t, s), X)
        w = w * np.exp(-a * y * h)
        w /= w.sum()
        model.append((a, (j, t, s), err))
    return model

def adaboost_predict(model, X):
    return np.sign(sum(a * stump_predict(st, X) for a, st, _ in model))

def fit_tree(X, y, max_depth, min_leaf=1):
    if max_depth == 0 or len(y) < 2 * min_leaf:
        return {"leaf": float(y.mean())}
    n = len(y)
    best = (np.sum((y - y.mean()) ** 2) - 1e-12, None, None)
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j], kind="stable")
        xs, ys = X[o, j], y[o]
        s1, s2 = np.cumsum(ys), np.cumsum(ys * ys)
        k = np.arange(1, n)
        sse_l = s2[:-1] - s1[:-1] ** 2 / k
        sse_r = (s2[-1] - s2[:-1]) - (s1[-1] - s1[:-1]) ** 2 / (n - k)
        sse = sse_l + sse_r
        ok = (xs[:-1] < xs[1:]) & (k >= min_leaf) & (n - k >= min_leaf)
        if ok.any():
            sse = np.where(ok, sse, np.inf)
            i = int(np.argmin(sse))
            if sse[i] < best[0]:
                best = (sse[i], j, (xs[i] + xs[i + 1]) / 2)
    _, j, t = best
    if j is None:
        return {"leaf": float(y.mean())}
    m = X[:, j] <= t
    return {"j": j, "t": float(t), "l": fit_tree(X[m], y[m], max_depth - 1, min_leaf), "r": fit_tree(X[~m], y[~m], max_depth - 1, min_leaf)}

def predict_tree(tree, X):
    out = np.empty(len(X))
    for i, x in enumerate(X):
        node = tree
        while "leaf" not in node:
            node = node["l"] if x[node["j"]] <= node["t"] else node["r"]
        out[i] = node["leaf"]
    return out

def gradient_boost(X, y, T, lr, depth):
    f0 = float(y.mean())
    F = np.full(len(y), f0)
    trees = []
    for _ in range(T):
        tr = fit_tree(X, y - F, depth)
        F = F + lr * predict_tree(tr, X)
        trees.append(tr)
    return f0, trees

def gb_predict(model, X, lr):
    f0, trees = model
    return f0 + lr * sum(predict_tree(t, X) for t in trees)
