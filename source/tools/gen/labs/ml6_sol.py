import numpy as np

def confusion(y, yhat):
    y, yhat = np.asarray(y, bool), np.asarray(yhat, bool)
    return int(np.sum(y & yhat)), int(np.sum(~y & yhat)), int(np.sum(y & ~yhat)), int(np.sum(~y & ~yhat))

def precision_recall_f1(y, yhat):
    tp, fp, fn, tn = confusion(y, yhat)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f

def ranks(s):
    s = np.asarray(s, float)
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    ss = s[o]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r

def roc_auc(y, s):
    y = np.asarray(y, bool)
    r = ranks(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def roc_curve(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    ys, ss = y[o], s[o]
    last = np.r_[ss[1:] != ss[:-1], True]
    tp = np.cumsum(ys)[last]; fp = np.cumsum(~ys)[last]
    return np.r_[0, fp / (~y).sum()], np.r_[0, tp / y.sum()]

def average_precision(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    ys, ss = y[o], s[o]
    last = np.r_[ss[1:] != ss[:-1], True]
    tp = np.cumsum(ys)[last]; k = np.arange(1, len(y) + 1)[last]
    prec = tp / k; rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))

def ece(p, y, bins=10):
    p = np.asarray(p, float); y = np.asarray(y, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    tot = 0.0
    for i in range(bins):
        m = b == i
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)

def stratified_kfold(y, k, seed):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    start = 0
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        for i, v in enumerate(idx):
            folds[(start + i) % k].append(v)
        start += len(idx)
    return [np.array(sorted(f)) for f in folds]

def nearest_centroid(Xtr, ytr, Xte):
    cs = np.unique(ytr)
    M = np.array([Xtr[ytr == c].mean(axis=0) for c in cs])
    d = ((Xte[:, None, :] - M[None]) ** 2).sum(axis=2)
    return cs[d.argmin(axis=1)]

def top_features(X, y, m):
    Xc = X - X.mean(axis=0); yc = y - y.mean()
    corr = np.abs(Xc.T @ yc) / (np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc) + 1e-12)
    return np.argsort(-corr)[:m]

def cv_accuracy(X, y, m, k, seed, select_inside):
    folds = stratified_kfold(y, k, seed)
    if not select_inside:
        X = X[:, top_features(X, y, m)]
    accs = []
    for te in folds:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Xtr, Xte = X[tr], X[te]
        if select_inside:
            f = top_features(Xtr, y[tr], m)
            Xtr, Xte = Xtr[:, f], Xte[:, f]
        accs.append(np.mean(nearest_centroid(Xtr, y[tr], Xte) == y[te]))
    return float(np.mean(accs))
