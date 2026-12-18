import numpy as np

def entropy(p):
    p = np.asarray(p, dtype=float).ravel()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def cond_entropy(P):
    P = np.asarray(P, dtype=float)
    return entropy(P) - entropy(P.sum(axis=1))

def mutual_info(P):
    P = np.asarray(P, dtype=float)
    return entropy(P.sum(axis=1)) + entropy(P.sum(axis=0)) - entropy(P)

def plugin_mi(xs, ys):
    xs, ys = np.asarray(xs), np.asarray(ys)
    _, xi = np.unique(xs, return_inverse=True)
    _, yi = np.unique(ys, return_inverse=True)
    P = np.zeros((xi.max() + 1, yi.max() + 1))
    np.add.at(P, (xi, yi), 1)
    return mutual_info(P / P.sum())
