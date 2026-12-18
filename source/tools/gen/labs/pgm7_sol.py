import numpy as np

def naive_effect(t, y):
    t, y = np.asarray(t), np.asarray(y, float)
    return float(y[t == 1].mean() - y[t == 0].mean())

def backdoor_effect(t, y, z):
    t, y, z = np.asarray(t), np.asarray(y, float), np.asarray(z)
    eff = 0.0
    for v in np.unique(z):
        s = z == v
        eff += s.mean() * (y[s & (t == 1)].mean() - y[s & (t == 0)].mean())
    return float(eff)

def ipw_effect(t, y, z):
    t, y, z = np.asarray(t), np.asarray(y, float), np.asarray(z)
    e = np.zeros(len(t))
    for v in np.unique(z):
        s = z == v
        e[s] = t[s].mean()
    return float(np.mean(t * y / e) - np.mean((1 - t) * y / (1 - e)))
