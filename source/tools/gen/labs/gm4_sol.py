import numpy as np

def optimal_discriminator(p, q):
    return p / (p + q)

def gan_value(p, q, D):
    a = np.where(p > 0, p * np.log(np.where(p > 0, D, 1.0)), 0.0)
    b = np.where(q > 0, q * np.log(np.where(q > 0, 1 - D, 1.0)), 0.0)
    return float(a.sum() + b.sum())

def kl(p, q):
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))

def jsd(p, q):
    m = 0.5 * (p + q)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)

def sigmoid(a):
    return 1 / (1 + np.exp(-a))

def saturating_grad(a):
    return -sigmoid(a)

def nonsaturating_grad(a):
    return -(1 - sigmoid(a))

def simultaneous_gda(x, y, lr, steps):
    path = [(x, y)]
    for _ in range(steps):
        x, y = x - lr * y, y + lr * x
        path.append((x, y))
    return np.array(path)

def alternating_gda(x, y, lr, steps):
    path = [(x, y)]
    for _ in range(steps):
        x = x - lr * y
        y = y + lr * x
        path.append((x, y))
    return np.array(path)

def extragradient(x, y, lr, steps):
    path = [(x, y)]
    for _ in range(steps):
        xh, yh = x - lr * y, y + lr * x
        x, y = x - lr * yh, y + lr * xh
        path.append((x, y))
    return np.array(path)

def wasserstein1_1d(a, b):
    return float(np.mean(np.abs(np.sort(a) - np.sort(b))))
