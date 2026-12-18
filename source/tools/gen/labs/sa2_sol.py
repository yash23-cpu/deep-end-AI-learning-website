import numpy as np


def bon_kl(n):
    return np.log(n) - (n - 1) / n


def gao_bon(d, alpha, beta):
    return d * (alpha - beta * d)


def gao_rl(d, alpha, beta):
    return d * (alpha - beta * np.log(d))


def peak_bon(alpha, beta):
    return alpha / (2 * beta)


def peak_rl(alpha, beta):
    return np.exp(alpha / beta - 1)


def train_logreg(X, y, l2=1e-3, iters=500, lr=0.5):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / n + l2 * w)
        b -= lr * g.mean()
    return w, b


def accuracy(w, b, X, y):
    return float(np.mean(((X @ w + b) > 0) == (y > 0.5)))


def student_accuracy(X_tr, labels, X_te, y_te):
    w, b = train_logreg(X_tr, labels)
    return accuracy(w, b, X_te, y_te)


def pgr(weak, w2s, ceiling):
    return (w2s - weak) / (ceiling - weak)


def flip_rate(initial, after, correct):
    initial, after, correct = map(np.asarray, (initial, after, correct))
    right = initial == correct
    return float(np.mean(after[right] != correct[right]))
