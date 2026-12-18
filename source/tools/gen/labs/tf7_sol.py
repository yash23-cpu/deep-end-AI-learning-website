import numpy as np

def gd_predictions(X, y, xq, eta, steps):
    w = np.zeros(X.shape[1])
    preds = []
    for _ in range(steps):
        w = w - eta * X.T @ (X @ w - y) / len(y)
        preds.append(float(w @ xq))
    return preds

def build_tokens(X, y, xq):
    Z = np.hstack([X, y[:, None]])
    q = np.append(xq, 0.0)
    return np.vstack([Z, q]).T

def lsa_layer(E, P, Q):
    n = E.shape[1] - 1
    M = np.eye(n + 1)
    M[n, n] = 0
    return E + P @ E @ M @ E.T @ Q @ E / n

def gd_weights(d, eta):
    P = np.zeros((d + 1, d + 1))
    P[d, d] = -1.0
    Q = np.zeros((d + 1, d + 1))
    Q[:d, :d] = eta * np.eye(d)
    return P, Q

def lsa_predictions(X, y, xq, eta, layers):
    E = build_tokens(X, y, xq)
    P, Q = gd_weights(X.shape[1], eta)
    preds = []
    for _ in range(layers):
        E = lsa_layer(E, P, Q)
        preds.append(float(-E[-1, -1]))
    return preds

def softmax_rows(S):
    S = S - S.max(axis=-1, keepdims=True)
    e = np.exp(S)
    return e / e.sum(axis=-1, keepdims=True)

def induction_head(tokens, V, beta=20.0):
    T = len(tokens)
    onehot = np.eye(V)[tokens]
    causal = np.tril(np.ones((T, T), bool))
    pos = np.arange(T)
    S1 = beta * (pos[None, :] == pos[:, None] - 1)
    S1 = np.where(causal, S1, -np.inf)
    prev = softmax_rows(S1) @ onehot
    prev[0] = 0
    S2 = beta * (onehot @ prev.T)
    S2 = np.where(causal, S2, -np.inf)
    return softmax_rows(S2) @ onehot
