import numpy as np

def l2_normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def _ce_rows(logits):
    Z = logits - logits.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    n = len(logits)
    G = np.exp(logP); G[np.arange(n), np.arange(n)] -= 1
    return -np.mean(np.diag(logP)), G / n

def clip_loss(img, txt, tau):
    S = img @ txt.T / tau
    l1, g1 = _ce_rows(S)
    l2, g2 = _ce_rows(S.T)
    dS = (g1 + g2.T) / 2
    return float((l1 + l2) / 2), dS @ txt / tau, dS.T @ img / tau

def nt_xent(z, tau):
    n2 = len(z); n = n2 // 2
    S = z @ z.T / tau
    np.fill_diagonal(S, -np.inf)
    pos = np.r_[np.arange(n, n2), np.arange(n)]
    m = S.max(axis=1, keepdims=True)
    logZ = m[:, 0] + np.log(np.exp(S - m).sum(axis=1))
    return float(np.mean(logZ - S[np.arange(n2), pos]))

def zero_shot_classify(img_emb, class_emb):
    return np.argmax(l2_normalize(img_emb) @ l2_normalize(class_emb).T, axis=1)

def knn_classify(train_emb, train_y, test_emb, k):
    S = l2_normalize(test_emb) @ l2_normalize(train_emb).T
    idx = np.argsort(-S, axis=1, kind="stable")[:, :k]
    votes = train_y[idx]
    K = train_y.max() + 1
    counts = np.stack([np.sum(votes == c, axis=1) for c in range(K)], axis=1)
    return np.argmax(counts, axis=1)

def linear_probe(train_emb, train_y, test_emb, lam):
    K = train_y.max() + 1
    X = np.c_[train_emb, np.ones(len(train_emb))]
    Y = np.eye(K)[train_y]
    W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
    return np.argmax(np.c_[test_emb, np.ones(len(test_emb))] @ W, axis=1)
