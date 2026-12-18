import numpy as np

def cooccurrence(tokens, vocab, window):
    idx = {w: i for i, w in enumerate(vocab)}
    C = np.zeros((len(vocab), len(vocab)))
    ids = [idx[t] for t in tokens]
    for i, a in enumerate(ids):
        for j in range(max(0, i - window), min(len(ids), i + window + 1)):
            if j != i:
                C[a, ids[j]] += 1
    return C

def ppmi(C):
    total = C.sum()
    pw = C.sum(axis=1, keepdims=True) / total
    pc = C.sum(axis=0, keepdims=True) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((C / total) / (pw * pc))
    pmi[~np.isfinite(pmi)] = 0
    return np.maximum(pmi, 0)

def svd_embeddings(M, k):
    U, S, Vt = np.linalg.svd(M)
    return U[:, :k] * np.sqrt(S[:k])

def sig(z):
    return 1 / (1 + np.exp(-z))

def sgns_loss_grad(v, u_pos, U_neg):
    sp = sig(u_pos @ v)
    sn = sig(-(U_neg @ v))
    loss = -np.log(sp) - np.sum(np.log(sn))
    dv = -(1 - sp) * u_pos + (1 - sn) @ U_neg
    du_pos = -(1 - sp) * v
    dU_neg = (1 - sn)[:, None] * v[None, :]
    return float(loss), dv, du_pos, dU_neg

def train_sgns(pairs, V, d, k, lr, epochs, seed, noise):
    rng = np.random.default_rng(seed)
    Win = rng.normal(0, 0.1, (V, d))
    Wout = np.zeros((V, d))
    for _ in range(epochs):
        for t in rng.permutation(len(pairs)):
            c, o = pairs[t]
            neg = rng.choice(V, size=k, p=noise)
            _, dv, du, dU = sgns_loss_grad(Win[c], Wout[o], Wout[neg])
            Win[c] -= lr * dv
            Wout[o] -= lr * du
            np.subtract.at(Wout, neg, lr * dU)
    return Win, Wout

def cosine_sim(E):
    N = E / np.linalg.norm(E, axis=1, keepdims=True)
    return N @ N.T

def analogy(E, vocab, a, b, c):
    idx = {w: i for i, w in enumerate(vocab)}
    N = E / np.linalg.norm(E, axis=1, keepdims=True)
    q = N[idx[b]] - N[idx[a]] + N[idx[c]]
    s = N @ q
    for w in (a, b, c):
        s[idx[w]] = -np.inf
    return vocab[int(np.argmax(s))]
