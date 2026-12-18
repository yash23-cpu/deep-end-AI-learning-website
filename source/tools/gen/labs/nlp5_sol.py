import numpy as np

def mlm_mask(tokens, rng, mask_id, vocab_size, p=0.15):
    tokens = np.asarray(tokens)
    sel = rng.random(tokens.shape) < p
    labels = np.where(sel, tokens, -100)
    r = rng.random(tokens.shape)
    inputs = tokens.copy()
    inputs[sel & (r < 0.8)] = mask_id
    rand = sel & (r >= 0.8) & (r < 0.9)
    inputs[rand] = rng.integers(0, vocab_size, rand.sum())
    return inputs, labels

def attention_mask(lengths, n, causal):
    keep = np.arange(n)[None, :] < np.asarray(lengths)[:, None]
    m = np.repeat(keep[:, None, :], n, axis=1)
    if causal:
        m = m & np.tril(np.ones((n, n), bool))[None]
    return np.where(m, 0.0, -np.inf)

def masked_mean_pool(H, lengths):
    keep = (np.arange(H.shape[1])[None, :] < np.asarray(lengths)[:, None]).astype(float)
    return (H * keep[:, :, None]).sum(axis=1) / keep.sum(axis=1, keepdims=True)

def perplexity(token_logprobs):
    return float(np.exp(-np.mean(token_logprobs)))

def make_windows(ids, k):
    ids = np.asarray(ids)
    X = np.stack([ids[i:len(ids) - k + i] for i in range(k)], axis=1)
    return X, ids[k:]

def init_lm(V, k, d, h, seed):
    rng = np.random.default_rng(seed)
    return {"E": rng.normal(0, 0.1, (V, d)), "W1": rng.normal(0, np.sqrt(1 / (k * d)), (k * d, h)), "b1": np.zeros(h),
            "W2": rng.normal(0, np.sqrt(1 / h), (h, V)), "b2": np.zeros(V)}

def lm_loss_grad(P, X, y):
    n, k = X.shape
    e = P["E"][X].reshape(n, -1)
    a = np.tanh(e @ P["W1"] + P["b1"])
    z = a @ P["W2"] + P["b2"]
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss = -logp[np.arange(n), y].mean()
    dz = np.exp(logp); dz[np.arange(n), y] -= 1; dz /= n
    G = {"W2": a.T @ dz, "b2": dz.sum(0)}
    da = dz @ P["W2"].T * (1 - a * a)
    G["W1"] = e.T @ da; G["b1"] = da.sum(0)
    de = (da @ P["W1"].T).reshape(n, k, -1)
    G["E"] = np.zeros_like(P["E"]); np.add.at(G["E"], X, de)
    return float(loss), G

def train_lm(ids, V, k, d, h, steps, lr, seed):
    X, y = make_windows(ids, k)
    P = init_lm(V, k, d, h, seed)
    m = {n: np.zeros_like(p) for n, p in P.items()}; v = {n: np.zeros_like(p) for n, p in P.items()}
    for t in range(1, steps + 1):
        _, G = lm_loss_grad(P, X, y)
        for n in P:
            m[n] = 0.9 * m[n] + 0.1 * G[n]; v[n] = 0.999 * v[n] + 0.001 * G[n] ** 2
            P[n] -= lr * (m[n] / (1 - 0.9 ** t)) / (np.sqrt(v[n] / (1 - 0.999 ** t)) + 1e-8)
    return P
