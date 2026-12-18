import numpy as np


def attn_head(X, W_Q, W_K, W_V, W_O):
    T = len(X)
    S = (X @ W_Q) @ (X @ W_K).T / np.sqrt(W_Q.shape[1])
    S = np.where(np.tril(np.ones((T, T), bool)), S, -np.inf)
    A = np.exp(S - S.max(1, keepdims=True))
    A /= A.sum(1, keepdims=True)
    return A @ X @ W_V @ W_O, A


def run_attn_only(tokens, W_E, layers, W_U):
    X = W_E[tokens]
    cache = {"embed": X.copy()}
    for li, heads in enumerate(layers):
        outs = []
        for hi, (W_Q, W_K, W_V, W_O) in enumerate(heads):
            out, A = attn_head(X, W_Q, W_K, W_V, W_O)
            cache[(li, hi)] = out
            cache[("pattern", li, hi)] = A
            outs.append(out)
        X = X + sum(outs)
        cache[("resid", li)] = X.copy()
    return X @ W_U, cache


def direct_logit_attribution(cache, W_U, targets):
    comps = {k: v for k, v in cache.items() if k == "embed" or (isinstance(k, tuple) and isinstance(k[0], int))}
    cols = W_U[:, targets].T
    return {k: np.sum(v * cols, axis=1) for k, v in comps.items()}


def logit_lens(cache, W_U, n_layers):
    out = [cache["embed"] @ W_U]
    for li in range(n_layers):
        out.append(cache[("resid", li)] @ W_U)
    return out


def ov_circuit(W_E, W_V, W_O, W_U):
    return W_E @ W_V @ W_O @ W_U


def qk_circuit(W_E, W_Q, W_K):
    return W_E @ W_Q @ W_K.T @ W_E.T


def copying_score(M):
    ev = np.linalg.eigvals(M)
    return float(np.sum(ev.real) / np.sum(np.abs(ev)))
