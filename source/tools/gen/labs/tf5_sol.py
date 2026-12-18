import numpy as np

def online_softmax_stats(x):
    m, l = -np.inf, 0.0
    for v in x:
        m_new = max(m, v)
        l = l * np.exp(m - m_new) + np.exp(v - m_new)
        m = m_new
    return m, l

def merge_states(a, b):
    m1, l1, o1 = a
    m2, l2, o2 = b
    m = np.maximum(m1, m2)
    c1 = np.where(np.isneginf(m1), 0.0, np.exp(m1 - m))
    c2 = np.where(np.isneginf(m2), 0.0, np.exp(m2 - m))
    l = c1 * l1 + c2 * l2
    o = (c1 * l1)[..., None] * o1 + (c2 * l2)[..., None] * o2
    return m, l, o / np.where(l == 0, 1.0, l)[..., None]

def naive_attention(Q, K, V, causal=False):
    S = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:
        S = np.where(np.tril(np.ones(S.shape, bool)), S, -np.inf)
    P = np.exp(S - S.max(axis=1, keepdims=True))
    return (P / P.sum(axis=1, keepdims=True)) @ V

def tiled_attention(Q, K, V, Bq, Bk, causal=False):
    T, d = Q.shape
    out = np.zeros((T, V.shape[1]))
    scale = 1 / np.sqrt(d)
    for i in range(0, T, Bq):
        q = Q[i:i + Bq]
        m = np.full(len(q), -np.inf)
        l = np.zeros(len(q))
        acc = np.zeros((len(q), V.shape[1]))
        for j in range(0, K.shape[0], Bk):
            if causal and j > i + len(q) - 1:
                break
            s = q @ K[j:j + Bk].T * scale
            if causal:
                qi = np.arange(i, i + len(q))[:, None]
                kj = np.arange(j, j + s.shape[1])[None, :]
                s = np.where(kj <= qi, s, -np.inf)
            m_new = np.maximum(m, s.max(axis=1))
            alpha = np.exp(m - m_new)
            p = np.exp(s - m_new[:, None])
            l = alpha * l + p.sum(axis=1)
            acc = alpha[:, None] * acc + p @ V[j:j + Bk]
            m = m_new
        out[i:i + Bq] = acc / l[:, None]
    return out

def split_kv_decode(q, K, V, splits):
    states = []
    for idx in np.array_split(np.arange(K.shape[0]), splits):
        s = K[idx] @ q / np.sqrt(len(q))
        m = s.max()
        p = np.exp(s - m)
        states.append((m, p.sum(), (p @ V[idx]) / p.sum()))
    st = states[0]
    for b in states[1:]:
        st = merge_states(st, b)
    return st[2]
