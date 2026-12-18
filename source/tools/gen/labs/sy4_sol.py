import numpy as np

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

def column_parallel(x, W, P):
    return [x @ Wi for Wi in np.array_split(W, P, axis=1)]

def row_parallel(x_shards, W, P):
    parts = [xi @ Wi for xi, Wi in zip(x_shards, np.array_split(W, P, axis=0))]
    return sum(parts), len(parts)

def tp_mlp(x, W1, W2, P):
    h = [gelu(hi) for hi in column_parallel(x, W1, P)]
    out, _ = row_parallel(h, W2, P)
    return out

def tp_attention(x, Wq, Wk, Wv, Wo, heads, P):
    T, d = x.shape
    dh = d // heads
    per = heads // P
    out = np.zeros((T, Wo.shape[1]))
    mask = np.tril(np.ones((T, T), bool))
    for r in range(P):
        cols = slice(r * per * dh, (r + 1) * per * dh)
        Q, K, V = x @ Wq[:, cols], x @ Wk[:, cols], x @ Wv[:, cols]
        O = np.zeros((T, per * dh))
        for h in range(per):
            sl = slice(h * dh, (h + 1) * dh)
            S = Q[:, sl] @ K[:, sl].T / np.sqrt(dh)
            S = np.where(mask, S, -np.inf)
            A = np.exp(S - S.max(1, keepdims=True))
            A /= A.sum(1, keepdims=True)
            O[:, sl] = A @ V[:, sl]
        out += O @ Wo[cols, :]
    return out

def gpipe_bubble(p, m):
    return (p - 1) / (m + p - 1)

def gpipe_schedule(p, m):
    ops = []
    for s in range(p):
        for j in range(m):
            ops.append((s + j, s, j, "F"))
    T = m + p - 1
    for s in range(p):
        for j in range(m):
            ops.append((T + (p - 1 - s) + j, s, j, "B"))
    return ops

def schedule_bubble(ops, p):
    T = max(t for t, _, _, _ in ops) + 1
    busy = len(ops)
    return 1 - busy / (p * T)

def merge(a, b):
    m1, l1, o1 = a
    m2, l2, o2 = b
    m = np.maximum(m1, m2)
    c1, c2 = np.exp(m1 - m), np.exp(m2 - m)
    l = c1 * l1 + c2 * l2
    return m, l, ((c1 * l1)[:, None] * o1 + (c2 * l2)[:, None] * o2) / l[:, None]

def ring_attention(Q, K, V, P):
    Qs, Ks, Vs = np.array_split(Q, P), np.array_split(K, P), np.array_split(V, P)
    d = Q.shape[1]
    outs = []
    for r in range(P):
        state = None
        for step in range(P):
            j = (r + step) % P
            S = Qs[r] @ Ks[j].T / np.sqrt(d)
            m = S.max(1)
            e = np.exp(S - m[:, None])
            st = (m, e.sum(1), (e @ Vs[j]) / e.sum(1)[:, None])
            state = st if state is None else merge(state, st)
        outs.append(state[2])
    return np.vstack(outs)
