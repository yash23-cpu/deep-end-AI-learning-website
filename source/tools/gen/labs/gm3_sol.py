import numpy as np

def mlp(h, p):
    return np.tanh(h @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]

def coupling_forward(x, mask, ps, pt):
    xm = x * mask
    s = np.tanh(mlp(xm, ps)) * (1 - mask)
    t = mlp(xm, pt) * (1 - mask)
    y = xm + (1 - mask) * (x * np.exp(s) + t)
    return y, s.sum(axis=-1)

def coupling_inverse(y, mask, ps, pt):
    ym = y * mask
    s = np.tanh(mlp(ym, ps)) * (1 - mask)
    t = mlp(ym, pt) * (1 - mask)
    return ym + (1 - mask) * (y - t) * np.exp(-s)

def flow_forward(x, layers):
    logdet = np.zeros(x.shape[0])
    for mask, ps, pt in layers:
        x, ld = coupling_forward(x, mask, ps, pt)
        logdet = logdet + ld
    return x, logdet

def flow_inverse(z, layers):
    for mask, ps, pt in reversed(layers):
        z = coupling_inverse(z, mask, ps, pt)
    return z

def flow_logprob(x, layers):
    z, logdet = flow_forward(x, layers)
    d = x.shape[1]
    return -0.5 * np.sum(z ** 2, axis=1) - 0.5 * d * np.log(2 * np.pi) + logdet

def made_masks(D, hidden):
    m_in = np.arange(1, D + 1)
    ms, prev = [], m_in
    for h in hidden:
        m = np.arange(h) % max(1, D - 1) + 1
        ms.append((m[None, :] >= prev[:, None]).astype(float))
        prev = m
    ms.append((m_in[None, :] > prev[:, None]).astype(float))
    return ms

def made_forward(x, Ws, masks):
    h = x
    for W, M in zip(Ws[:-1], masks[:-1]):
        h = np.tanh(h @ (W * M))
    return h @ (Ws[-1] * masks[-1])
