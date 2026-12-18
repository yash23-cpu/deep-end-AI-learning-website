import numpy as np


def induction_targets(tokens):
    T = len(tokens)
    M = np.zeros((T, T), bool)
    for q in range(T):
        for p in range(1, q + 1):
            if tokens[p - 1] == tokens[q]:
                M[q, p] = True
    return M


def induction_score(pattern, tokens):
    M = induction_targets(tokens)
    rows = M.any(1)
    if not rows.any():
        return 0.0
    return float(np.mean((pattern * M).sum(1)[rows]))


def ideal_induction_pattern(tokens):
    M = induction_targets(tokens).astype(float)
    T = len(tokens)
    for q in range(T):
        if M[q].sum() == 0:
            M[q, 0] = 1.0
    return M / M.sum(1, keepdims=True)


def icl_score(loss_by_position, early=50, late=500):
    return float(loss_by_position[late - 1] - loss_by_position[early - 1])


def fourier_embed(p, freqs):
    a = np.arange(p)[:, None]
    w = 2 * np.pi * np.asarray(freqs)[None, :] / p
    return np.concatenate([np.cos(w * a), np.sin(w * a)], axis=1)


def clock_logits(a, b, p, freqs):
    E = fourier_embed(p, freqs)
    K = len(freqs)
    ca, sa, cb, sb = E[a, :K], E[a, K:], E[b, :K], E[b, K:]
    cab = ca * cb - sa * sb
    sab = sa * cb + ca * sb
    return E[:, :K] @ cab + E[:, K:] @ sab


def key_frequencies(E, top):
    p = E.shape[0]
    F = np.fft.rfft(E, axis=0)
    power = np.sum(np.abs(F) ** 2, axis=1)
    power[0] = 0
    return sorted(int(k) for k in np.argsort(-power)[:top])
