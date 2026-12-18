import numpy as np

def rope_angles(positions, d, base=10000.0, scale=1.0):
    inv = base ** (-np.arange(0, d, 2) / d)
    return np.outer(np.asarray(positions, float) / scale, inv)

def apply_rope(x, positions, base=10000.0, scale=1.0):
    ang = rope_angles(positions, x.shape[-1], base, scale)
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x, dtype=float)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out

def rope_scores(q, k, base=10000.0, scale=1.0):
    T = q.shape[0]
    pos = np.arange(T)
    return apply_rope(q, pos, base, scale) @ apply_rope(k, pos, base, scale).T

def alibi_slopes(heads):
    return 2.0 ** (-8.0 * np.arange(1, heads + 1) / heads)

def alibi_bias(T, heads):
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    dist = (i - j).astype(float)
    b = -alibi_slopes(heads)[:, None, None] * dist[None]
    return np.where(j <= i, b, -np.inf)

def ntk_base(base, d, s):
    return base * s ** (d / (d - 2))

def rope_wavelengths(d, base=10000.0):
    return 2 * np.pi * base ** (np.arange(0, d, 2) / d)
