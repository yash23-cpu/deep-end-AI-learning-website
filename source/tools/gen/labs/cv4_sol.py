import numpy as np

def patchify(img, p):
    C, H, W = img.shape
    x = img.reshape(C, H // p, p, W // p, p).transpose(1, 3, 2, 4, 0)
    return x.reshape((H // p) * (W // p), p * p * C)

def unpatchify(patches, p, C, H, W):
    x = patches.reshape(H // p, W // p, p, p, C).transpose(4, 0, 2, 1, 3)
    return x.reshape(C, H, W)

def sincos_1d(pos, dim):
    omega = 1.0 / 10000 ** (np.arange(dim // 2) / (dim / 2))
    a = np.outer(pos, omega)
    return np.concatenate([np.sin(a), np.cos(a)], axis=1)

def sincos_2d(h, w, dim):
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return np.concatenate([sincos_1d(ys.ravel(), dim // 2), sincos_1d(xs.ravel(), dim // 2)], axis=1)

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def attention(Q, K, V):
    return softmax(Q @ K.swapaxes(-1, -2) / np.sqrt(Q.shape[-1])) @ V

def mhsa(x, Wqkv, Wo, heads):
    n, d = x.shape
    q, k, v = np.split(x @ Wqkv, 3, axis=1)
    sh = lambda t: t.reshape(n, heads, d // heads).transpose(1, 0, 2)
    o = attention(sh(q), sh(k), sh(v))
    return o.transpose(1, 0, 2).reshape(n, d) @ Wo

def vit_params(img, patch, dim, depth, mlp_ratio, classes, channels=3):
    n = (img // patch) ** 2
    embed = patch * patch * channels * dim + dim
    tokens = dim + (n + 1) * dim
    hidden = mlp_ratio * dim
    block = 2 * dim + (3 * dim * dim + 3 * dim) + (dim * dim + dim) + 2 * dim + (dim * hidden + hidden) + (hidden * dim + dim)
    return embed + tokens + depth * block + 2 * dim + dim * classes + classes
