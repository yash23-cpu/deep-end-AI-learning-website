import numpy as np

def out_size(n, k, stride, pad):
    return (n + 2 * pad - k) // stride + 1

def im2col(x, kh, kw, stride, pad):
    N, C, H, W = x.shape
    Ho, Wo = out_size(H, kh, stride, pad), out_size(W, kw, stride, pad)
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols = np.empty((N, Ho, Wo, C, kh, kw))
    for i in range(kh):
        for j in range(kw):
            cols[:, :, :, :, i, j] = xp[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride].transpose(0, 2, 3, 1)
    return cols.reshape(N * Ho * Wo, C * kh * kw)

def conv2d(x, w, b, stride=1, pad=0):
    N, C, H, W = x.shape
    F, _, kh, kw = w.shape
    Ho, Wo = out_size(H, kh, stride, pad), out_size(W, kw, stride, pad)
    cols = im2col(x, kh, kw, stride, pad)
    out = (cols @ w.reshape(F, -1).T + b).reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)
    return out, (x.shape, cols, w, stride, pad)

def conv2d_backward(dout, cache):
    (N, C, H, W), cols, w, stride, pad = cache
    F, _, kh, kw = w.shape
    Ho, Wo = dout.shape[2], dout.shape[3]
    d = dout.transpose(0, 2, 3, 1).reshape(-1, F)
    dw = (d.T @ cols).reshape(w.shape)
    db = d.sum(axis=0)
    dcols = (d @ w.reshape(F, -1)).reshape(N, Ho, Wo, C, kh, kw)
    dxp = np.zeros((N, C, H + 2 * pad, W + 2 * pad))
    for i in range(kh):
        for j in range(kw):
            dxp[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, pad:pad + H, pad:pad + W], dw, db

def maxpool2d(x, k):
    N, C, H, W = x.shape
    r = x[:, :, :H - H % k, :W - W % k].reshape(N, C, H // k, k, W // k, k)
    out = r.max(axis=(3, 5))
    return out, (x.shape, r, out, k)

def maxpool2d_backward(dout, cache):
    shape, r, out, k = cache
    N, C, H, W = shape
    m = (r == out[:, :, :, None, :, None])
    first = m.reshape(N, C, H // k, k, W // k, k).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H // k, W // k, k * k)
    first = (np.cumsum(first, axis=-1) == 1) & first
    first = first.reshape(N, C, H // k, W // k, k, k).transpose(0, 1, 2, 4, 3, 5)
    dx = np.zeros(shape)
    dx[:, :, :H - H % k, :W - W % k] = (first * dout[:, :, :, None, :, None]).reshape(N, C, H - H % k, W - W % k)
    return dx

def receptive_field(layers):
    rf, jump = 1, 1
    for k, s in layers:
        rf += (k - 1) * jump
        jump *= s
    return rf
