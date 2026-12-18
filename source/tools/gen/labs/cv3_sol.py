import numpy as np

def conv_transpose2d(x, w, stride=1, pad=0):
    N, C, H, W = x.shape
    _, F, k, _ = w.shape
    Ho, Wo = (H - 1) * stride + k, (W - 1) * stride + k
    out = np.zeros((N, F, Ho, Wo))
    for i in range(k):
        for j in range(k):
            out[:, :, i:i + stride * H:stride, j:j + stride * W:stride] += np.einsum("nchw,cf->nfhw", x, w[:, :, i, j])
    return out[:, :, pad:Ho - pad, pad:Wo - pad]

def bilinear_upsample(x, s):
    N, C, H, W = x.shape
    def coords(n):
        src = (np.arange(n * s) + 0.5) / s - 0.5
        src = np.clip(src, 0, n - 1)
        i0 = np.floor(src).astype(int); i1 = np.minimum(i0 + 1, n - 1)
        return i0, i1, src - i0
    y0, y1, wy = coords(H); x0, x1, wx = coords(W)
    top = x[:, :, y0, :] * (1 - wy)[None, None, :, None] + x[:, :, y1, :] * wy[None, None, :, None]
    return top[:, :, :, x0] * (1 - wx) + top[:, :, :, x1] * wx

def dice_loss(p, t, eps=1.0):
    inter = np.sum(p * t); den = np.sum(p) + np.sum(t)
    loss = 1 - (2 * inter + eps) / (den + eps)
    grad = -(2 * t * (den + eps) - (2 * inter + eps)) / (den + eps) ** 2
    return float(loss), grad

def confusion_matrix(y, yhat, K):
    cm = np.zeros((K, K), int)
    np.add.at(cm, (np.ravel(y), np.ravel(yhat)), 1)
    return cm

def per_class_iou(cm):
    tp = np.diag(cm).astype(float)
    den = cm.sum(axis=0) + cm.sum(axis=1) - tp
    return np.where(den > 0, tp / np.where(den > 0, den, 1), np.nan)

def mean_iou(cm):
    return float(np.nanmean(per_class_iou(cm)))

def dilated_kernel_size(k, d):
    return k + (k - 1) * (d - 1)
