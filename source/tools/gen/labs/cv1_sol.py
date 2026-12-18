import numpy as np

def conv_params(cin, cout, k, groups=1, bias=True):
    return cin // groups * k * k * cout + (cout if bias else 0)

def conv_macs(cin, cout, k, hout, wout, groups=1):
    return cin // groups * k * k * cout * hout * wout

def depthwise_conv(x, wd):
    N, C, H, W = x.shape
    k = wd.shape[-1]
    p = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    out = np.zeros((N, C, H, W))
    for u in range(k):
        for v in range(k):
            out += xp[:, :, u:u + H, v:v + W] * wd[None, :, u, v, None, None]
    return out

def pointwise_conv(x, wp):
    return np.einsum("nchw,fc->nfhw", x, wp)

def separable_conv(x, wd, wp):
    return pointwise_conv(depthwise_conv(x, wd), wp)

def separable_as_full(wd, wp):
    return wp[:, :, None, None] * wd[None, :, :, :]

def bottleneck_params(c, expansion=4):
    return expansion * c * c + 9 * c * c + c * expansion * c

def fold_batchnorm(w, b, gamma, beta, mean, var, eps=1e-5):
    s = gamma / np.sqrt(var + eps)
    return w * s[:, None, None, None], (b - mean) * s + beta

def efficientnet_multipliers(phi, alpha=1.2, beta=1.1, gamma=1.15):
    return alpha ** phi, beta ** phi, gamma ** phi, (alpha * beta ** 2 * gamma ** 2) ** phi
