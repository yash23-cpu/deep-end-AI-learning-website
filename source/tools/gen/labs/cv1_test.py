import numpy as np
assert conv_params(64, 128, 3) == 73856 and conv_params(64, 128, 3, bias=False) == 73728
assert conv_params(64, 64, 3, groups=64, bias=False) == 576, "a depthwise 3x3 convolution has one 3x3 filter per channel"
assert conv_macs(64, 128, 3, 56, 56) == 64 * 9 * 128 * 56 * 56
full = conv_macs(256, 256, 3, 14, 14)
sep = conv_macs(256, 256, 3, 14, 14, groups=256) + conv_macs(256, 256, 1, 14, 14)
assert abs(full / sep - 1 / (1 / 256 + 1 / 9)) < 1e-9, "the depthwise-separable saving is 1 / (1/C_out + 1/k^2)"
def ref_conv(x, w):
    N, C, H, W = x.shape; F, _, k, _ = w.shape; p = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    o = np.zeros((N, F, H, W))
    for i in range(H):
        for j in range(W):
            o[:, :, i, j] = np.einsum("nckl,fckl->nf", xp[:, :, i:i + k, j:j + k], w)
    return o
rng = np.random.default_rng(0)
x = rng.normal(size=(2, 3, 6, 5)); wd = rng.normal(size=(3, 3, 3)); wp = rng.normal(size=(4, 3))
assert np.allclose(depthwise_conv(x, wd)[:, 1], ref_conv(x[:, 1:2], wd[1][None, None])[:, 0]), "depthwise: each channel convolved with its own filter, same padding"
assert np.allclose(separable_conv(x, wd, wp), ref_conv(x, separable_as_full(wd, wp))), "a separable convolution equals a full convolution with a rank-1 (per output-input pair) kernel"
assert bottleneck_params(64) == 17 * 64 * 64, "1x1 down, 3x3, 1x1 up, with expansion 4 and no biases"
w = rng.normal(size=(4, 3, 3, 3)); b = rng.normal(size=4)
gamma, beta, mean, var = rng.normal(size=4), rng.normal(size=4), rng.normal(size=4), rng.random(4) + 0.5
y = ref_conv(x, w) + b[None, :, None, None]
bn = gamma[None, :, None, None] * (y - mean[None, :, None, None]) / np.sqrt(var[None, :, None, None] + 1e-5) + beta[None, :, None, None]
wf, bf = fold_batchnorm(w, b, gamma, beta, mean, var)
assert np.allclose(ref_conv(x, wf) + bf[None, :, None, None], bn), "folding inference-time batch norm into the convolution must not change the output"
d, wdt, r, fl = efficientnet_multipliers(3)
assert abs(d - 1.728) < 1e-9 and abs(r - 1.15 ** 3) < 1e-12
assert abs(fl - 1.92 ** 3) < 0.05 * 1.92 ** 3 and 1.9 < (1.2 * 1.1 ** 2 * 1.15 ** 2) < 2.0, "compound scaling roughly doubles FLOPs per unit of phi"
print("all good")
