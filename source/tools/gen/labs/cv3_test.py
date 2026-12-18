import numpy as np
rng = np.random.default_rng(0)
def conv(x, w, s, p):
    N, C, H, W = x.shape; F, _, k, _ = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    Ho, Wo = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    o = np.zeros((N, F, Ho, Wo))
    for i in range(Ho):
        for j in range(Wo):
            o[:, :, i, j] = np.einsum("nckl,fckl->nf", xp[:, :, i * s:i * s + k, j * s:j * s + k], w)
    return o
for s, p in [(1, 0), (2, 1), (2, 0)]:
    w = rng.normal(size=(3, 2, 3, 3))
    x = rng.normal(size=(2, 2, 7, 7))
    y = conv(x, w, s, p)
    g = rng.normal(size=y.shape)
    z = conv_transpose2d(g, w, s, p)
    assert z.shape == x.shape, f"transposed conv should map back to the input shape (stride {s}, pad {p})"
    assert abs(np.sum(y * g) - np.sum(x * z)) < 1e-9, "transposed convolution is the adjoint of convolution: <conv(x), g> = <x, convT(g)>"
img = rng.normal(size=(1, 2, 4, 5))
up = bilinear_upsample(img, 2)
assert up.shape == (1, 2, 8, 10)
assert np.allclose(bilinear_upsample(np.full((1, 1, 3, 3), 7.0), 3), 7), "upsampling a constant image gives the same constant"
r = np.arange(4.0)[None, None, None, :] * np.ones((1, 1, 2, 1))
u = bilinear_upsample(r, 2)[0, 0, 0]
assert np.allclose(u, [0, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3]), "half-pixel centres, clamped at the borders"
t = (rng.random((16, 16)) < 0.2).astype(float)
assert dice_loss(t, t)[0] < 1e-12 and abs(dice_loss(1 - t, t, eps=0)[0] - 1) < 1e-12
p = rng.random((16, 16))
L, gr = dice_loss(p, t)
e = np.zeros_like(p); e[3, 4] = 1e-6
assert abs((dice_loss(p + e, t)[0] - dice_loss(p - e, t)[0]) / 2e-6 - gr[3, 4]) < 1e-8, "dice gradient"
y = np.array([[0, 0, 1], [1, 2, 2]]); yh = np.array([[0, 1, 1], [1, 2, 0]])
cm = confusion_matrix(y, yh, 3)
assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]], "rows are true classes, columns predictions"
assert np.allclose(per_class_iou(cm), [1 / 3, 2 / 3, 1 / 2]) and abs(mean_iou(cm) - 0.5) < 1e-12
cm4 = np.zeros((4, 4), int); cm4[:3, :3] = cm
assert abs(mean_iou(cm4) - 0.5) < 1e-12, "classes absent from both truth and prediction are ignored"
assert dilated_kernel_size(3, 1) == 3 and dilated_kernel_size(3, 2) == 5 and dilated_kernel_size(3, 4) == 9
print("all good")
