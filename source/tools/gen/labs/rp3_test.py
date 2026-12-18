import numpy as np
rng = np.random.default_rng(0)
A = rng.normal(size=(4, 4)); A = A @ A.T
f = lambda x: 0.5 * x @ A @ x + np.sin(x).sum()
assert grad_check(f, lambda x: A @ x + np.cos(x), rng.normal(size=4)) < 1e-6
assert grad_check(f, lambda x: A @ x - np.cos(x), rng.normal(size=4)) > 1e-2, "a sign error is caught"
assert grad_check(f, lambda x: A.T @ x + np.cos(x), rng.normal(size=4)) < 1e-6
params = mlp_init([5, 16, 3], rng)
X = rng.normal(size=(8, 5)); y = rng.integers(0, 3, 8)
loss, grads = mlp_loss_grad(params, X, y)
assert abs(loss - np.log(3)) < 0.5, "initial loss is near log(classes)"
flat = lambda ps: np.concatenate([np.concatenate([W.ravel(), b]) for W, b in ps])
shapes = [(W.shape, b.shape) for W, b in params]
def unflat(v):
    out, i = [], 0
    for (ws, bs) in shapes:
        nw = ws[0] * ws[1]; out.append((v[i:i + nw].reshape(ws), v[i + nw:i + nw + bs[0]])); i += nw + bs[0]
    return out
v0 = flat(params)
assert grad_check(lambda v: mlp_loss_grad(unflat(v), X, y)[0], lambda v: flat(mlp_loss_grad(unflat(v), X, y)[1]), v0) < 1e-5, "backprop matches finite differences"
_, losses = train_tiny(params, X, y, 0.5, 1500)
assert losses[-1] < 0.02, "a correct model can memorise eight random labels: overfit one batch first"
assert np.allclose(flat(params), v0), "training does not modify the caller's parameters"
Xr = rng.normal(size=(200, 5)); yr = (Xr[:, 0] + Xr[:, 1] > 0).astype(int) + (Xr[:, 2] > 1)
pr = mlp_init([5, 16, 3], rng)
with np.errstate(all="ignore"):
    rt = lr_range_test(pr, Xr, yr, [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0], 50)
assert len(rt) == 6 and rt[0] > rt[2] > rt[4] and rt[5] > 5 * rt[4] and rt[5] > rt[0], "too small barely moves, too large blows up"
train = ["The cat sat on the mat.", "Gradient descent converges!", "Hello   World"]
test = ["hello world", "the cat sat on the mat", "something new", "GRADIENT descent converges"]
assert find_exact_leaks(train, test) == [0, 1, 3], "normalised duplicates are leaks"
a = shingles("the quick brown fox jumps over the lazy dog near the old river bank today")
b = shingles("the quick brown fox jumps over the lazy cat near the old river bank today")
j = jaccard(a, b)
est = jaccard_estimate(minhash(a, 256), minhash(b, 256))
assert abs(est - j) < 0.1 and j < 0.8, f"MinHash estimates Jaccard similarity ({est:.2f} vs {j:.2f})"
assert jaccard_estimate(minhash(a, 64), minhash(a, 64)) == 1.0 and jaccard_estimate(minhash(a, 64), minhash(shingles("entirely unrelated words appear in this sentence"), 64)) < 0.1
print("all good")
