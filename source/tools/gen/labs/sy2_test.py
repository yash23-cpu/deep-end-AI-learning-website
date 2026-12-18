import numpy as np
N, P = 7.5e9, 64
assert zero_memory_per_gpu(N, P, 0) == 16 * N == 120e9, "7.5B parameters with mixed-precision Adam: 120 GB per GPU without sharding"
assert np.isclose(zero_memory_per_gpu(N, P, 1), 4 * N + 12 * N / P) and np.isclose(zero_memory_per_gpu(N, P, 1) / 1e9, 31.40625)
assert np.isclose(zero_memory_per_gpu(N, P, 2) / 1e9, 16.6406, atol=1e-3) and np.isclose(zero_memory_per_gpu(N, P, 3) / 1e9, 1.875)
s, b, h, a = 2048, 1, 12288, 96
full = activation_bytes_per_layer(s, b, h, a)
assert np.isclose(full, s * b * h * (34 + 5 * 96 * 2048 / 12288))
assert activation_bytes_per_layer(s, b, h, a, "selective") / full < 0.3, "selective recomputation of attention removes most activation memory at GPT-3 scale"
assert activation_bytes_per_layer(s, b, h, a, "full") == 2 * s * b * h
assert checkpoint_memory(100, 10) == 20 and checkpoint_memory(100, 1) == 101 and checkpoint_memory(100, 100) == 101
k = best_segment(100); assert k == 10 and checkpoint_memory(100, k) == 20, "checkpoint every sqrt(L) layers: memory O(sqrt L)"
assert abs(best_segment(400) - 20) <= 1
rng = np.random.default_rng(0)
Ws = [rng.normal(size=(8, 8)) * 0.4 for _ in range(16)]
x = rng.normal(size=(5, 8)); dout = rng.normal(size=(5, 8))
gf, stored = chain_backward_full(x, Ws, dout)
assert stored == 17
gc, peak = chain_backward_checkpointed(x, Ws, dout, 4)
assert all(np.allclose(p, q) for p, q in zip(gf, gc)), "recomputation gives identical gradients"
assert peak <= 4 + 4 + 1, "peak stored activations stays near L/k + k"
gc2, peak2 = chain_backward_checkpointed(x, Ws, dout, 5)
assert all(np.allclose(p, q) for p, q in zip(gf, gc2)), "segments need not divide L evenly"
e = 1e-6; W0 = Ws[0].copy(); Ws[0][1, 2] += e
lp = np.sum(chain_forward(x, Ws)[-1] * dout); Ws[0][1, 2] -= 2 * e
lm = np.sum(chain_forward(x, Ws)[-1] * dout); Ws[0][:] = W0
assert np.isclose(gf[0][1, 2], (lp - lm) / (2 * e), atol=1e-6)
print("all good")
