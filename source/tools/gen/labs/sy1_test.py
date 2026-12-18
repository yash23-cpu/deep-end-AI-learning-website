import numpy as np
assert matmul_flops(2, 3, 4) == 48 and matmul_bytes(2, 3, 4) == 2 * (8 + 12 + 6)
I_vec = arithmetic_intensity(1, 4096, 4096)
assert abs(I_vec - 1.0) < 0.01, "a matrix-vector product in bf16 does about 1 FLOP per byte"
I_big = arithmetic_intensity(4096, 4096, 4096)
assert np.isclose(I_big, 4096 / 3), "a square n x n matmul has intensity n/3 in bf16"
assert roofline(989e12, 3.35e12, 1.0) == 3.35e12 and roofline(989e12, 3.35e12, 1000) == 989e12
ridge = 989e12 / 3.35e12
assert arithmetic_intensity(64, 4096, 4096) < ridge < arithmetic_intensity(512, 4096, 4096), "batching tokens moves a matmul from memory-bound to compute-bound"
fpt = model_flops_per_token(7e9, 32, 4096, 4096)
assert np.isclose(fpt, 6 * 7e9 + 12 * 32 * 4096 * 4096)
assert np.isclose(mfu(3000, 6 * 7e9, 989e12), 3000 * 4.2e10 / 989e12)
rng = np.random.default_rng(0)
A, B = rng.normal(size=(64, 48)), rng.normal(size=(48, 32))
for t in (8, 16):
    C, loads = blocked_matmul(A, B, t)
    assert np.allclose(C, A @ B)
    assert loads == 64 * 32 * 48 * 2 // t, "each output tile streams a row panel of A and a column panel of B: 2mnk/t elements"
assert blocked_matmul(A, B, 16)[1] * 2 == blocked_matmul(A, B, 8)[1], "doubling the tile halves the traffic"
assert np.isclose(amdahl(0.95, 1e9), 20, rtol=1e-6), "5% serial work caps speedup at 20x"
assert np.isclose(amdahl(0.9, 10), 1 / (0.1 + 0.09))
print("all good")
