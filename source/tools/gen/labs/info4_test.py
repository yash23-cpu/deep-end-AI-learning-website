import numpy as np
rng = np.random.default_rng(4)
def bsc(p): return np.array([[1 - p, p], [p, 1 - p]])
assert abs(h2(0.5) - 1) < 1e-12 and h2(0) == 0 and h2(1) == 0
assert abs(channel_mi([0.5, 0.5], bsc(0.0)) - 1) < 1e-12, "a noiseless binary channel carries 1 bit"
assert abs(channel_mi([0.5, 0.5], bsc(0.5))) < 1e-12, "a coin-flip channel carries nothing"
C, p = blahut_arimoto(bsc(0.11))
assert abs(C - (1 - h2(0.11))) < 1e-6 and np.allclose(p, [0.5, 0.5], atol=1e-4), "BSC capacity is 1 - H(p), achieved by a uniform input"
e = 0.3
C, _ = blahut_arimoto(np.array([[1 - e, e, 0], [0, e, 1 - e]]))
assert abs(C - 0.7) < 1e-6, "binary erasure channel capacity is 1 - e"
C, p = blahut_arimoto(np.array([[1.0, 0.0], [0.5, 0.5]]))
assert abs(C - np.log2(1.25)) < 1e-6, "Z-channel with crossover 1/2 has capacity log2(5/4)"
assert abs(p[1] - 0.4) < 1e-3, "and the optimal input sends the noisy symbol 40% of the time"
C, _ = blahut_arimoto(np.eye(4))
assert abs(C - 2) < 1e-6
for _ in range(20):
    W1 = rng.random((3, 4)); W1 /= W1.sum(1, keepdims=True)
    W2 = rng.random((4, 3)); W2 /= W2.sum(1, keepdims=True)
    px = rng.random(3); px /= px.sum()
    assert channel_mi(px, W1 @ W2) <= channel_mi(px, W1) + 1e-12, "data-processing inequality: I(X;Z) <= I(X;Y) for X -> Y -> Z"
    C, _ = blahut_arimoto(W1)
    assert C >= channel_mi(px, W1) - 1e-9, "capacity is the maximum over input distributions"
assert fano_min_error(0.0, 10) == 0.0
assert abs(fano_min_error(np.log2(10), 10) - 0.9) < 1e-6, "with no information about X, the best error is (K-1)/K"
pe = fano_min_error(1.0, 4)
assert abs(h2(pe) + pe * np.log2(3) - 1.0) < 1e-6, "Fano's bound should be tight at the returned error"
assert fano_min_error(0.5, 4) < pe < fano_min_error(1.5, 4)
print("all good")
