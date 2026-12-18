import numpy as np
rng = np.random.default_rng(0)
for P, N in [(2, 10), (4, 16), (5, 23), (8, 64)]:
    arrs = [rng.normal(size=N) for _ in range(P)]
    out, sent = ring_allreduce(arrs)
    total = np.sum(arrs, axis=0)
    assert all(np.allclose(o, total) for o in out), "every worker ends with the full sum"
    if N % P == 0:
        assert np.allclose(sent, 2 * (P - 1) / P * N), "each worker sends 2(P-1)/P of the data, independent of P for large P"
owned, s = reduce_scatter([np.arange(8.0), np.ones(8), np.full(8, 2.0), np.zeros(8)])
tot = np.arange(8.0) + 3
assert sorted(np.concatenate(owned).tolist()) == sorted(tot.tolist()) and all(len(o) == 2 for o in owned), "reduce-scatter leaves each worker one fully reduced chunk"
assert np.allclose(owned[0], tot[2:4]), "worker r owns chunk (r + 1) mod P"
g, _ = all_gather([np.array([1.0]), np.array([2.0]), np.array([0.0])])
assert all(np.allclose(x, [0.0, 1.0, 2.0]) for x in g)
nb = 1e9
assert np.isclose(allreduce_time(nb, 8, 5e-6, 1 / 100e9), 14 * 5e-6 + 1.75 * nb / 100e9)
assert allreduce_time(1e3, 64, 5e-6, 1 / 100e9, "tree") < allreduce_time(1e3, 64, 5e-6, 1 / 100e9, "ring"), "small messages: latency dominates, trees win"
assert allreduce_time(1e9, 64, 5e-6, 1 / 100e9, "ring") < allreduce_time(1e9, 64, 5e-6, 1 / 100e9, "tree"), "large messages: bandwidth dominates, rings win"
b = bucket_gradients([10, 30, 5, 40, 20], 50)
assert b == [[4, 3], [2, 1, 0]], "buckets fill in reverse layer order, matching the order gradients become ready in backward"
assert sorted(sum(bucket_gradients([1] * 7, 3), [])) == list(range(7))
print("all good")
