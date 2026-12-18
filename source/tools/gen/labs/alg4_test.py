import random, math, itertools
rng = random.Random(4)
for _ in range(20):
    xs = [rng.randint(-1000, 1000) for _ in range(rng.randint(1, 300))]
    k = rng.randint(1, 20)
    assert topk(iter(xs), k) == sorted(xs, reverse=True)[:k], "topk must return the k largest, largest first, from any iterable"
# toy language model over tokens a, b and end-of-sequence "</s>"
def lm(seq):
    h = hash(seq) % 1000
    r = random.Random(h)
    w = [r.random() + 0.1 for _ in range(3)]
    if len(seq) == 1:
        w[2] = 0.0001
    z = sum(w)
    return {t: math.log(x / z) for t, x in zip(["a", "b", "</s>"], w)}
best, bs = None, -1e18
for L in range(1, 6):
    for mid in itertools.product("ab", repeat=L - 1):
        seq = ("<s>",) + mid
        sc = 0.0
        for i in range(1, len(seq)):
            sc += lm(seq[:i])[seq[i]]
        sc += lm(seq)["</s>"]
        if sc > bs:
            best, bs = seq + ("</s>",), sc
out = beam_search(lm, "<s>", "</s>", 64, 5)
assert out and out[0][0] == best and abs(out[0][1] - bs) < 1e-9, "a wide beam must find the exhaustive optimum"
assert all(out[i][1] >= out[i + 1][1] for i in range(len(out) - 1)), "results must be sorted by score"
def trap(seq):
    if seq == ("<s>",):
        return {"A": math.log(0.6), "B": math.log(0.4)}
    if seq == ("<s>", "A"):
        return {"</s>": math.log(0.5), "x": math.log(0.5)}
    if seq == ("<s>", "B"):
        return {"</s>": 0.0}
    return {"</s>": 0.0}
g = beam_search(trap, "<s>", "</s>", 1, 2)
b2 = beam_search(trap, "<s>", "</s>", 2, 2)
assert g[0][0] == ("<s>", "A", "</s>"), "with k = 1 beam search is greedy and takes the trap"
assert b2[0][0] == ("<s>", "B", "</s>") and abs(b2[0][1] - math.log(0.4)) < 1e-12, "with k = 2 it should escape the trap"
pool = random.Random(11).sample(range(1 << 30), 4000)
A = set(pool[:3000]); B = set(pool[1000:])
true_j = len(A & B) / len(A | B)
s1, s2 = minhash_sig(A, 400, seed=7), minhash_sig(B, 400, seed=7)
assert len(s1) == 400
s1b = minhash_sig(set(sorted(A)), 400, seed=7)
assert s1b == s1, "the same set and seed must give the same signature"
est = est_jaccard(s1, s2)
assert abs(est - true_j) < 0.08, f"MinHash estimate {est:.3f} is far from the true Jaccard {true_j:.3f}"
assert est_jaccard(s1, s1b) == 1.0
assert abs(lsh_prob(0.8, 20, 5) - (1 - (1 - 0.8 ** 5) ** 20)) < 1e-12
assert lsh_prob(0.3, 20, 5) < 0.05 and lsh_prob(0.8, 20, 5) > 0.99, "the banding S-curve should separate 0.3 from 0.8"
print("all good")
