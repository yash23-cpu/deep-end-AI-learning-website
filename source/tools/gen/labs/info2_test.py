import math, random, itertools
rng = random.Random(2)
def check_prefix_free(code):
    cs = list(code.values())
    for a in cs:
        for b in cs:
            assert a is b or not b.startswith(a), f"{a!r} is a prefix of {b!r}: not a prefix code"
def avg_len(p, code):
    return sum(p[s] * len(code[s]) for s in p)
p = {"a": .25, "b": .25, "c": .2, "d": .15, "e": .15}
code = huffman(p)
check_prefix_free(code)
assert abs(avg_len(p, code) - 2.3) < 1e-9, "Cover and Thomas example 5.6.1: expected length 2.3 bits"
dy = {"a": .5, "b": .25, "c": .125, "d": .125}
assert abs(avg_len(dy, huffman(dy)) - 1.75) < 1e-9, "for a dyadic distribution Huffman achieves the entropy exactly"
assert huffman({"x": 1.0}) == {"x": "0"} or len(huffman({"x": 1.0})["x"]) == 1, "a single symbol still needs one bit"
def best_possible(ws):
    n = len(ws); best = float("inf")
    for ls in itertools.product(range(1, n), repeat=n):
        if sum(2.0 ** -l for l in ls) <= 1 + 1e-12:
            best = min(best, sum(w * l for w, l in zip(ws, ls)))
    return best
for _ in range(25):
    n = rng.randint(2, 6)
    w = [rng.random() for _ in range(n)]; z = sum(w)
    q = {chr(97 + i): w[i] / z for i in range(n)}
    c = huffman(q)
    check_prefix_free(c)
    H = -sum(v * math.log2(v) for v in q.values())
    L = avg_len(q, c)
    assert H - 1e-9 <= L < H + 1, "expected length must satisfy H <= L < H + 1"
    assert abs(L - best_possible(list(q.values()))) < 1e-9, "Huffman must be optimal among all prefix codes"
    msg = [rng.choice(list(q)) for _ in range(50)]
    assert decode("".join(c[s] for s in msg), c) == msg, "decode must invert encoding"
corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
m = bpe_train(corpus, 5)
assert m == [("e", "s"), ("es", "t"), ("est", "</w>"), ("l", "o"), ("lo", "w")], f"first five merges of the Sennrich example are wrong: {m}"
m10 = bpe_train(corpus, 10)
assert m10[:5] == m, "training longer must extend, not change, the merge list"
assert bpe_apply("lowest", m10) == ["low", "est</w>"], "an unseen word should be built from learned subwords"
assert bpe_apply("newest", m10) == ["newest</w>"], "a frequent training word becomes a single token"
words = {"".join(rng.choice("abc") for _ in range(rng.randint(2, 7))): rng.randint(1, 9) for _ in range(40)}
ms = bpe_train(words, 30)
prev = sum(c * (len(w) + 1) for w, c in words.items())
for k in (5, 15, 30):
    tot = sum(c * len(bpe_apply(w, ms[:k])) for w, c in words.items())
    assert tot < prev, "each batch of merges must shorten the encoded corpus"
    prev = tot
print("all good")
