import numpy as np
rng = np.random.default_rng(0)
seq = rng.integers(0, 50, 20)
while len(set(seq)) < 20:
    seq = rng.integers(0, 50, 20)
toks = np.concatenate([seq, seq])
M = induction_targets(toks)
assert M[25, 6] and M[25].sum() == 1, "at position 25 (token seq[5]) attend to the token after its previous occurrence"
assert not M[:20].any(), "no repeats in the first half"
ideal = ideal_induction_pattern(toks)
assert np.allclose(ideal.sum(1), 1) and np.allclose(np.triu(ideal, 1), 0)
assert np.isclose(induction_score(ideal, toks), 1.0)
prev = np.zeros((40, 40)); prev[0, 0] = 1
for q in range(1, 40): prev[q, q - 1] = 1
assert induction_score(prev, toks) < 0.1, "a previous-token head is not an induction head"
unif = np.tril(np.ones((40, 40))); unif /= unif.sum(1, keepdims=True)
assert 0 < induction_score(unif, toks) < 0.1
L = 4.0 - 0.3 * np.log(np.arange(1, 1001))
assert np.isclose(icl_score(L), L[499] - L[49]) and icl_score(L) < 0
p, freqs = 113, [14, 35, 41]
E = fourier_embed(p, freqs)
assert E.shape == (113, 6) and np.allclose(E[0], [1, 1, 1, 0, 0, 0])
ok = all(np.argmax(clock_logits(a, b, p, freqs)) == (a + b) % p for a in range(0, p, 7) for b in range(0, p, 5))
assert ok, "the trig identities compute a + b mod p"
lg = clock_logits(3, 4, p, freqs)
assert np.isclose(lg[7], 3.0), "each frequency contributes cos(0) = 1 at the right answer"
Q, _ = np.linalg.qr(rng.normal(size=(64, 64)))
W = np.hstack([E, np.zeros((p, 58))]) @ Q + 0.05 * rng.normal(size=(p, 64))
assert key_frequencies(W, 3) == [14, 35, 41], "a rotation hides the frequencies from the neuron basis but not from the Fourier transform over tokens"
print("all good")
