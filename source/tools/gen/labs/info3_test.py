import numpy as np
rng = np.random.default_rng(3)
p = np.array([0.5, 0.25, 0.25]); q = np.array([1/3, 1/3, 1/3])
assert abs(kl(p, p)) < 1e-12
assert abs(cross_entropy(p, q) - np.log2(3)) < 1e-12
assert abs(cross_entropy(p, q) - (kl(p, q) + 1.5)) < 1e-12, "H(p, q) = H(p) + KL(p || q), and H(p) = 1.5 bits here"
assert kl([0.5, 0.5], [1.0, 0.0]) == float("inf"), "q = 0 where p > 0 makes KL infinite"
assert abs(kl([1.0, 0.0], [0.5, 0.5]) - 1) < 1e-12, "terms with p = 0 contribute nothing"
for _ in range(30):
    a = rng.random(5); a /= a.sum(); b = rng.random(5); b /= b.sum()
    assert kl(a, b) >= 0, "Gibbs' inequality: KL is non-negative"
text = ("the quick brown fox jumps over the lazy dog and the cat sat on the mat while the dog ran after the fox " * 20)
train, test = text[:1600], text[1600:]
V = len(set(text))
p_small = bigram_ppl(train, test, 0.01)
p_huge = bigram_ppl(train, test, 1e6)
assert abs(p_huge - V) / V < 0.01, "with enormous smoothing the model is uniform, so perplexity equals the vocabulary size"
assert p_small < 3.5, "a bigram model should predict repetitive English text well (far below the 27-character vocabulary)"
assert bigram_ppl(train, test, 1.0) > p_small, "more smoothing than needed hurts on in-distribution text"
assert bigram_ppl(train, train, 0.01) <= p_small + 0.2, "perplexity on training text should not be worse than on held-out text"
x = np.linspace(-8, 8, 401)
mix = 0.5 * np.exp(-0.5 * ((x - 2.5) / 0.7) ** 2) + 0.5 * np.exp(-0.5 * ((x + 2.5) / 0.7) ** 2)
mix /= mix.sum()
mf, sf = fit_gaussian(x, mix, "forward")
mr, sr = fit_gaussian(x, mix, "reverse")
assert abs(mf) < 0.15 and sf > 2, "forward KL (mass-covering) should centre between the modes with a wide spread"
assert abs(abs(mr) - 2.5) < 0.2 and sr < 1, "reverse KL (mode-seeking) should lock onto one mode"
print("all good")
