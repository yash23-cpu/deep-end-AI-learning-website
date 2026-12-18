import math
import numpy as np
rng = np.random.default_rng(0)
s = rng.normal(size=4); Hs = rng.normal(size=(6, 5)); Wa = rng.normal(size=(4, 3)); Ua = rng.normal(size=(5, 3)); va = rng.normal(size=3)
ctx, a = additive_attention(s, Hs, Wa, Ua, va)
e = np.array([va @ np.tanh(Wa.T @ s + Ua.T @ h) for h in Hs])
assert np.allclose(a, np.exp(e) / np.exp(e).sum()) and np.allclose(ctx, a @ Hs), "Bahdanau attention: softmax of v^T tanh(W s + U h_j)"
V, BOS, EOS = 5, 0, 1
table = {(0,): [-9, -9, np.log(0.6), np.log(0.4), -9],
         (0, 2): [-9, np.log(0.3), np.log(0.35), np.log(0.35), -9],
         (0, 3): [-9, np.log(0.9), np.log(0.05), np.log(0.05), -9]}
def lm(prefix):
    return np.array(table.get(prefix, [-9, 0.0, -9, -9, -9]), float)
g, gs = greedy_decode(lm, BOS, EOS, 5)
assert g[:2] == [0, 2], "greedy takes the locally best first token"
bseq, bs = beam_search(lm, BOS, EOS, 2, 5)
assert bseq == [0, 3, 1] and abs(bs - np.log(0.4 * 0.9)) < 1e-9, "beam search with width 2 finds the better sequence greedy missed"
assert bs > gs, "beam's score beats greedy's here"
assert beam_search(lm, BOS, EOS, 1, 5)[0][:2] == [0, 2], "beam width 1 is greedy"
long_tab = {(0,): [-9, np.log(0.5), np.log(0.5), -9, -9], (0, 2): [-9, np.log(0.9), np.log(0.1), -9, -9]}
lm2 = lambda p: np.array(long_tab.get(p, [-9, 0.0, -9, -9, -9]), float)
assert beam_search(lm2, BOS, EOS, 3, 5, alpha=0.0)[0] == [0, 1], "without normalisation, short outputs win ties"
assert beam_search(lm2, BOS, EOS, 3, 5, alpha=1.0)[0] == [0, 2, 1], "dividing by length favours the longer, per-token likelier output"
c = "the cat sat on the mat".split(); r = "the cat is on the mat".split()
assert ngrams(c, 2)[("the", "cat")] == 1 and sum(ngrams(c, 3).values()) == 4
assert abs(corpus_bleu([c], [[r]], 3) - 0.5) < 1e-12, "BLEU-3 here is (5/6 * 3/5 * 1/4)^(1/3) = 0.5"
assert corpus_bleu([c], [[r]], 4) == 0.0, "no matching 4-grams: unsmoothed BLEU-4 is 0"
assert abs(corpus_bleu([["the", "cat"]], [[c]], 2) - math.exp(1 - 6 / 2)) < 1e-12, "brevity penalty exp(1 - r/c) for short candidates"
assert abs(corpus_bleu([["the", "the", "the"]], [[["the", "cat"]]], 1) - 1 / 3) < 1e-12, "clip counts by the reference count"
assert corpus_bleu([c, r], [[r], [r, c]], 4) < 1 and corpus_bleu([r], [[c, r]], 4) == 1.0, "multiple references: clip by the max count across references"
print("all good")
