import math
import numpy as np
from itertools import combinations
assert pass_at_k(10, 0, 1) == 0.0 and pass_at_k(10, 10, 5) == 1.0
assert np.isclose(pass_at_k(10, 3, 1), 0.3), "pass@1 is the fraction correct"
assert np.isclose(pass_at_k(10, 3, 2), 1 - math.comb(7, 2) / math.comb(10, 2))
assert np.isclose(pass_at_k(200, 13, 100), 1 - math.comb(187, 100) / math.comb(200, 100)), "compute stably for large n"
rng = np.random.default_rng(0)
est = []
for _ in range(4000):
    s = rng.random(20) < 0.15
    est.append(pass_at_k(20, int(s.sum()), 5))
assert abs(np.mean(est) - (1 - 0.85 ** 5)) < 0.01, "the estimator is unbiased"
m, lo, hi = mean_ci([1, 0, 1, 1, 0, 1, 0, 1])
assert np.isclose(m, 0.625) and np.isclose(hi - m, 1.96 * np.std([1, 0, 1, 1, 0, 1, 0, 1], ddof=1) / np.sqrt(8))
n = 500
skill = rng.random(n)
a = (rng.random(n) < 0.3 + 0.5 * skill).astype(float)
b = (rng.random(n) < 0.25 + 0.5 * skill).astype(float)
d, lo, hi, p = paired_bootstrap(a, b, 2000, np.random.default_rng(1))
assert np.isclose(d, a.mean() - b.mean()) and lo < d < hi
assert 0 <= p <= 1
d2, lo2, hi2, p2 = paired_bootstrap(a, a, 500, np.random.default_rng(1))
assert d2 == 0 and lo2 == 0 and hi2 == 0
x = np.array([1, 1, 0, 0, 1, 0, 1, 1, 1, 0] * 10, bool)
y = np.array([1, 0, 0, 1, 1, 0, 0, 1, 0, 0] * 10, bool)
n01, n10, chi2, pv = mcnemar(x, y)
assert (n01, n10) == (10, 30), "count the discordant pairs only"
assert np.isclose(chi2, 19 ** 2 / 40) and np.isclose(pv, math.erfc(math.sqrt(chi2 / 2))) and 0.001 < pv < 0.01
assert mcnemar(x, x)[3] == 1.0
true = np.array([4.0, 2.0, 1.0, 0.5])
Wm = np.zeros((4, 4))
r = np.random.default_rng(2)
for i, j in combinations(range(4), 2):
    for _ in range(400):
        if r.random() < true[i] / (true[i] + true[j]):
            Wm[i, j] += 1
        else:
            Wm[j, i] += 1
pbt = bradley_terry(Wm, 300)
assert np.isclose(np.prod(pbt), 1.0), "normalise to geometric mean 1"
assert np.all(np.diff(pbt) < 0) and np.allclose(np.log(pbt), np.log(true / np.exp(np.mean(np.log(true)))), atol=0.15), pbt
el = elo_scores(pbt)
assert np.isclose(el.mean(), 1000) and np.isclose(el[0] - el[1], 400 * np.log10(pbt[0] / pbt[1]))
assert np.isclose(1 / (1 + 10 ** ((el[1] - el[0]) / 400)), pbt[0] / (pbt[0] + pbt[1])), "Elo and Bradley-Terry give the same win probability"
train = "the quick brown fox jumps over the lazy dog".split()
G = ngrams(train, 3)
assert ("the", "quick", "brown") in G and len(G) == 7
assert contamination("quick brown fox jumps high".split(), G, 3) == 2 / 3
assert contamination("a b".split(), G, 3) == 0.0
print("all good")
