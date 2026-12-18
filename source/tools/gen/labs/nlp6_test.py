import math
import numpy as np
z = np.array([2.0, 1.0, 0.0, -1.0])
assert np.allclose(temperature_probs(z, 1.0), np.exp(z) / np.exp(z).sum())
assert temperature_probs(z, 0.05)[0] > 0.999 and np.allclose(temperature_probs(z, 1e4), 0.25, atol=1e-3), "T -> 0 is greedy, T -> infinity is uniform"
assert entropy(temperature_probs(z, 0.5)) < entropy(temperature_probs(z, 1.0)) < entropy(temperature_probs(z, 2.0)), "temperature raises entropy"
assert list(np.isfinite(top_k_filter(z, 2))) == [True, True, False, False]
pr = softmax(z)
f = top_p_filter(z, 0.7)
assert list(np.isfinite(f)) == [True, True, False, False] and pr[0] < 0.7 <= pr[0] + pr[1], "nucleus: the smallest set whose probability reaches p"
assert list(np.isfinite(top_p_filter(z, pr[0]))) == [True, False, False, False], "a set that exactly reaches p is enough"
rng = np.random.default_rng(0)
draws = [sample_token(z, rng, T=1.0, k=2) for _ in range(4000)]
assert set(draws) <= {0, 1} and abs(np.mean(np.array(draws) == 0) - 1 / (1 + math.e ** -1)) < 0.03, "top-k renormalises over the kept tokens"
assert abs(entropy([0.5, 0.5, 0]) - math.log(2)) < 1e-12
c = "the cat was found under the bed".split(); r = "the cat was under the bed".split()
assert lcs_len(c, r) == 6 and abs(rouge_l(c, r) - 2 * (6 / 7) * 1 / (6 / 7 + 1)) < 1e-12, "ROUGE-L is the F-measure of the longest common subsequence"
assert rouge_l(["a"], ["b"]) == 0.0
assert abs(distinct_n([["a", "b", "a", "b"], ["a", "b"]], 2) - 2 / 4) < 1e-12, "distinct bigrams over all bigrams"
assert pass_at_k(10, 0, 1) == 0 and pass_at_k(10, 10, 5) == 1.0
assert abs(pass_at_k(10, 3, 1) - 0.3) < 1e-12, "pass@1 is the fraction correct"
est = np.mean([pass_at_k(20, 5, 5) for _ in range(1)])
sims = []
r2 = np.random.default_rng(1)
for _ in range(20000):
    pick = r2.choice(20, 5, replace=False)
    sims.append(np.any(pick < 5))
assert abs(est - np.mean(sims)) < 0.01, "the estimator equals the chance that k of the n samples include a correct one"
print("all good")
