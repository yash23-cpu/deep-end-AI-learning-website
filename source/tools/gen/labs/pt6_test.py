import numpy as np
rng = np.random.default_rng(0)
p, tpr, fpr = 0.3, 0.9, 0.1
lim = best_of_n_limit(p, tpr, fpr)
assert np.isclose(lim, 0.27 / (0.27 + 0.07))
accs = [best_of_n_verifier_sim(p, tpr, fpr, n, 3000, np.random.default_rng(n)) for n in (1, 4, 16, 64)]
assert abs(accs[0] - p) < 0.03 and accs[1] > accs[0] + 0.2, "a verifier turns more samples into higher accuracy"
assert abs(accs[-1] - lim) < 0.03, "but accuracy saturates at the verifier's precision, not at 1"
assert best_of_n_verifier_sim(p, 1.0, 0.0, 64, 2000, rng) > 0.99, "a perfect verifier gives pass@n"
assert weighted_vote(["a", "b", "a", "c"], [0.2, 0.9, 0.3, 0.1]) == "b" and weighted_vote(["a", "b", "a"], [0.5, 0.6, 0.5]) == "a"
S, Tl = rng.normal(size=(4, 7)), rng.normal(size=(4, 7))
for T in (1.0, 3.0):
    loss, g = distill_loss_grad(S, Tl, T)
    num = np.zeros_like(S)
    for i in range(4):
        for j in range(7):
            E = np.zeros_like(S); E[i, j] = 1e-6
            num[i, j] = (distill_loss_grad(S + E, Tl, T)[0] - distill_loss_grad(S - E, Tl, T)[0]) / 2e-6
    assert np.allclose(g, num, atol=1e-6), "the T^2-scaled distillation gradient"
assert np.isclose(distill_loss_grad(Tl, Tl, 2.0)[0], 0)
d = rejection_sampling_dataset(["q1", "q2"], [["x", "y", "z"], ["u", "v"]], [[1, 0, 1], [0, 0]], max_per_prompt=1)
assert d == [("q1", "x")], "keep only verified samples; prompts with none contribute nothing"
print("all good")
