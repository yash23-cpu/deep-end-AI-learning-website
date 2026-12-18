import numpy as np
assert extract_boxed("so the answer is \\boxed{42}.") == "42"
assert extract_boxed("\\boxed{1} then finally \\boxed{2^{10} + x_{1}}") == "2^{10} + x_{1}", "take the last box and match nested braces"
assert extract_boxed("no box here") is None and extract_boxed("\\boxed{unclosed") is None
assert majority_vote(["3", "5", "3", None, "5", "7"]) == "3", "ties go to the answer seen first"
assert majority_vote([None, None]) is None
rng = np.random.default_rng(0)
a1 = self_consistency_accuracy(0.4, 10, 1, 3000, rng)
a15 = self_consistency_accuracy(0.4, 10, 15, 3000, rng)
assert abs(a1 - 0.4) < 0.03 and a15 > 0.9, "voting amplifies a plurality: 40% correct beats 10 scattered wrong answers"
a_bad = self_consistency_accuracy(0.3, 1, 15, 3000, rng)
assert a_bad < 0.1, "but amplifies a consistent wrong answer just as well"
adv = grpo_advantages([1, 0, 0, 1, 1, 0, 0, 0])
assert np.isclose(adv.mean(), 0) and np.isclose(adv.std(), 1, atol=1e-5) and adv[0] > 0 > adv[1]
assert np.allclose(grpo_advantages([1, 1, 1, 1]), 0), "a group that all succeeds (or all fails) gives no learning signal"
assert np.allclose(grpo_advantages([1, 0], scale=False), [0.5, -0.5])
G, T = 4, 6
rng = np.random.default_rng(1)
lo = rng.normal(-1, 0.3, (G, T)); lref = lo + rng.normal(0, 0.05, (G, T)); A = np.array([1.0, -1.0, 0.5, -0.5])
mask = np.ones((G, T)); mask[1, 2:] = 0; mask[3, 4:] = 0
L0 = grpo_loss(lo, lo, lo, A, mask, beta=0.0)
per_seq = [-(A[i] * mask[i]).sum() / mask[i].sum() for i in range(G)]
assert np.isclose(L0, np.mean(per_seq)), "at the old policy with no KL, the loss is minus the mean advantage per sequence"
Lt = grpo_loss(lo, lo, lo, A, mask, beta=0.0, token_level=True)
assert np.isclose(Lt, -(A[:, None] * mask).sum() / mask.sum())
assert grpo_loss(lo, lo, lref, A, mask, beta=0.1) > grpo_loss(lo, lo, lo, A, mask, beta=0.1), "the k3 KL penalty is positive away from the reference"
ln = lo.copy(); ln[0] += 1.0
assert np.isclose(grpo_loss(ln, lo, ln, A, mask, beta=0.0, token_level=True), Lt - 0.2 * A[0] * mask[0].sum() / mask.sum()), "a positive-advantage sequence's gain is capped at ratio 1 + eps"
print("all good")
