import numpy as np
rng = np.random.default_rng(0)
assert review_overlap(1000, 3, 0.0, 0.25, rng) == 1.0, "noiseless reviewers always agree"
ov = np.mean([review_overlap(1000, 3, 1.5, 0.25, rng) for _ in range(5)])
assert 0.4 < ov < 0.65, f"with noisy reviewers half the accepted papers change ({ov:.2f})"
assert np.mean([review_overlap(1000, 3, 0.5, 0.25, rng) for _ in range(5)]) > ov + 0.15, "less noise, more agreement"
assert np.mean([review_overlap(1000, 12, 1.5, 0.25, rng) for _ in range(5)]) > ov, "more reviewers average out noise"
npap, nrev = 200, 20
q = rng.standard_normal(npap); bias = rng.normal(0, 1, nrev); bias -= bias.mean()
P, R, S = [], [], []
for p in range(npap):
    for r in rng.choice(nrev, 3, replace=False):
        P.append(p); R.append(r); S.append(q[p] + bias[r] + 0.3 * rng.standard_normal())
qh, bh = fit_reviewer_bias(np.array(P), np.array(R), np.array(S), npap, nrev)
assert np.isclose(bh.sum(), 0, atol=1e-8) and np.corrcoef(bh, bias)[0, 1] > 0.95, "reviewer leniency is identifiable when reviewers share papers"
raw = np.array([np.mean([s for pp, s in zip(P, S) if pp == p]) for p in range(npap)])
assert kendall_tau(qh, q) > kendall_tau(raw, q) + 0.05, "debiased scores rank papers better than raw means"
assert kendall_tau([1, 2, 3], [1, 2, 3]) == 1 and kendall_tau([1, 2, 3], [3, 2, 1]) == -1 and kendall_tau([1, 2, 3, 4], [1, 3, 2, 4]) == 4 / 6
print("all good")
