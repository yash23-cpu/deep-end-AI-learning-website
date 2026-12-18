import numpy as np
C = ["A", "B", "C"]
cyc = [(1, ["A", "B", "C"]), (1, ["B", "C", "A"]), (1, ["C", "A", "B"])]
W = pairwise_wins(cyc, C)
assert W[0, 1] == 2 and W[1, 2] == 2 and W[2, 0] == 2, "A beats B, B beats C, C beats A"
assert condorcet_winner(cyc, C) is None, "Condorcet's paradox: majority preference can be cyclic"
el = [(4, ["A", "B", "C"]), (3, ["B", "C", "A"]), (2, ["C", "B", "A"])]
assert plurality(el, C) == "A", "A has the most first places"
assert condorcet_winner(el, C) == "B", "but B beats every rival head to head"
assert borda(el, C) == "B"
assert kemeny(el, C) == ["B", "C", "A"], "the ranking that agrees with the most pairwise preferences"
rng = np.random.default_rng(0)
n = 200000
g = rng.integers(0, 2, n)
base = np.where(g == 0, 0.3, 0.6)
y = (rng.random(n) < base).astype(int)
score = np.clip(base + 0.25 * (2 * y - 1) + 0.15 * rng.standard_normal(n), 0, 1)
yhat = (score > 0.5).astype(int)
R = group_rates(y, yhat, g)
assert set(R) == {0, 1} and abs(R[0]["base_rate"] - 0.3) < 0.01 and abs(R[1]["base_rate"] - 0.6) < 0.01
for k in (0, 1):
    br, ppv, fnr = R[k]["base_rate"], R[k]["ppv"], 1 - R[k]["tpr"]
    assert abs(chouldechova_fpr(br, ppv, fnr) - R[k]["fpr"]) < 0.01, "FPR is fixed by the base rate, PPV and FNR"
assert np.isclose(chouldechova_fpr(0.3, 0.8, 0.2), 0.3 / 0.7 * 0.25 * 0.8)
assert not np.isclose(chouldechova_fpr(0.3, 0.8, 0.2), chouldechova_fpr(0.6, 0.8, 0.2)), "equal PPV and FNR force unequal FPR when base rates differ"
print("all good")
