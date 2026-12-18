import numpy as np
rng = np.random.default_rng(0)
P = ["data", "arch", "aug"]
add = {"data": 3.0, "arch": 1.0, "aug": 0.5}
v_add = lambda S: sum(add[p] for p in S)
for f in (shapley_values, leave_one_out, add_one_in):
    r = f(P, v_add)
    assert all(np.isclose(r[p], add[p]) for p in P), "in an additive world every method agrees"
def v_comp(S):
    return 4.0 * ("data" in S and "arch" in S) + 1.0 * ("aug" in S)
sh, lo, ad = shapley_values(P, v_comp), leave_one_out(P, v_comp), add_one_in(P, v_comp)
assert np.isclose(sum(sh.values()), v_comp(frozenset(P)) - v_comp(frozenset())), "Shapley values add up to the total gain (efficiency)"
assert np.isclose(sh["data"], 2) and np.isclose(sh["arch"], 2) and np.isclose(sh["aug"], 1), "complementary parts split their joint gain"
assert sum(lo.values()) > 5 and sum(ad.values()) < 5, "ablating one part over-credits complements; adding one part under-credits them"
v4 = lambda S: len(S) ** 2
sh4 = shapley_values(list("abcd"), v4)
assert all(np.isclose(x, 4) for x in sh4.values()), "symmetric players get equal shares"
D = full_factorial(3)
assert D.shape == (8, 3) and np.all(D.sum(0) == 0) and np.allclose(D.T @ D, 8 * np.eye(3)), "an orthogonal design"
beta = np.array([2.0, -1.0, 0.0])
reps = 20
Dr = np.repeat(D, reps, axis=0)
y = 10 + Dr @ beta / 2 + 0.75 * Dr[:, 0] * Dr[:, 1] + rng.normal(0, 1, len(Dr))
main, inter = factorial_effects(Dr, y)
se = effect_se(1.0, len(Dr))
assert np.isclose(se, 2 / np.sqrt(160))
assert all(abs(main[j] - beta[j]) < 3 * se for j in range(3)), "main effects recovered"
assert abs(inter[(0, 1)] - 1.5) < 3 * se and abs(inter[(0, 2)]) < 3 * se and abs(inter[(1, 2)]) < 3 * se, "and the planted interaction, which one-at-a-time ablations cannot see"
print("all good")
