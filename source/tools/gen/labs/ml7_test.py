import numpy as np
assert pac_sample_complexity(2 ** 20, 0.01, 0.05) == 1686, "(ln|H| + ln(1/delta)) / eps, rounded up"
assert abs(agnostic_bound(1000, 10000, 0.05) - np.sqrt((np.log(1000) + np.log(40)) / 20000)) < 1e-12
assert len(interval_labelings([0.3, 0.1])) == 4, "intervals shatter any two distinct points"
L3 = interval_labelings([1, 2, 3])
assert len(L3) == 7 and (1, 0, 1) not in L3, "intervals cannot produce the labelling 1, 0, 1"
assert len(interval_labelings(list(range(6)))) == 1 + 6 * 7 // 2, "1 + n(n+1)/2 labellings, the polynomial growth Sauer's lemma predicts"
assert rect_shatters([(0, 1), (1, 0), (0, -1), (-1, 0)]), "axis-aligned rectangles shatter a diamond"
assert not rect_shatters([(0, 0), (1, 0), (2, 0), (3, 0)]), "four collinear points cannot be shattered"
rng = np.random.default_rng(2)
assert not any(rect_shatters(rng.normal(size=(5, 2))) for _ in range(30)), "no five points can be shattered: the VC dimension is 4"
r = {n: rademacher_thresholds(rng.normal(size=n), 400, 0) for n in (25, 100, 400)}
assert r[25] > r[100] > r[400], f"Rademacher complexity shrinks with n: {r}"
assert 1.5 < r[25] / r[400] < 6, f"roughly like 1/sqrt(n): ratio {r[25] / r[400]}"
ps = [10, 20, 40, 80, 400]
e = dict(zip(ps, double_descent(40, ps, 10, 0.5, 15, 1)))
assert e[40] > 3 * e[20] and e[40] > 3 * e[400], f"test error should peak at the interpolation threshold p = n: {e}"
assert e[400] < e[80], f"past the threshold, more features should help: {e}"
print("all good")
