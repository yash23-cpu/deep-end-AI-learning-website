import numpy as np
assert abs(gini([0, 0, 1, 1]) - 0.5) < 1e-12 and gini([2, 2, 2]) == 0 and abs(gini([0, 1, 2]) - 2 / 3) < 1e-12, "gini"
X = np.array([[1.0], [2.0], [3.0], [4.0]]); y = np.array([-1.0, -1.0, 1.0, 1.0])
j, t, s, err = best_stump(X, y, np.full(4, 0.25))
assert j == 0 and 2 < t < 3 and s == 1 and err == 0, "best_stump on a separable line"
j, t, s, err = best_stump(X, -y, np.full(4, 0.25))
assert s == -1 and err == 0, "best_stump must consider both polarities"
rng = np.random.default_rng(7)
n = 300
Xc = rng.uniform(-1, 1, (n, 2)); yc = np.where((Xc ** 2).sum(axis=1) < 0.45, 1.0, -1.0)
model = adaboost(Xc, yc, 60)
bound = np.prod([2 * np.sqrt(e * (1 - e)) for _, _, e in model])
train_err = np.mean(adaboost_predict(model, Xc) != yc)
assert train_err <= bound + 1e-12, f"the training error {train_err} must respect the bound {bound}"
assert train_err < 0.08, f"AdaBoost on a disc: training error {train_err}"
assert all(e < 0.5 for _, _, e in model), "every weak learner should beat chance on the reweighted data"
Xr = rng.uniform(-3, 3, (200, 1)); yr = np.sin(Xr[:, 0]) + 0.1 * rng.normal(size=200)
assert np.allclose(predict_tree(fit_tree(Xr, yr, 0), Xr), yr.mean()), "a depth-0 tree predicts the mean"
assert np.allclose(predict_tree(fit_tree(Xr, yr, 30), Xr), yr), "an unlimited tree memorises distinct training points"
tr = fit_tree(Xr, yr, 3, min_leaf=20)
def leaves(t): return [t] if "leaf" in t else leaves(t["l"]) + leaves(t["r"])
assert len(leaves(tr)) <= 8, "depth 3 means at most 8 leaves"
counts = np.unique(predict_tree(tr, Xr), return_counts=True)[1]
assert counts.min() >= 20, "respect min_leaf"
gb = gradient_boost(Xr, yr, 80, 0.1, 2)
mses = [np.mean((yr - gb_predict((gb[0], gb[1][:k]), Xr, 0.1)) ** 2) for k in (0, 10, 40, 80)]
assert all(a > b for a, b in zip(mses, mses[1:])), f"training loss should fall: {mses}"
xt = np.linspace(-2.8, 2.8, 100)[:, None]
test = np.mean((gb_predict(gb, xt, 0.1) - np.sin(xt[:, 0])) ** 2)
assert test < 0.02, f"gradient boosting test mse {test}"
print("all good")
