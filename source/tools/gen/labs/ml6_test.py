import numpy as np
y = np.array([1, 1, 1, 0, 0, 0, 0, 1]); yh = np.array([1, 0, 1, 1, 0, 0, 0, 1])
assert confusion(y, yh) == (3, 1, 1, 3), "confusion returns (tp, fp, fn, tn)"
assert np.allclose(precision_recall_f1(y, yh), (0.75, 0.75, 0.75))
rng = np.random.default_rng(4)
yy = rng.random(200) < 0.3
s = np.round(yy * 0.8 + rng.normal(size=200), 1)
pairs = np.mean([(a > b) + 0.5 * (a == b) for a in s[yy] for b in s[~yy]])
assert abs(roc_auc(yy, s) - pairs) < 1e-12, "AUC = P(score of a random positive > score of a random negative), ties count half"
fpr, tpr = roc_curve(yy, s)
assert fpr[0] == 0 and tpr[0] == 0 and fpr[-1] == 1 and tpr[-1] == 1 and np.all(np.diff(fpr) >= 0)
assert abs(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2) - roc_auc(yy, s)) < 1e-12, "the trapezoidal area under roc_curve must equal roc_auc"
assert abs(roc_auc(yy, -s) - (1 - roc_auc(yy, s))) < 1e-12
assert abs(average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) - (1 + 2 / 3) / 2) < 1e-12, "average precision on a small example"
assert abs(average_precision(yy, s) - yy.mean()) > 0.1 and average_precision(yy, yy.astype(float)) == 1.0
p = rng.random(5000); lab = rng.random(5000) < p
assert ece(p, lab) < 0.03, "calibrated probabilities have small ECE"
assert abs(ece(np.full(1000, 0.9), np.r_[np.ones(500), np.zeros(500)]) - 0.4) < 1e-12, "always saying 0.9 when the rate is 0.5 gives ECE 0.4"
yc = np.r_[np.zeros(37, int), np.ones(13, int)]
folds = stratified_kfold(yc, 5, 0)
assert sorted(np.concatenate(folds).tolist()) == list(range(50)), "folds must partition the indices"
for c, tot in ((0, 37), (1, 13)):
    cnt = [np.sum(yc[f] == c) for f in folds]
    assert max(cnt) - min(cnt) <= 1, f"class {c} is not spread evenly: {cnt}"
X = rng.normal(size=(60, 3000)); yn = np.r_[np.zeros(30, int), np.ones(30, int)]
wrong = cv_accuracy(X, yn, 20, 5, 0, select_inside=False)
right = cv_accuracy(X, yn, 20, 5, 0, select_inside=True)
assert wrong > 0.85, f"selecting features on all the data leaks the labels: accuracy {wrong} on pure noise"
assert 0.25 < right < 0.75, f"selecting inside each fold gives honest chance-level accuracy on noise: {right}"
print("all good")
