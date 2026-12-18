import numpy as np
rng = np.random.default_rng(1)
assert abs(entropy([0.5, 0.5]) - 1) < 1e-12, "a fair coin has 1 bit of entropy"
assert abs(entropy([1, 0, 0])) < 1e-12, "0 log 0 must be treated as 0"
assert abs(entropy(np.ones(8) / 8) - 3) < 1e-12
# Cover and Thomas, example 2.2.1, printed with rows y and columns x; transpose so rows are x
P = np.array([[1/8, 1/16, 1/32, 1/32], [1/16, 1/8, 1/32, 1/32], [1/16, 1/16, 1/16, 1/16], [1/4, 0, 0, 0]]).T
assert abs(entropy(P) - 27/8) < 1e-12, "joint entropy of the Cover and Thomas example is 27/8 bits"
assert abs(cond_entropy(P) - 13/8) < 1e-12, "H(Y|X) for the Cover and Thomas table is 13/8 bits"
assert abs(mutual_info(P) - 3/8) < 1e-12, "I(X;Y) for the Cover and Thomas table is 3/8 bits"
for _ in range(20):
    Q = rng.random((3, 4)); Q /= Q.sum()
    I = mutual_info(Q)
    assert I >= -1e-12, "mutual information is non-negative"
    assert abs(I - (entropy(Q.sum(1)) - cond_entropy(Q.T))) < 1e-9, "I(X;Y) = H(X) - H(X|Y)"
    indep = np.outer(Q.sum(1), Q.sum(0))
    assert abs(mutual_info(indep)) < 1e-9, "independent variables have zero mutual information"
x = rng.integers(0, 4, 200000)
assert abs(plugin_mi(x, x) - 2) < 0.01, "I(X;X) = H(X) = 2 bits for a uniform 4-valued X"
a = rng.integers(0, 10, 50); b = rng.integers(0, 10, 50)
small = plugin_mi(a, b)
assert small > 0.5, "the plug-in estimate on 50 independent samples is badly biased upwards (see the briefing)"
big = plugin_mi(rng.integers(0, 10, 200000), rng.integers(0, 10, 200000))
assert big < 0.01, "with lots of data the bias shrinks"
print("all good")
