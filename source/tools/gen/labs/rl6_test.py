import numpy as np
rng = np.random.default_rng(0)
lo = rng.normal(size=8); adv = np.array([1.0, -1.0, 2.0, -0.5, 1.0, -2.0, 0.3, -0.3])
ln = lo + np.array([0.0, 0.0, 0.5, -0.5, -0.5, 0.5, 0.1, -0.1])
r = np.exp(ln - lo)
assert np.isclose(ppo_clip_objective(lo, lo, adv), adv.mean()), "at the old policy the objective is the mean advantage"
ref = np.mean(np.minimum(r * adv, np.clip(r, 0.8, 1.2) * adv))
assert np.isclose(ppo_clip_objective(ln, lo, adv), ref)
gr = ppo_clip_grad(ln, lo, adv)
num = np.array([(ppo_clip_objective(ln + 1e-6 * np.eye(8)[i], lo, adv) - ppo_clip_objective(ln - 1e-6 * np.eye(8)[i], lo, adv)) / 2e-6 for i in range(8)])
assert np.allclose(gr, num, atol=1e-6), "the gradient matches finite differences away from the clip boundaries"
assert gr[2] == 0 and gr[3] == 0, "no incentive to move further once the ratio is clipped in the advantageous direction"
assert gr[4] != 0 and gr[5] != 0, "but the pessimistic branch still pulls the policy back when it moved the wrong way"
x = rng.normal(size=200000); logq = -0.5 * x ** 2; logp = -0.5 * (x - 0.3) ** 2
k1, k2, k3 = kl_estimators(logp, logq)
assert abs(k1.mean() - 0.045) < 0.003 and abs(k3.mean() - 0.045) < 0.003, "k1 and k3 are unbiased for KL(q || p) = 0.045"
assert np.all(k3 >= -1e-12) and k3.var() < k1.var(), "k3 is never negative and has lower variance"
assert abs(k2.mean() - 0.045) < 0.005
pi = softmax(np.array([0.5, -0.2, 0.1, 0.0])); rw = np.array([1.0, 3.0, 0.0, 2.0])
grad = pi * (rw - pi @ rw)
F = fisher_softmax(pi)
assert np.allclose(F @ np.ones(4), 0), "the softmax Fisher matrix is singular along the all-ones direction"
assert np.allclose(F @ rw, grad), "the vanilla gradient is F r"
assert np.allclose(natural_gradient(pi, grad), rw - rw.mean()), "so the natural gradient is the centred reward, independent of the current policy"
f = lambda z: softmax(z) @ rw
klf = lambda a, b: kl_categorical(softmax(a), softmax(b))
z0 = np.zeros(4)
z1, s = backtracking_step(f, klf, z0, 10 * (rw - rw.mean()), 0.01)
assert 0 < s < 1 and klf(z0, z1) <= 0.01 and f(z1) > f(z0)
assert klf(z0, z0 + 2 * s * 10 * (rw - rw.mean())) > 0.01, "twice the accepted step would leave the trust region"
print("all good")
