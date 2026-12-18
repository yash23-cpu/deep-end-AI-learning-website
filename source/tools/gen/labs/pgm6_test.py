import numpy as np
assert len(grid_edges(3)) == 12 and len(grid_edges(4)) == 24
logZ0, m0 = ising_exact(0.0, 0.0, 3)
assert abs(logZ0 - 9 * np.log(2)) < 1e-9 and np.allclose(m0, 0), "with no couplings or field, Z = 2^9"
logZh, mh = ising_exact(0.0, 0.5, 3)
assert np.allclose(mh, np.tanh(0.5)), "independent spins in a field h have mean tanh(h)"
for J, h in [(0.1, 0.2), (0.3, 0.1), (0.6, 0.0), (-0.4, 0.3)]:
    logZ, marg = ising_exact(J, h, 3)
    m = mean_field(J, h, 3)
    elbo = mf_elbo(J, h, 3, m)
    assert elbo <= logZ + 1e-9, "the mean-field objective is a lower bound on log Z"
    assert np.all(np.abs(m) <= 1)
    if abs(J) <= 0.1:
        assert np.allclose(m, marg, atol=0.02) and logZ - elbo < 0.1, "weak coupling: mean field is nearly exact"
    m2 = mean_field(J, h, 3, init=np.full(9, -0.9))
    assert mf_elbo(J, h, 3, m2) <= logZ + 1e-9
logZ, marg = ising_exact(0.6, 0.0, 3)
mp = mean_field(0.6, 0.0, 3, init=np.full(9, 0.5))
mn = mean_field(0.6, 0.0, 3, init=np.full(9, -0.5))
assert np.allclose(marg, 0, atol=1e-9), "by symmetry the exact magnetisation is zero at h = 0"
assert mp.mean() > 0.5 and mn.mean() < -0.5, "strong coupling: mean field breaks the symmetry and picks one mode"
assert abs(mf_elbo(0.6, 0.0, 3, mp) - mf_elbo(0.6, 0.0, 3, mn)) < 1e-9
print("all good")
