import numpy as np
rng = np.random.default_rng(0)
S, A, g = 6, 3, 0.9
P = rng.random((S, A, S)); P /= P.sum(2, keepdims=True); R = rng.normal(size=(S, A))
pi = rng.random((S, A)); pi /= pi.sum(1, keepdims=True)
v = evaluate_policy(P, R, pi, g)
Pp, rp = policy_matrices(P, R, pi)
assert np.allclose(v, rp + g * Pp @ v), "v_pi satisfies the Bellman expectation equation"
w = np.zeros(S)
for _ in range(500): w = rp + g * Pp @ w
assert np.allclose(v, w), "and equals the limit of iterative evaluation"
Q = q_from_v(P, R, v, g); assert np.allclose((pi * Q).sum(1), v)
for _ in range(10):
    a, b = rng.normal(size=S) * 5, rng.normal(size=S) * 5
    assert np.max(np.abs(bellman_optimality(P, R, a, g) - bellman_optimality(P, R, b, g))) <= g * np.max(np.abs(a - b)) + 1e-12, "the optimality operator is a gamma-contraction"
vs, pis, iters = value_iteration(P, R, g)
pp, vp, k = policy_iteration(P, R, g)
assert np.allclose(vs, vp, atol=1e-8) and np.array_equal(pis.argmax(1), pp.argmax(1)), "value and policy iteration agree"
assert np.allclose(vs, bellman_optimality(P, R, vs, g), atol=1e-8)
assert k < 10 and iters > 50, "policy iteration needs few iterations; value iteration many cheap ones"
for _ in range(20):
    rp_ = rng.random((S, A)); rp_ /= rp_.sum(1, keepdims=True)
    assert np.all(evaluate_policy(P, R, rp_, g) <= vs + 1e-8), "no policy beats the optimal value in any state"
Pg, Rg = gridworld(4, 4, goal=15)
assert np.allclose(Pg.sum(2), 1)
vg, pig, _ = value_iteration(Pg, Rg, 1.0 - 1e-9, tol=1e-9)
assert np.isclose(vg[0], -5, atol=1e-5) and np.isclose(vg[14], 0, atol=1e-5) and np.isclose(vg[15], 0), "corner to corner of a 4x4 grid takes 6 steps, the last into the goal costs 0"
Ps, Rs = gridworld(3, 4, goal=3, pits=(7,), slip=0.2)
assert np.allclose(Ps.sum(2), 1)
vsl, pisl, _ = value_iteration(Ps, Rs, 0.95)
assert pisl[2].argmax() == 1 and pisl[6].argmax() == 0, "step into the goal; next to the pit, go up rather than right"
assert vsl[6] < vsl[2] < 0
print("all good")
