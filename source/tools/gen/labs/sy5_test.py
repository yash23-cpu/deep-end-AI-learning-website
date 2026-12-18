import numpy as np
p = CHINCHILLA
C = 5.76e23
N, D = compute_optimal(C, **p)
assert np.isclose(6 * N * D, C)
Ns = np.logspace(9, 12, 4000)
Lg = chinchilla_loss(Ns, C / (6 * Ns), **p)
assert abs(np.log(Ns[Lg.argmin()] / N)) < 0.01, "the closed form matches a numerical search along the iso-FLOP curve"
assert 20e9 < N < 60e9 and 50 < D / N < 120, "the published parametric fit puts Gopher's budget at about 32B parameters and roughly 90 tokens per parameter"
N2, D2 = compute_optimal(10 * C, **p)
assert np.isclose(np.log(N2 / N) / np.log(10), p["beta"] / (p["alpha"] + p["beta"])), "optimal size grows as C^(beta/(alpha+beta))"
rng = np.random.default_rng(0)
x = np.logspace(18, 22, 12); y = 3.0 * x ** -0.05 * np.exp(rng.normal(0, 0.002, 12))
a, b = fit_power_law(x, y)
assert abs(b - 0.05) < 0.003 and abs(np.log(a / 3.0)) < 0.15
y2 = 1.7 + 50 * x ** -0.08
E, a2, b2 = fit_with_floor(x, y2, np.linspace(0, 2.5, 251))
assert abs(E - 1.7) < 0.02 and abs(b2 - 0.08) < 0.01, "an irreducible floor must be fitted, or the exponent is badly wrong"
assert fit_power_law(x, y2)[1] < 0.04
Nt = 7e9; tgt = chinchilla_loss(Nt, 20 * Nt, **p)
assert np.isclose(tokens_for_loss(tgt, Nt, **p), 20 * Nt, rtol=1e-9)
assert tokens_for_loss(1.0, Nt, **p) == np.inf, "below the floor no amount of data suffices"
grid = np.logspace(9, 11, 600)
n0, d0, c0 = min_cost_for_loss(tgt, 0.0, grid, **p)
n1, d1, c1 = min_cost_for_loss(tgt, 2e13, grid, **p)
assert n1 < n0 and d1 > d0, "when the model will serve many tokens, train a smaller model on more data"
assert c1 <= 6 * n0 * d0 + 2 * n0 * 2e13 + 1
print("all good")
