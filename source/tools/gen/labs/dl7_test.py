import numpy as np
assert abs(train_flops(70e9, 1.4e12) - 5.88e23) < 1e15, "about 6 FLOPs per parameter per token: 2 forward, 4 backward"
x = np.logspace(6, 10, 20)
a, b = fit_power_law(x, 3e3 * x ** -0.3)
assert abs(a - 3e3) < 1e-6 * 3e3 and abs(b - 0.3) < 1e-9, "fit a straight line in log-log space"
rng = np.random.default_rng(0)
y = 1.7 + 400 * x ** -0.34
y = y * np.exp(0.005 * rng.normal(size=len(x)))
E, a2, b2 = fit_with_floor(x, y, np.linspace(0, 1.9, 191))
assert abs(E - 1.7) < 0.1 and abs(b2 - 0.34) < 0.05, f"recover the irreducible loss and the exponent: {E}, {b2}"
a3, b3 = fit_power_law(x, y)
assert b3 < 0.2, "ignoring the floor badly underestimates the exponent"
A, B, al, be = 406.4, 410.7, 0.34, 0.28
C = 5.76e23
N, D = chinchilla_optimal(C, A, B, al, be)
assert abs(6 * N * D - C) < 1e-6 * C, "spend exactly the compute budget"
L = lambda n: A / n ** al + B / (C / (6 * n)) ** be
assert L(N) <= min(L(0.8 * N), L(1.25 * N)), "the returned N should minimise the loss at fixed compute"
N2, D2 = chinchilla_optimal(100 * C, A, B, al, be)
assert abs(np.log(N2 / N) / np.log(100) - be / (al + be)) < 1e-9, "optimal N grows like C^(beta / (alpha + beta))"
Ns, Ds = chinchilla_optimal(1e22, 1.0, 1.0, 0.3, 0.3)
assert abs(Ns - Ds) < 1e-6 * Ns, "with symmetric exponents and constants, parameters and tokens grow equally"
d = 50
G = rng.normal(size=d); G *= 1 / np.linalg.norm(G)
g = G + 2.0 * rng.normal(size=(20000, d))
B_s = gradient_noise_scale(g)
assert abs(B_s - d * 4.0) / (d * 4.0) < 0.1, f"tr(Sigma)/|G|^2 should be about d*sigma^2/|G|^2 = 200: {B_s}"
print("all good")
