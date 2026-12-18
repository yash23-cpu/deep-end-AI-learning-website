import numpy as np
assert np.isclose(young_daly_interval(0.1, 5.0), 1.0)
assert np.isclose(cluster_mtbf(50000, 10000), 5.0), "50,000-hour components fail every 5 hours across 10,000 of them"
C, M = 0.05, 4.0
tau = young_daly_interval(C, M)
grid = np.linspace(0.1, 3, 300)
assert abs(grid[np.argmin(waste_fraction(grid, C, M))] - tau) < 0.02, "Young-Daly minimises the first-order waste"
assert np.isclose(waste_fraction(tau, C, M), np.sqrt(2 * C / M))
rng = np.random.default_rng(0)
g = {iv: np.mean([simulate_goodput(iv, C, M, 0.1, 200.0, np.random.default_rng(s)) for s in range(30)]) for iv in (0.1, tau, 3.0)}
assert g[tau] > g[0.1] and g[tau] > g[3.0], "checkpointing too often or too rarely both waste time"
assert 0.8 < g[tau] < 0.95
assert littles_law(100, 0.5) == 50
assert np.isclose(mm1_time_in_system(9, 10), 1.0) and np.isclose(mm1_time_in_system(5, 10), 0.2) and mm1_time_in_system(10, 10) == np.inf, "latency explodes as utilisation approaches 1"
L = 3.0 * np.exp(-np.arange(2000) / 800) + 0.02 * np.random.default_rng(1).standard_normal(2000)
spikes = [400, 1200, 1700]
for s_ in spikes: L[s_] += 0.5
f = detect_spikes(L, 50, 5.0)
assert set(spikes) <= set(f) and len(f) <= 5, "flag the injected spikes and little else"
print("all good")
