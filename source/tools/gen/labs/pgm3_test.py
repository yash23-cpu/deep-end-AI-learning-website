import random, math, statistics
T, F = True, False
sprinkler = {"C": ((), {(): 0.5}),
             "S": (("C",), {(T,): 0.1, (F,): 0.5}),
             "R": (("C",), {(T,): 0.8, (F,): 0.2}),
             "W": (("S", "R"), {(T, T): 0.99, (T, F): 0.90, (F, T): 0.90, (F, F): 0.0})}
order = topo_order(sprinkler)
assert order.index("C") < order.index("S") < order.index("W") and order.index("R") < order.index("W")
rng = random.Random(0)
freq = sum(prior_sample(sprinkler, rng)["R"] for _ in range(20000)) / 20000
assert abs(freq - 0.5) < 0.02, "P(Rain) = 0.5 in the sprinkler network"
truth = 0.3204
est, kept = rejection_sampling(sprinkler, "R", {"S": T, "W": T}, 20000, seed=1)
assert abs(est - truth) < 0.03, f"rejection sampling estimate {est:.3f}, truth {truth}"
assert 4500 < kept < 6500, "only about 28% of samples are consistent with the evidence: that is the waste rejection sampling suffers"
lw = likelihood_weighting(sprinkler, "R", {"S": T, "W": T}, 20000, seed=2)
assert abs(lw - truth) < 0.02, f"likelihood weighting estimate {lw:.3f}, truth {truth}"
gb = gibbs(sprinkler, "R", {"S": T, "W": T}, 20000, seed=3)
assert abs(gb - truth) < 0.03, f"Gibbs estimate {gb:.3f}, truth {truth}"
xs, acc = metropolis_hastings(lambda x: -0.5 * x * x, 3.0, 1.0, 40000, seed=4)
xs = xs[2000:]
assert abs(statistics.mean(xs)) < 0.1 and abs(statistics.pvariance(xs) - 1) < 0.1, "MH targeting N(0, 1) should reproduce its mean and variance"
assert 0.5 < acc < 0.85, "a unit step on N(0, 1) should accept about 70% of proposals"
_, acc_big = metropolis_hastings(lambda x: -0.5 * x * x, 0.0, 50.0, 5000, seed=5)
assert acc_big < 0.1, "huge steps are almost always rejected"
print("all good")
