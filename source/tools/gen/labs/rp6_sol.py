import numpy as np


def thompson(true_p, horizon, rng):
    k = len(true_p)
    a, b = np.ones(k), np.ones(k)
    pulls = np.zeros(k, int)
    wins = 0
    for _ in range(horizon):
        i = int(np.argmax(rng.beta(a, b)))
        r = rng.random() < true_p[i]
        a[i] += r
        b[i] += 1 - r
        pulls[i] += 1
        wins += int(r)
    return pulls, wins


def evpi(U, p):
    U, p = np.asarray(U, float), np.asarray(p, float)
    without = np.max(U @ p)
    with_info = float(np.sum(p * U.max(axis=0)))
    return float(with_info - without)


def pert_mean(o, m, pe):
    return (o + 4 * m + pe) / 6


def schedule_samples(medians, sigmas, n, rng):
    medians, sigmas = np.asarray(medians, float), np.asarray(sigmas, float)
    return np.sum(medians * np.exp(sigmas * rng.standard_normal((n, len(medians)))), axis=1)


def p_on_time(samples, deadline):
    return float(np.mean(np.asarray(samples) <= deadline))


def buffer_for(samples, confidence):
    return float(np.quantile(samples, confidence))
