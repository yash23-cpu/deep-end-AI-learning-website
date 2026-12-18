import numpy as np

def young_daly_interval(checkpoint_cost, mtbf):
    return np.sqrt(2 * checkpoint_cost * mtbf)

def waste_fraction(interval, checkpoint_cost, mtbf):
    return checkpoint_cost / interval + interval / (2 * mtbf)

def cluster_mtbf(component_mtbf, n):
    return component_mtbf / n

def simulate_goodput(interval, checkpoint_cost, mtbf, restart_cost, total_work, rng):
    t, done = 0.0, 0.0
    next_fail = rng.exponential(mtbf)
    while done < total_work:
        seg = min(interval, total_work - done)
        need = seg + checkpoint_cost
        if t + need <= next_fail:
            t += need
            done += seg
        else:
            t = next_fail + restart_cost
            next_fail = t + rng.exponential(mtbf)
    return total_work / t

def littles_law(arrival_rate, time_in_system):
    return arrival_rate * time_in_system

def mm1_time_in_system(lam, mu):
    if lam >= mu:
        return np.inf
    return 1 / (mu - lam)

def detect_spikes(losses, window=50, z=4.0):
    losses = np.asarray(losses, float)
    flags = []
    for t in range(window, len(losses)):
        w = losses[t - window:t]
        if losses[t] > w.mean() + z * w.std():
            flags.append(t)
    return flags
