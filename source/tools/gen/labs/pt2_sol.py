import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def bt_prob(ra, rb):
    return sigmoid(ra - rb)

def rm_loss_grad(r_chosen, r_rejected):
    m = r_chosen - r_rejected
    loss = float(np.mean(np.logaddexp(0, -m)))
    g = -sigmoid(-m) / len(m)
    return loss, g, -g

def fit_bradley_terry(n_items, comparisons, iters=2000, lr=0.5):
    s = np.zeros(n_items)
    w = np.array([c[0] for c in comparisons])
    l = np.array([c[1] for c in comparisons])
    for _ in range(iters):
        p = sigmoid(s[w] - s[l])
        g = np.zeros(n_items)
        np.add.at(g, w, 1 - p)
        np.add.at(g, l, -(1 - p))
        s += lr * g / len(comparisons)
        s -= s.mean()
    return s

def best_of_n_kl(n):
    return np.log(n) - (n - 1) / n

def best_of_n_gold(n, trials, rng, heavy_tail=False):
    gold = rng.standard_normal((trials, n))
    if heavy_tail:
        err = 0.5 * rng.standard_t(1.5, (trials, n))
    else:
        err = rng.standard_normal((trials, n))
    pick = np.argmax(gold + err, axis=1)
    return float(gold[np.arange(trials), pick].mean())
