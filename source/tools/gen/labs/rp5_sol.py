import numpy as np


def committee_accepts(quality, n_reviewers, noise_sd, accept_rate, rng):
    scores = quality[:, None] + noise_sd * rng.standard_normal((len(quality), n_reviewers))
    mean = scores.mean(axis=1)
    k = int(round(accept_rate * len(quality)))
    return set(np.argsort(-mean, kind="stable")[:k].tolist())


def review_overlap(n_papers, n_reviewers, noise_sd, accept_rate, rng):
    q = rng.standard_normal(n_papers)
    a = committee_accepts(q, n_reviewers, noise_sd, accept_rate, rng)
    b = committee_accepts(q, n_reviewers, noise_sd, accept_rate, rng)
    return len(a & b) / len(a)


def fit_reviewer_bias(papers, reviewers, scores, n_papers, n_reviewers):
    m = len(scores)
    A = np.zeros((m + 1, n_papers + n_reviewers))
    A[np.arange(m), papers] = 1
    A[np.arange(m), n_papers + np.asarray(reviewers)] = 1
    A[m, n_papers:] = 1
    rhs = np.append(np.asarray(scores, float), 0.0)
    sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
    return sol[:n_papers], sol[n_papers:]


def kendall_tau(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    s = 0.0
    for i in range(n):
        s += np.sum(np.sign(a[i] - a[i + 1:]) * np.sign(b[i] - b[i + 1:]))
    return float(s / (n * (n - 1) / 2))
