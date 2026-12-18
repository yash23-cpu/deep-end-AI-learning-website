import numpy as np


def hoeffding_bound(n, t, a=0.0, b=1.0):
    return float(np.exp(-2 * n * t ** 2 / (b - a) ** 2))


def mcdiarmid_bound(c, t):
    return float(np.exp(-2 * t ** 2 / np.sum(np.asarray(c, float) ** 2)))


def empirical_rademacher_linear(X, B, sigmas):
    S = sigmas @ X
    return float(B * np.mean(np.linalg.norm(S, axis=1)) / len(X))


def rademacher_bound_linear(X, B):
    return float(B * np.sqrt(np.sum(X ** 2)) / len(X))


def empirical_rademacher_finite(A, sigmas):
    return float(np.mean(np.max(sigmas @ np.asarray(A, float).T, axis=1)) / sigmas.shape[1])


def massart_bound(A):
    A = np.asarray(A, float)
    return float(np.max(np.linalg.norm(A, axis=1)) * np.sqrt(2 * np.log(len(A))) / A.shape[1])


def generalization_bound(emp_risk, rad, n, delta):
    return float(emp_risk + 2 * rad + np.sqrt(np.log(1 / delta) / (2 * n)))
