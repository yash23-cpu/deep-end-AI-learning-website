import numpy as np


def run(params, x, patch=None):
    W1, W2, u = params["W1"], params["W2"], params["u"]
    patch = patch or {}
    a1 = np.maximum(W1 @ x, 0.0)
    for (layer, i), v in patch.items():
        if layer == "a1":
            a1[i] = v
    a2 = np.tanh(W2 @ a1)
    for (layer, i), v in patch.items():
        if layer == "a2":
            a2[i] = v
    return float(u @ a2), {"a1": a1, "a2": a2}


def activation_patching(params, x_clean, x_corr, layer, mode="denoise"):
    n = len(run(params, x_clean)[1][layer])
    return np.array([patch_set(params, x_clean, x_corr, [(layer, i)], mode) for i in range(n)])


def grad_metric(params, x):
    _, c = run(params, x)
    g2 = params["u"].copy()
    gpre2 = g2 * (1 - c["a2"] ** 2)
    g1 = params["W2"].T @ gpre2
    return {"a1": g1, "a2": g2}


def attribution_patching(params, x_clean, x_corr, layer):
    m_clean, c_clean = run(params, x_clean)
    m_corr, c_corr = run(params, x_corr)
    g = grad_metric(params, x_corr)[layer]
    return (c_clean[layer] - c_corr[layer]) * g / (m_clean - m_corr)


def patch_set(params, x_clean, x_corr, units, mode="denoise"):
    m_clean, c_clean = run(params, x_clean)
    m_corr, c_corr = run(params, x_corr)
    if mode == "denoise":
        m, _ = run(params, x_corr, {u: c_clean[u[0]][u[1]] for u in units})
        return (m - m_corr) / (m_clean - m_corr)
    m, _ = run(params, x_clean, {u: c_corr[u[0]][u[1]] for u in units})
    return (m_clean - m) / (m_clean - m_corr)
