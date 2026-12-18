import numpy as np

def zero_memory_per_gpu(n_params, n_gpus, stage, k=12):
    N, P = n_params, n_gpus
    if stage == 0:
        return (2 + 2 + k) * N
    if stage == 1:
        return 2 * N + 2 * N + k * N / P
    if stage == 2:
        return 2 * N + (2 + k) * N / P
    if stage == 3:
        return (2 + 2 + k) * N / P
    raise ValueError(stage)

def activation_bytes_per_layer(s, b, h, a, recompute="none"):
    if recompute == "full":
        return 2 * s * b * h
    if recompute == "selective":
        return 34 * s * b * h
    return s * b * h * (34 + 5 * a * s / h)

def checkpoint_memory(L, k):
    return int(np.ceil(L / k)) + k

def best_segment(L):
    return min(range(1, L + 1), key=lambda k: (checkpoint_memory(L, k), k))

def chain_forward(x, Ws):
    acts = [x]
    for W in Ws:
        x = np.tanh(x @ W)
        acts.append(x)
    return acts

def chain_backward_full(x, Ws, dout):
    acts = chain_forward(x, Ws)
    grads = [None] * len(Ws)
    g = dout
    for i in range(len(Ws) - 1, -1, -1):
        g = g * (1 - acts[i + 1] ** 2)
        grads[i] = acts[i].T @ g
        g = g @ Ws[i].T
    return grads, len(acts)

def chain_backward_checkpointed(x, Ws, dout, k):
    L = len(Ws)
    ckpt = {0: x}
    h = x
    for i in range(L):
        h = np.tanh(h @ Ws[i])
        if (i + 1) % k == 0 and i + 1 < L:
            ckpt[i + 1] = h
    peak = len(ckpt)
    grads = [None] * L
    g = dout
    starts = sorted(ckpt)
    for s in reversed(starts):
        e = min(s + k, L)
        seg = chain_forward(ckpt[s], Ws[s:e])
        peak = max(peak, len(ckpt) + len(seg) - 1)
        for i in range(e - 1, s - 1, -1):
            a_in, a_out = seg[i - s], seg[i - s + 1]
            g = g * (1 - a_out ** 2)
            grads[i] = a_in.T @ g
            g = g @ Ws[i].T
        del ckpt[s]
    return grads, peak
