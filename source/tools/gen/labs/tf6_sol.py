import numpy as np

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def topk_router(x, Wg, k):
    logits = x @ Wg
    probs = softmax(logits)
    idx = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    w = softmax(np.take_along_axis(logits, idx, axis=1))
    return idx, w, probs

def switch_aux_loss(probs, top1):
    E = probs.shape[1]
    f = np.bincount(top1, minlength=E) / len(top1)
    P = probs.mean(axis=0)
    return float(E * np.sum(f * P))

def capacity_dispatch(top1, E, capacity):
    slot = np.full(len(top1), -1)
    used = np.zeros(E, int)
    for t, e in enumerate(top1):
        if used[e] < capacity:
            slot[t] = used[e]
            used[e] += 1
    return slot

def moe_forward(x, Wg, experts, k):
    idx, w, _ = topk_router(x, Wg, k)
    out = np.zeros((x.shape[0], experts[0][1].shape[1]))
    for e, (W1, W2) in enumerate(experts):
        rows, cols = np.nonzero(idx == e)
        if len(rows):
            out[rows] += w[rows, cols][:, None] * (np.maximum(x[rows] @ W1, 0) @ W2)
    return out

def linear_recurrence(a, b):
    h = np.zeros_like(b, dtype=float)
    prev = np.zeros(b.shape[1:])
    for t in range(len(a)):
        prev = a[t] * prev + b[t]
        h[t] = prev
    return h

def combine(left, right):
    a1, b1 = left
    a2, b2 = right
    return a1 * a2, a2 * b1 + b2

def parallel_scan(a, b):
    A = np.array(a, float)
    B = np.array(b, float)
    T, step, rounds = len(A), 1, 0
    while step < T:
        A_new, B_new = A.copy(), B.copy()
        A_new[step:], B_new[step:] = combine((A[:-step], B[:-step]), (A[step:], B[step:]))
        A, B = A_new, B_new
        step *= 2
        rounds += 1
    return B, rounds
