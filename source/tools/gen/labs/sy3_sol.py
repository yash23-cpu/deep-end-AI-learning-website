import numpy as np

def reduce_scatter(arrays):
    P = len(arrays)
    chunks = [np.array_split(a.astype(float), P) for a in arrays]
    sent = np.zeros(P)
    for step in range(P - 1):
        msgs = []
        for r in range(P):
            c = (r - step) % P
            msgs.append((r, (r + 1) % P, c, chunks[r][c].copy()))
        for src, dst, c, data in msgs:
            chunks[dst][c] = chunks[dst][c] + data
            sent[src] += data.size
    owned = [chunks[r][(r + 1) % P] for r in range(P)]
    return owned, sent

def all_gather(owned):
    P = len(owned)
    have = [{(r + 1) % P: owned[r].copy()} for r in range(P)]
    sent = np.zeros(P)
    for step in range(P - 1):
        msgs = []
        for r in range(P):
            c = (r + 1 - step) % P
            msgs.append((r, (r + 1) % P, c, have[r][c]))
        for src, dst, c, data in msgs:
            have[dst][c] = data.copy()
            sent[src] += data.size
    return [np.concatenate([have[r][c] for c in range(P)]) for r in range(P)], sent

def ring_allreduce(arrays):
    owned, s1 = reduce_scatter(arrays)
    full, s2 = all_gather(owned)
    return full, s1 + s2

def allreduce_time(n_bytes, P, alpha, beta, algo="ring"):
    if algo == "ring":
        return 2 * (P - 1) * alpha + 2 * (P - 1) / P * n_bytes * beta
    if algo == "tree":
        return np.log2(P) * (alpha + n_bytes * beta)
    raise ValueError(algo)

def bucket_gradients(sizes, bucket_bytes):
    buckets, cur, tot = [], [], 0
    for i in reversed(range(len(sizes))):
        cur.append(i)
        tot += sizes[i]
        if tot >= bucket_bytes:
            buckets.append(cur)
            cur, tot = [], 0
    if cur:
        buckets.append(cur)
    return buckets
