import numpy as np

ROLE_IDS = {"system": 1, "user": 2, "assistant": 3}
END = 4

def apply_template(messages):
    tokens, mask = [], []
    for m in messages:
        body = [ROLE_IDS[m["role"]]] + list(m["content"]) + [END]
        train = m["role"] == "assistant"
        tokens += body
        mask += [0] + [1 if train else 0] * (len(body) - 1)
    return np.array(tokens), np.array(mask)

def shift_for_lm(tokens, mask):
    return tokens[:-1], tokens[1:], mask[1:]

def lora_forward(x, W, A, B, alpha, r):
    return x @ W + (alpha / r) * (x @ A) @ B

def lora_merge(W, A, B, alpha, r):
    return W + (alpha / r) * A @ B

def lora_grads(x, dy, A, B, alpha, r):
    s = alpha / r
    dA = s * x.T @ (dy @ B.T)
    dB = s * (x @ A).T @ dy
    return dA, dB

def lora_param_count(d_in, d_out, r):
    return r * (d_in + d_out)

def best_rank_r(M, r):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return (U[:, :r] * S[:r]) @ Vt[:r]
