import numpy as np

def rnn_forward(xs, h0, Wx, Wh, b):
    hs = []
    h = h0
    for x in xs:
        h = np.tanh(x @ Wx + h @ Wh + b)
        hs.append(h)
    return np.array(hs)

def rnn_bptt(xs, hs, h0, Wx, Wh, dhs):
    dWx = np.zeros_like(Wx); dWh = np.zeros_like(Wh); db = np.zeros(Wh.shape[0])
    dh_next = np.zeros_like(h0)
    for t in range(len(xs) - 1, -1, -1):
        dh = dhs[t] + dh_next
        dz = dh * (1 - hs[t] ** 2)
        h_prev = hs[t - 1] if t > 0 else h0
        dWx += np.outer(xs[t], dz)
        dWh += np.outer(h_prev, dz)
        db += dz
        dh_next = dz @ Wh.T
    return dWx, dWh, db, dh_next

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def lstm_step(x, h, c, W, b):
    H = h.shape[0]
    z = np.concatenate([x, h]) @ W + b
    i, f, o, g = sigmoid(z[:H]), sigmoid(z[H:2 * H]), sigmoid(z[2 * H:3 * H]), np.tanh(z[3 * H:])
    c = f * c + i * g
    return o * np.tanh(c), c

def clip_grad_norm(grads, max_norm):
    total = np.sqrt(sum(np.sum(g * g) for g in grads))
    if total <= max_norm:
        return [g.copy() for g in grads], float(total)
    return [g * (max_norm / total) for g in grads], float(total)
