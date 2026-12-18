import numpy as np

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def gqa_attention(x, Wq, Wk, Wv, n_heads, n_kv):
    T, d = x.shape
    dh = Wq.shape[1] // n_heads
    Q = (x @ Wq).reshape(T, n_heads, dh).transpose(1, 0, 2)
    K = (x @ Wk).reshape(T, n_kv, dh).transpose(1, 0, 2)
    V = (x @ Wv).reshape(T, n_kv, dh).transpose(1, 0, 2)
    g = n_heads // n_kv
    K, V = np.repeat(K, g, axis=0), np.repeat(V, g, axis=0)
    S = Q @ K.transpose(0, 2, 1) / np.sqrt(dh)
    S = np.where(np.tril(np.ones((T, T), bool)), S, -np.inf)
    return (softmax(S) @ V).transpose(1, 0, 2).reshape(T, n_heads * dh)

class KVCache:
    def __init__(self):
        self.K = []
        self.V = []

    def step(self, q, k, v):
        self.K.append(k)
        self.V.append(v)
        K, V = np.array(self.K), np.array(self.V)
        w = softmax(K @ q / np.sqrt(len(q)))
        return w @ V

def kv_cache_bytes(layers, n_kv, dh, seq, batch, bytes_per=2):
    return 2 * layers * n_kv * dh * seq * batch * bytes_per

def quantize_int8(W, axis=0):
    s = np.abs(W).max(axis=axis, keepdims=True) / 127.0
    s = np.where(s == 0, 1.0, s)
    q = np.clip(np.round(W / s), -127, 127).astype(np.int8)
    return q, s

def dequantize(q, s):
    return q.astype(float) * s

def residual_dist(p, q):
    r = np.maximum(p - q, 0)
    return r / r.sum()

def spec_sample_one(p, q, rng):
    x = rng.choice(len(q), p=q)
    if rng.random() < min(1.0, p[x] / q[x]):
        return x, True
    return rng.choice(len(p), p=residual_dist(p, q)), False

def acceptance_rate(p, q):
    return float(np.minimum(p, q).sum())

def expected_tokens(alpha, gamma):
    if alpha == 1:
        return gamma + 1.0
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)
