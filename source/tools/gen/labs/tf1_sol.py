import numpy as np

def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

def rms_norm(x, g, eps=1e-6):
    return g * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

def silu(x):
    return x / (1 + np.exp(-x))

def swiglu(x, W1, W3, W2):
    return (silu(x @ W1) * (x @ W3)) @ W2

def causal_attention(x, Wq, Wk, Wv, Wo, heads):
    T, d = x.shape
    dh = d // heads
    split = lambda M: M.reshape(T, heads, dh).transpose(1, 0, 2)
    Q, K, V = split(x @ Wq), split(x @ Wk), split(x @ Wv)
    S = Q @ K.transpose(0, 2, 1) / np.sqrt(dh)
    S = np.where(np.tril(np.ones((T, T), bool)), S, -np.inf)
    S = S - S.max(axis=-1, keepdims=True)
    P = np.exp(S); P /= P.sum(axis=-1, keepdims=True)
    O = (P @ V).transpose(1, 0, 2).reshape(T, d)
    return O @ Wo, (x, Q, K, V, P, O, Wq, Wk, Wv, Wo, heads)

def attention_backward(dout, cache):
    x, Q, K, V, P, O, Wq, Wk, Wv, Wo, heads = cache
    T, d = x.shape
    dh = d // heads
    dWo = O.T @ dout
    dO = (dout @ Wo.T).reshape(T, heads, dh).transpose(1, 0, 2)
    dP = dO @ V.transpose(0, 2, 1)
    dV = P.transpose(0, 2, 1) @ dO
    dS = P * (dP - np.sum(dP * P, axis=-1, keepdims=True)) / np.sqrt(dh)
    dQ = dS @ K
    dK = dS.transpose(0, 2, 1) @ Q
    merge = lambda M: M.transpose(1, 0, 2).reshape(T, d)
    dQ, dK, dV = merge(dQ), merge(dK), merge(dV)
    dx = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T
    return dx, x.T @ dQ, x.T @ dK, x.T @ dV, dWo

def block_forward(x, p, heads):
    h = x + causal_attention(rms_norm(x, p["g1"]), p["Wq"], p["Wk"], p["Wv"], p["Wo"], heads)[0]
    return h + swiglu(rms_norm(h, p["g2"]), p["W1"], p["W3"], p["W2"])
