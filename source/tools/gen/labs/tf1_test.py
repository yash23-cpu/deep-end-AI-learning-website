import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=(5, 8)) * 3 + 1
y = layer_norm(x, np.ones(8), np.zeros(8))
assert np.allclose(y.mean(-1), 0, atol=1e-10) and np.allclose(y.var(-1), 1, atol=1e-4)
r = rms_norm(x, np.ones(8))
assert np.allclose(np.mean(r * r, -1), 1, atol=1e-5) and not np.allclose(r.mean(-1), 0), "RMSNorm rescales without centring"
assert abs(gelu(np.array([1.0]))[0] - 0.841192) < 1e-5 and abs(gelu(np.array([-3.0]))[0]) < 0.01, "GPT-2's tanh approximation to GELU"
T, d, H = 6, 8, 2
Wq, Wk, Wv, Wo = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(4))
xa = rng.normal(size=(T, d))
out, cache = causal_attention(xa, Wq, Wk, Wv, Wo, H)
q = xa @ Wq; k = xa @ Wk; v = xa @ Wv
o = []
for h in range(H):
    sl = slice(4 * h, 4 * h + 4)
    S = q[:, sl] @ k[:, sl].T / 2.0
    S[np.triu_indices(T, 1)] = -np.inf
    Pm = np.exp(S - S.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
    o.append(Pm @ v[:, sl])
assert np.allclose(out, np.concatenate(o, 1) @ Wo), "multi-head causal attention"
x2 = xa.copy(); x2[4:] += 10
assert np.allclose(causal_attention(x2, Wq, Wk, Wv, Wo, H)[0][:4], out[:4]), "causality: changing later tokens must not affect earlier outputs"
G = rng.normal(size=out.shape)
grads = attention_backward(G, cache)
def num(f, a, h=1e-6):
    g = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        e = np.zeros_like(a); e[i] = h; g[i] = (f(a + e) - f(a - e)) / (2 * h)
    return g
L = lambda X, A, B, C, D: np.sum(causal_attention(X, A, B, C, D, H)[0] * G)
names = ["dx", "dWq", "dWk", "dWv", "dWo"]
args = [xa, Wq, Wk, Wv, Wo]
for i, nm in enumerate(names):
    f = lambda z, i=i: L(*[z if j == i else args[j] for j in range(5)])
    assert np.allclose(grads[i], num(f, args[i]), atol=1e-6), f"{nm} fails the finite-difference check"
W1, W3 = rng.normal(size=(d, 12)), rng.normal(size=(d, 12)); W2 = rng.normal(size=(12, d))
sw = swiglu(xa, W1, W3, W2)
a = xa @ W1
assert np.allclose(sw, (a / (1 + np.exp(-a)) * (xa @ W3)) @ W2), "SwiGLU = (SiLU(x W1) * x W3) W2"
p = {"g1": np.ones(d), "g2": np.ones(d), "Wq": Wq, "Wk": Wk, "Wv": Wv, "Wo": Wo, "W1": W1, "W3": W3, "W2": W2}
bo = block_forward(xa, p, H)
h1 = xa + causal_attention(rms_norm(xa, np.ones(d)), Wq, Wk, Wv, Wo, H)[0]
assert np.allclose(bo, h1 + swiglu(rms_norm(h1, np.ones(d)), W1, W3, W2)), "pre-norm block: x + attn(norm(x)), then + mlp(norm(h))"
z = {k: (np.zeros_like(v) if k in ("Wo", "W2") else v) for k, v in p.items()}
assert np.allclose(block_forward(xa, z, H), xa), "with zero output projections the block is the identity"
print("all good")
