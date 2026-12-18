import numpy as np
rng = np.random.default_rng(0)
msgs = [{"role": "system", "content": [10, 11]}, {"role": "user", "content": [20, 21, 22]}, {"role": "assistant", "content": [30, 31]}, {"role": "user", "content": [23]}, {"role": "assistant", "content": [32]}]
t, m = apply_template(msgs)
assert t.tolist() == [1, 10, 11, 4, 2, 20, 21, 22, 4, 3, 30, 31, 4, 2, 23, 4, 3, 32, 4]
assert m.tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1], "train only on assistant content and its end token"
inp, tgt, lm = shift_for_lm(t, m)
assert len(inp) == len(tgt) == len(lm) == 18 and tgt[9] == 30 and lm[9] == 1 and lm[8] == 0, "the first assistant token is predicted from the assistant role token"
d_in, d_out, r, alpha = 32, 24, 4, 8.0
W = rng.normal(size=(d_in, d_out)); A = rng.normal(size=(d_in, r)) * 0.1; B = np.zeros((r, d_out))
x = rng.normal(size=(5, d_in))
assert np.allclose(lora_forward(x, W, A, B, alpha, r), x @ W), "with B = 0 the adapted model starts identical to the base model"
B = rng.normal(size=(r, d_out))
assert np.allclose(lora_forward(x, W, A, B, alpha, r), x @ lora_merge(W, A, B, alpha, r)), "merging gives the same function with zero inference overhead"
dy = rng.normal(size=(5, d_out)); dA, dB = lora_grads(x, dy, A, B, alpha, r)
f = lambda A_, B_: np.sum(lora_forward(x, W, A_, B_, alpha, r) * dy)
nA = np.zeros_like(A); nB = np.zeros_like(B)
for i in range(d_in):
    for j in range(r):
        E = np.zeros_like(A); E[i, j] = 1e-6; nA[i, j] = (f(A + E, B) - f(A - E, B)) / 2e-6
for i in range(r):
    for j in range(d_out):
        E = np.zeros_like(B); E[i, j] = 1e-6; nB[i, j] = (f(A, B + E) - f(A, B - E)) / 2e-6
assert np.allclose(dA, nA, atol=1e-5) and np.allclose(dB, nB, atol=1e-5)
assert lora_param_count(4096, 4096, 16) == 131072 and lora_param_count(4096, 4096, 16) / 4096 ** 2 < 0.01
M = rng.normal(size=(20, 3)) @ rng.normal(size=(3, 15)) + 0.01 * rng.normal(size=(20, 15))
S = np.linalg.svd(M, compute_uv=False)
for k in (1, 3, 5):
    E = M - best_rank_r(M, k)
    assert np.linalg.matrix_rank(best_rank_r(M, k)) == k and np.isclose(np.linalg.norm(E), np.sqrt(np.sum(S[k:] ** 2))), "Eckart-Young: truncated SVD is the best rank-k approximation"
assert np.linalg.norm(M - best_rank_r(M, 3)) < 0.01 * np.linalg.norm(M), "a nearly low-rank update is captured almost perfectly at its rank"
print("all good")
