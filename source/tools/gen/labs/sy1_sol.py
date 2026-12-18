import numpy as np

def matmul_flops(m, n, k):
    return 2 * m * n * k

def matmul_bytes(m, n, k, bytes_per=2):
    return bytes_per * (m * k + k * n + m * n)

def arithmetic_intensity(m, n, k, bytes_per=2):
    return matmul_flops(m, n, k) / matmul_bytes(m, n, k, bytes_per)

def roofline(peak_flops, bandwidth, intensity):
    return min(peak_flops, bandwidth * intensity)

def model_flops_per_token(n_params, n_layers, d_model, seq_len):
    return 6 * n_params + 12 * n_layers * d_model * seq_len

def mfu(tokens_per_sec, flops_per_token, peak_flops):
    return tokens_per_sec * flops_per_token / peak_flops

def blocked_matmul(A, B, t):
    m, k = A.shape
    n = B.shape[1]
    C = np.zeros((m, n))
    loads = 0
    for i in range(0, m, t):
        for j in range(0, n, t):
            acc = np.zeros((min(t, m - i), min(t, n - j)))
            for p in range(0, k, t):
                a = A[i:i + t, p:p + t]
                b = B[p:p + t, j:j + t]
                loads += a.size + b.size
                acc += a @ b
            C[i:i + t, j:j + t] = acc
    return C, loads

def amdahl(parallel_fraction, speedup):
    return 1 / ((1 - parallel_fraction) + parallel_fraction / speedup)
