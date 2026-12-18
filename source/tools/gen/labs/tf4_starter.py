import numpy as np

def softmax(z):
    pass

def gqa_attention(x, Wq, Wk, Wv, n_heads, n_kv):
    pass

class KVCache:
    def __init__(self):
        pass

    def step(self, q, k, v):
        pass

def kv_cache_bytes(layers, n_kv, dh, seq, batch, bytes_per=2):
    pass

def quantize_int8(W, axis=0):
    pass

def dequantize(q, s):
    pass

def residual_dist(p, q):
    pass

def spec_sample_one(p, q, rng):
    pass

def acceptance_rate(p, q):
    pass

def expected_tokens(alpha, gamma):
    pass
