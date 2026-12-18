import numpy as np

def pack_sequences(docs, ctx, eos):
    toks, ids = [], []
    for i, doc in enumerate(docs):
        toks += list(doc) + [eos]
        ids += [i] * (len(doc) + 1)
    n = len(toks) // ctx
    return (np.array(toks[:n * ctx]).reshape(n, ctx), np.array(ids[:n * ctx]).reshape(n, ctx))

def document_mask(doc_ids):
    T = len(doc_ids)
    causal = np.tril(np.ones((T, T), bool))
    return causal & (doc_ids[:, None] == doc_ids[None, :])

def masked_xent(logits, targets, mask):
    z = logits - logits.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    n = mask.sum()
    nll = -logp[np.arange(len(targets)), targets]
    loss = float((nll * mask).sum() / n)
    g = np.exp(logp)
    g[np.arange(len(targets)), targets] -= 1
    return loss, g * (mask[:, None] / n)

def combine_microbatch_grads(grads, ntokens):
    w = np.asarray(ntokens, float)
    return sum(wi * g for wi, g in zip(w, grads)) / w.sum()

def bf16_round(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    bias = 0x7FFF + ((u >> 16) & 1)
    r = ((u + bias) >> 16) << 16
    return r.astype(np.uint32).view(np.float32)

def bf16_accumulate(x0, delta, n):
    x = bf16_round(np.float32(x0))
    for _ in range(n):
        x = bf16_round(np.float32(x) + np.float32(delta))
    return float(x)

def train_flops(n_params, n_tokens):
    return 6.0 * n_params * n_tokens
