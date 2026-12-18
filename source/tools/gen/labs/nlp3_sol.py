import math
from collections import Counter
import numpy as np

def additive_attention(s, Hs, Wa, Ua, va):
    e = np.tanh(s @ Wa + Hs @ Ua) @ va
    e = e - e.max()
    a = np.exp(e) / np.exp(e).sum()
    return a @ Hs, a

def greedy_decode(logprob_fn, bos, eos, max_len):
    seq, score = [bos], 0.0
    for _ in range(max_len):
        lp = logprob_fn(tuple(seq))
        t = int(np.argmax(lp))
        seq.append(t); score += float(lp[t])
        if t == eos:
            break
    return seq, score

def beam_search(logprob_fn, bos, eos, beam, max_len, alpha=0.0):
    beams = [((bos,), 0.0)]
    done = []
    for _ in range(max_len):
        cand = []
        for seq, sc in beams:
            lp = logprob_fn(seq)
            for t in np.argsort(-lp)[:beam]:
                cand.append((seq + (int(t),), sc + float(lp[t])))
        cand.sort(key=lambda z: -z[1])
        beams = []
        for seq, sc in cand:
            if seq[-1] == eos:
                done.append((seq, sc))
            else:
                beams.append((seq, sc))
            if len(beams) == beam:
                break
        if not beams:
            break
    if not done:
        done = beams
    norm = lambda z: z[1] / (len(z[0]) - 1) ** alpha
    best = max(done, key=norm)
    return list(best[0]), best[1]

def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

def corpus_bleu(cands, refs, max_n=4):
    match = [0] * max_n; total = [0] * max_n
    c_len = r_len = 0
    for c, rs in zip(cands, refs):
        c_len += len(c)
        r_len += min((abs(len(r) - len(c)), len(r)) for r in rs)[1]
        for n in range(1, max_n + 1):
            cn = ngrams(c, n)
            mx = Counter()
            for r in rs:
                for g, k in ngrams(r, n).items():
                    mx[g] = max(mx[g], k)
            match[n - 1] += sum(min(k, mx[g]) for g, k in cn.items())
            total[n - 1] += max(len(c) - n + 1, 0)
    if min(match) == 0:
        return 0.0
    logp = sum(math.log(m / t) for m, t in zip(match, total)) / max_n
    bp = 1.0 if c_len > r_len else math.exp(1 - r_len / c_len)
    return bp * math.exp(logp)
