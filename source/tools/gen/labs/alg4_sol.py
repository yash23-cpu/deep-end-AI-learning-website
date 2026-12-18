import heapq, random

def topk(xs, k):
    h = []
    for x in xs:
        if len(h) < k:
            heapq.heappush(h, x)
        elif x > h[0]:
            heapq.heapreplace(h, x)
    return sorted(h, reverse=True)

def beam_search(step_fn, bos, eos, k, maxlen):
    live = [((bos,), 0.0)]
    done = []
    for _ in range(maxlen):
        cand = []
        for seq, sc in live:
            for tok, lp in step_fn(seq).items():
                child = (seq + (tok,), sc + lp)
                if tok == eos:
                    done.append(child)
                else:
                    cand.append(child)
        live = heapq.nlargest(k, cand, key=lambda c: c[1])
        if not live:
            break
    return sorted(done, key=lambda c: -c[1])[:k]

P = (1 << 61) - 1

def minhash_sig(s, num_perm, seed=0):
    rng = random.Random(seed)
    sig = []
    for _ in range(num_perm):
        a, b = rng.randrange(1, P), rng.randrange(0, P)
        sig.append(min((a * x + b) % P for x in s))
    return sig

def est_jaccard(sig1, sig2):
    return sum(u == v for u, v in zip(sig1, sig2)) / len(sig1)

def lsh_prob(s, b, r):
    return 1 - (1 - s ** r) ** b
