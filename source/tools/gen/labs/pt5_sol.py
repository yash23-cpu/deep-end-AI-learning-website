import numpy as np
from collections import Counter

def extract_boxed(text):
    key = "\\boxed{"
    i = text.rfind(key)
    if i < 0:
        return None
    j, depth = i + len(key), 1
    out = []
    while j < len(text):
        ch = text[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
        out.append(ch)
        j += 1
    return None

def majority_vote(answers):
    answers = [a for a in answers if a is not None]
    if not answers:
        return None
    counts = Counter(answers)
    best = max(counts.values())
    for a in answers:
        if counts[a] == best:
            return a

def self_consistency_accuracy(p, m, n, trials, rng):
    wins = 0
    for _ in range(trials):
        correct = rng.random(n) < p
        ans = np.where(correct, 0, 1 + rng.integers(0, m, n))
        wins += majority_vote(list(ans)) == 0
    return wins / trials

def grpo_advantages(rewards, eps=1e-6, scale=True):
    r = np.asarray(rewards, float)
    a = r - r.mean()
    return a / (r.std() + eps) if scale else a

def grpo_loss(logp_new, logp_old, logp_ref, adv, mask, eps=0.2, beta=0.04, token_level=False):
    ratio = np.exp(logp_new - logp_old)
    A = adv[:, None]
    surr = np.minimum(ratio * A, np.clip(ratio, 1 - eps, 1 + eps) * A)
    lr = logp_ref - logp_new
    k3 = np.exp(lr) - lr - 1
    per_tok = -(surr - beta * k3) * mask
    if token_level:
        return float(per_tok.sum() / mask.sum())
    return float(np.mean(per_tok.sum(axis=1) / mask.sum(axis=1)))
