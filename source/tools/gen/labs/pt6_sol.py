import numpy as np
from collections import Counter

def best_of_n_verifier_sim(p, tpr, fpr, n, trials, rng):
    wins = 0
    for _ in range(trials):
        correct = rng.random(n) < p
        accept = np.where(correct, rng.random(n) < tpr, rng.random(n) < fpr)
        pool = np.flatnonzero(accept) if accept.any() else np.arange(n)
        wins += correct[rng.choice(pool)]
    return wins / trials

def best_of_n_limit(p, tpr, fpr):
    return p * tpr / (p * tpr + (1 - p) * fpr)

def weighted_vote(answers, scores):
    tot = Counter()
    for a, s in zip(answers, scores):
        tot[a] += s
    return max(tot, key=lambda a: tot[a])

def distill_loss_grad(student_logits, teacher_logits, T):
    def sm(z):
        e = np.exp(z - z.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    ps, pt = sm(student_logits / T), sm(teacher_logits / T)
    loss = float(T * T * np.mean(np.sum(pt * (np.log(pt) - np.log(ps)), axis=-1)))
    grad = T * (ps - pt) / student_logits.shape[0]
    return loss, grad

def rejection_sampling_dataset(prompts, samples, rewards, threshold=1.0, max_per_prompt=None):
    out = []
    for p, ss, rs in zip(prompts, samples, rewards):
        kept = [s for s, r in zip(ss, rs) if r >= threshold]
        if max_per_prompt is not None:
            kept = kept[:max_per_prompt]
        out += [(p, s) for s in kept]
    return out
