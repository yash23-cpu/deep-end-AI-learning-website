import re
import numpy as np


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_scores(query, docs, k1=1.5, b=0.75):
    N = len(docs)
    avgdl = np.mean([len(d) for d in docs])
    scores = np.zeros(N)
    for term in set(query):
        n = sum(1 for d in docs if term in d)
        if n == 0:
            continue
        idf = np.log((N - n + 0.5) / (n + 0.5) + 1.0)
        for i, d in enumerate(docs):
            tf = d.count(term)
            if tf:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
    return scores


def dense_scores(q, D):
    q = np.asarray(q, float)
    D = np.asarray(D, float)
    return D @ q / (np.linalg.norm(D, axis=1) * np.linalg.norm(q))


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr(ranked_lists, relevant_sets):
    total = 0.0
    for ranked, rel in zip(ranked_lists, relevant_sets):
        for i, d in enumerate(ranked):
            if d in rel:
                total += 1.0 / (i + 1)
                break
    return total / len(ranked_lists)


def average_precision(ranked, relevant):
    hits, s = 0, 0.0
    for i, d in enumerate(ranked):
        if d in relevant:
            hits += 1
            s += hits / (i + 1)
    return s / len(relevant)


def ndcg_at_k(ranked, gains, k):
    dcg = sum(gains.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0
