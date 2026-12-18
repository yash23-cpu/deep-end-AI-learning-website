import math
from collections import defaultdict

def cky(words, lexical, binary, start="S"):
    n = len(words)
    best = [[{} for _ in range(n + 1)] for _ in range(n + 1)]
    back = [[{} for _ in range(n + 1)] for _ in range(n + 1)]
    for i, w in enumerate(words):
        for (A, word), p in lexical.items():
            if word == w:
                best[i][i + 1][A] = math.log(p)
                back[i][i + 1][A] = w
    for span in range(2, n + 1):
        for i in range(n - span + 1):
            j = i + span
            for k in range(i + 1, j):
                for (A, B, C), p in binary.items():
                    if B in best[i][k] and C in best[k][j]:
                        s = math.log(p) + best[i][k][B] + best[k][j][C]
                        if s > best[i][j].get(A, -math.inf):
                            best[i][j][A] = s
                            back[i][j][A] = (k, B, C)
    if start not in best[0][n]:
        return -math.inf, None
    def build(i, j, A):
        b = back[i][j][A]
        if isinstance(b, str):
            return (A, b)
        k, B, C = b
        return (A, build(i, k, B), build(k, j, C))
    return best[0][n][start], build(0, n, start)

def inside(words, lexical, binary, start="S"):
    n = len(words)
    beta = [[defaultdict(float) for _ in range(n + 1)] for _ in range(n + 1)]
    for i, w in enumerate(words):
        for (A, word), p in lexical.items():
            if word == w:
                beta[i][i + 1][A] += p
    for span in range(2, n + 1):
        for i in range(n - span + 1):
            j = i + span
            for k in range(i + 1, j):
                for (A, B, C), p in binary.items():
                    if beta[i][k][B] and beta[k][j][C]:
                        beta[i][j][A] += p * beta[i][k][B] * beta[k][j][C]
    return beta[0][n][start]

def is_projective(heads):
    n = len(heads)
    arcs = [(min(d, h), max(d, h)) for d, h in enumerate(heads, start=1)]
    for a, b in arcs:
        for c, d in arcs:
            if a < c < b < d:
                return False
    return True

def arc_standard_oracle(heads):
    n = len(heads)
    head = [None] + list(heads)
    deps_left = [0] * (n + 1)
    for d in range(1, n + 1):
        deps_left[head[d]] += 1
    stack, buf, out = [0], list(range(1, n + 1)), []
    while buf or len(stack) > 1:
        if len(stack) >= 2:
            s1, s0 = stack[-2], stack[-1]
            if s1 != 0 and head[s1] == s0:
                out.append("LEFT"); stack.pop(-2); deps_left[s0] -= 1; continue
            if head[s0] == s1 and deps_left[s0] == 0:
                out.append("RIGHT"); stack.pop(); deps_left[s1] -= 1; continue
        out.append("SHIFT"); stack.append(buf.pop(0))
    return out

def apply_transitions(n, transitions):
    heads = [None] * (n + 1)
    stack, buf = [0], list(range(1, n + 1))
    for t in transitions:
        if t == "SHIFT":
            stack.append(buf.pop(0))
        elif t == "LEFT":
            d = stack.pop(-2); heads[d] = stack[-1]
        else:
            d = stack.pop(); heads[d] = stack[-1]
    return heads[1:]

def uas(pred, gold):
    return sum(p == g for p, g in zip(pred, gold)) / len(gold)
