import math, random

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]

def winner(b):
    for i, j, k in LINES:
        if b[i] != " " and b[i] == b[j] == b[k]:
            return b[i]
    return None

def moves(b):
    return [i for i, v in enumerate(b) if v == " "]

def play(b, i, p):
    return b[:i] + (p,) + b[i + 1:]

def other(p):
    return "O" if p == "X" else "X"

def terminal_value(b):
    w = winner(b)
    if w == "X":
        return 1
    if w == "O":
        return -1
    if not moves(b):
        return 0
    return None

def minimax(b, p):
    count = [0]
    def rec(b, p):
        count[0] += 1
        t = terminal_value(b)
        if t is not None:
            return t
        vals = [rec(play(b, i, p), other(p)) for i in moves(b)]
        return max(vals) if p == "X" else min(vals)
    return rec(b, p), count[0]

def alphabeta(b, p):
    count = [0]
    def rec(b, p, a, beta):
        count[0] += 1
        t = terminal_value(b)
        if t is not None:
            return t
        if p == "X":
            v = -2
            for i in moves(b):
                v = max(v, rec(play(b, i, p), "O", a, beta))
                a = max(a, v)
                if a >= beta:
                    break
            return v
        v = 2
        for i in moves(b):
            v = min(v, rec(play(b, i, p), "X", a, beta))
            beta = min(beta, v)
            if a >= beta:
                break
        return v
    return rec(b, p, -2, 2), count[0]

def mcts_move(b, p, iters=2000, seed=0, c=1.4):
    rng = random.Random(seed)
    N, W, kids = {}, {}, {}
    def rollout(s, q):
        while terminal_value(s) is None:
            s = play(s, rng.choice(moves(s)), q); q = other(q)
        return terminal_value(s)
    for _ in range(iters):
        path, s, q = [], b, p
        while terminal_value(s) is None and (s, q) in kids:
            ch = kids[(s, q)]
            un = [t for t in ch if t not in N]
            if un:
                t = rng.choice(un); path.append((t, q)); s, q = t[0], t[1]; break
            sign = 1 if q == "X" else -1
            tot = sum(N[t] for t in ch)
            t = max(ch, key=lambda t: sign * W[t] / N[t] + c * math.sqrt(math.log(tot) / N[t]))
            path.append((t, q)); s, q = t[0], t[1]
        if terminal_value(s) is None and (s, q) not in kids:
            kids[(s, q)] = [(play(s, i, q), other(q)) for i in moves(s)]
        v = rollout(s, q)
        for t, _ in path:
            N[t] = N.get(t, 0) + 1
            W[t] = W.get(t, 0) + v
    ch = kids[(b, p)]
    best = max(ch, key=lambda t: N.get(t, 0))
    return [i for i in moves(b) if play(b, i, p) == best[0]][0]
