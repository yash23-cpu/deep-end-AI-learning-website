import bisect

def edit_distance(a, b):
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1,
                          D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            ops.append("M" if a[i - 1] == b[j - 1] else "S"); i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append("D"); i -= 1
        else:
            ops.append("I"); j -= 1
    return D[n][m], ops[::-1]

def lis_length(a):
    tails = []
    for x in a:
        k = bisect.bisect_left(tails, x)
        if k == len(tails):
            tails.append(x)
        else:
            tails[k] = x
    return len(tails)

def viterbi(log_pi, log_A, log_B, obs):
    S = len(log_pi)
    delta = [log_pi[s] + log_B[s][obs[0]] for s in range(S)]
    back = []
    for o in obs[1:]:
        nd, bp = [], []
        for s in range(S):
            best = max(range(S), key=lambda r: delta[r] + log_A[r][s])
            bp.append(best)
            nd.append(delta[best] + log_A[best][s] + log_B[s][o])
        delta = nd
        back.append(bp)
    last = max(range(S), key=lambda s: delta[s])
    path = [last]
    for bp in reversed(back):
        path.append(bp[path[-1]])
    return path[::-1], delta[last]
