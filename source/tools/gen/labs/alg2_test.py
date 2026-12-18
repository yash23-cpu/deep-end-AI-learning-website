import random, itertools
rng = random.Random(2)
adj = {0: [1, 2], 1: [3], 2: [3], 3: [4], 4: [], 5: [0]}
assert bfs_dist(adj, 0) == {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}, "BFS distances wrong (5 is unreachable from 0 and must be absent)"
def floyd(n, wadj):
    INF = float("inf")
    D = [[0 if i == j else INF for j in range(n)] for i in range(n)]
    for u in wadj:
        for v, w in wadj[u]:
            D[u][v] = min(D[u][v], w)
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if D[i][k] + D[k][j] < D[i][j]:
                    D[i][j] = D[i][k] + D[k][j]
    return D
for trial in range(25):
    n = rng.randint(2, 12)
    g = {u: [] for u in range(n)}
    wg = {u: [] for u in range(n)}
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < 0.3:
                g[u].append(v)
                wg[u].append((v, rng.randint(0, 9)))
    D1 = floyd(n, {u: [(v, 1) for v in g[u]] for u in g})
    got = bfs_dist(g, 0)
    want = {v: int(D1[0][v]) for v in range(n) if D1[0][v] < float("inf")}
    assert got == want, f"BFS mismatch on a random graph: {got} vs {want}"
    D = floyd(n, wg)
    got = dijkstra(wg, 0)
    want = {v: D[0][v] for v in range(n) if D[0][v] < float("inf")}
    assert got == want, f"Dijkstra mismatch: {got} vs {want}"
    # random DAG: edges only from lower to higher index, then relabel
    perm = list(range(n)); rng.shuffle(perm)
    edges = [(perm[u], perm[v]) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.3]
    order = topo_sort(n, edges)
    assert order is not None and sorted(order) == list(range(n)), "topo_sort must return a permutation of all nodes for a DAG"
    pos = {u: i for i, u in enumerate(order)}
    assert all(pos[u] < pos[v] for u, v in edges), "every edge must point forward in the order"
assert topo_sort(3, [(0, 1), (1, 2), (2, 0)]) is None, "a cycle must return None"
assert topo_sort(4, [(0, 1), (2, 3), (3, 2)]) is None, "a cycle anywhere must return None"
# Dijkstra must be fast: a 20,000-node chain with shortcuts
N = 20000
big = {u: [(u + 1, 1)] + ([(u + 7, 5)] if u + 7 < N else []) for u in range(N - 1)}
d = dijkstra(big, 0)
assert d[N - 1] == (N - 1) // 7 * 5 + (N - 1) % 7, "shortest path on the chain is wrong"
print("all good")
