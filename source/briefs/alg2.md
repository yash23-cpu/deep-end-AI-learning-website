## Graphs are everywhere in AI

A **graph** $G = (V, E)$ is a set of vertices and a set of edges between them, directed or undirected, possibly weighted. Once you learn to see them, they are everywhere in this field. A neural network's forward computation is a directed acyclic graph of operations, and backpropagation is an algorithm on that graph. A search problem in classical AI is a graph of states connected by actions. Knowledge graphs store facts as labelled edges. Graph neural networks pass messages along edges. A retrieval index like HNSW (module 4) is a navigable graph over embedding vectors. The algorithms in this module are the primitives all of these are built from.

**Representation.** An **adjacency list** stores, for every vertex, the list of its neighbours: $\Theta(|V| + |E|)$ memory, and iterating over the neighbours of $u$ costs $\Theta(\deg u)$. An **adjacency matrix** stores an $|V|\times|V|$ table: $\Theta(|V|^2)$ memory and $O(1)$ edge lookup. Real graphs are usually sparse ($|E|\ll|V|^2$), so lists are the default. A dense matrix is the right choice when the graph is dense, or when you want linear algebra: the $(u, v)$ entry of $A^k$ counts walks of length $k$ from $u$ to $v$, and attention weights form a dense, weighted, fully connected graph over tokens.

## Breadth-first search

BFS explores a graph in layers: first the source $s$, then all vertices at distance 1, then distance 2, and so on, using a FIFO queue.

```python
dist = {s: 0}; queue = deque([s])
while queue:
    u = queue.popleft()
    for v in adj[u]:
        if v not in dist:
            dist[v] = dist[u] + 1
            queue.append(v)
```

**Cost.** Each vertex enters the queue at most once and each edge is examined at most once (twice if undirected), so BFS runs in $\Theta(|V| + |E|)$.

**Correctness.** The invariant is that the queue always holds vertices in non-decreasing order of $\text{dist}$, with the first and last differing by at most one. From this you can prove by induction on $d$ that every vertex at true distance $d$ receives $\text{dist} = d$: it is discovered by the first of its neighbours at distance $d - 1$ to be dequeued, and none of its neighbours at distance less than $d - 1$ exist (else it would be closer). So BFS computes **shortest paths in unweighted graphs**.

:::pitfall Mark when you enqueue, not when you dequeue
If you mark a vertex as visited only when it is dequeued, it can be appended many times by different neighbours before then. On a dense graph the queue grows to $\Theta(|E|)$ entries and the distances can still come out right, which hides the bug until memory runs out. Mark on discovery.
:::

## Depth-first search and topological order

DFS goes as deep as possible before backtracking. Record when each vertex is first **discovered** and when it **finishes** (all its descendants explored). In a directed graph, an edge $u\to v$ found while $v$ is still in progress (discovered, not finished) is a **back edge**, and a directed graph has a cycle if and only if DFS finds a back edge.

A **topological order** of a directed acyclic graph (DAG) lists the vertices so that every edge points forward. Two classic algorithms produce one:

- **DFS:** list vertices in *decreasing finish time*. If $u\to v$ is an edge in a DAG, $v$ finishes before $u$ does.
- **Kahn's algorithm (1962):** repeatedly output a vertex with no remaining incoming edges and delete its outgoing edges. If vertices remain but none has in-degree zero, the remainder contains a cycle. Kahn's algorithm is iterative, runs in $\Theta(|V| + |E|)$, and detects cycles for free, which is why you implement it in the lab.

:::example Autodiff is a topological sort
Consider $L = (wx + b - y)^2$. Its computational graph has nodes $p = wx$, $q = p + b$, $r = q - y$ and $L = r^2$. To evaluate it, you must compute each node after its inputs: that is a topological order. To differentiate it, reverse-mode autodiff visits the nodes in *reverse* topological order, so that when it reaches a node every consumer of that node has already contributed to its gradient: $\partial L/\partial r = 2r$, then $\partial L/\partial q = \partial L/\partial r$, then $\partial L/\partial p = \partial L/\partial q$ and $\partial L/\partial b = \partial L/\partial q$, then $\partial L/\partial w = x\,\partial L/\partial p$. PyTorch, JAX and the micrograd engine you may build later all topologically sort the graph before running backward. A cycle in a computational graph would make the derivative ill-defined, which is why recurrent networks are *unrolled* in time into a DAG.
:::

:::check How many topological orders does the DAG with edges $a\to b$, $a\to c$, $b\to d$, $c\to d$ have?
Two. $a$ must come first and $d$ last; $b$ and $c$ can appear in either order: $a, b, c, d$ or $a, c, b, d$.
:::

## Weighted shortest paths: Dijkstra

With non-negative edge weights $w(u, v)\ge0$, **Dijkstra's algorithm** (1959) generalises BFS by replacing the FIFO queue with a priority queue keyed on tentative distance. Repeatedly extract the unfinished vertex $u$ with the smallest tentative distance, declare it finished, and **relax** its outgoing edges: $d(v)\leftarrow\min(d(v), d(u) + w(u, v))$.

**Why it is correct.** The invariant is that when $u$ is extracted, $d(u)$ equals the true distance $\delta(s, u)$. Suppose not, and look at a true shortest path to $u$. It leaves the set of finished vertices somewhere, along an edge $x\to y$ with $x$ finished and $y$ not. When $x$ was finished it relaxed $x\to y$, so $d(y) = \delta(s, y)$. Because weights are non-negative, $\delta(s, y)\le\delta(s, u) < d(u)$, so $y$ would have been extracted before $u$. That's a contradiction. Notice exactly where non-negativity was used.

**Cost.** With a binary heap and *lazy deletion* (push a new entry on every improvement, and skip stale entries when popped), Dijkstra runs in $O((|V| + |E|)\log|V|)$. A Fibonacci heap improves this to $O(|E| + |V|\log|V|)$ in theory.

:::pitfall Negative edges break Dijkstra silently
With vertices $s, a, b$ and edges $s\to a$ (weight 2), $s\to b$ (weight 3), $b\to a$ (weight $-2$), Dijkstra finishes $a$ with distance 2, but the path $s\to b\to a$ costs 1. It returns a wrong answer without any error. For negative weights use **Bellman–Ford**, which relaxes every edge $|V| - 1$ times in $O(|V||E|)$ and detects negative cycles: if any edge can still be relaxed afterwards, a negative cycle exists. Negative cycles matter in practice: they are arbitrage opportunities in currency graphs.
:::

**A\* search**, which you will study in the classical AI course, is Dijkstra with the priority $d(v) + h(v)$, where the heuristic $h$ estimates the remaining distance to the goal. If $h$ never overestimates (it is *admissible*) and is consistent, A\* is still optimal, and it can explore far fewer vertices.

:::check A road graph has 1 million vertices and 3 million edges. Roughly how many basic steps do BFS and binary-heap Dijkstra take?
BFS: about $|V| + |E| = 4\times10^6$. Dijkstra: about $(|V| + |E|)\log_2|V|\approx4\times10^6\times20 = 8\times10^7$. Both run in well under a second in a compiled language. A dense $\Theta(|V|^2)$ implementation would need $10^{12}$ steps, which is why representation matters.
:::

## In the lab

You will implement BFS distances, Kahn's topological sort with cycle detection, and Dijkstra with Python's `heapq`. The tests compare all three against a brute-force Floyd–Warshall all-pairs computation on random graphs, and run Dijkstra on a 20,000-vertex graph that a quadratic implementation would struggle with.
