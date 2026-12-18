DE.course({
id:"alg",code:"DE 203",zone:2,order:3,title:"Algorithms",
tagline:"Correctness, recurrences, graphs, dynamic programming, hashing and approximate search, and the theory of what cannot be computed efficiently.",
modeled:[["MIT 6.006 Introduction to Algorithms (Spring 2020)","https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/"],["UIUC CS 374 Algorithms and Models of Computation (Jeff Erickson)","https://jeffe.cs.illinois.edu/teaching/algorithms/"]],
texts:[["Cormen, Leiserson, Rivest and Stein, Introduction to Algorithms, 4th ed. (MIT Press)","https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/"],["Jeff Erickson, Algorithms (free)","https://jeffe.cs.illinois.edu/teaching/algorithms/"],["Leskovec, Rajaraman and Ullman, Mining of Massive Datasets (free)","http://www.mmds.org/"]],
prereq:["py"],
intro:md`Machine learning is computation, and computation has a cost. This course teaches you to prove that an algorithm is correct, to derive what it costs, and to recognise when no efficient exact algorithm is likely to exist. Those are the skills behind every efficient attention kernel, tokeniser, decoder, retrieval index and data pipeline you will meet later.

It follows MIT's 6.006 and Erickson's *Algorithms*, with the examples chosen for AI: inversion counting as Kendall's tau for evaluating rankings, topological sort as the backbone of autodiff, Viterbi and edit distance from speech recognition, beam search for decoding, MinHash and LSH for deduplicating pretraining data, and the NP-hardness results that explain why so much of AI is heuristic.

**Format.** Five modules, each with a Python lab tested against brute force: divide and conquer, graph algorithms, dynamic programming, heaps and hashing for approximate search, and a small SAT solver.`,
modules:[
{id:"alg1",title:"Correctness, recurrences and divide and conquer",
brief:md`
## Why an AI curriculum needs algorithms

Every capability you will meet later in this curriculum is a computation with a cost. Self-attention compares every token with every other, so it costs $\Theta(n^2)$ in the sequence length, and much of the long-context research since 2020 is an attempt to beat that quadratic. FlashAttention did not change the arithmetic at all; it reordered it so that the data moves between memory levels fewer times, and that alone made training several times faster. Tokenisers run a greedy merge algorithm, decoders run beam search (a heuristic over an exponential space), retrieval systems run approximate nearest-neighbour search, and deduplicating a pretraining corpus is a hashing problem. Knowing how to *reason* about cost and correctness is what separates someone who can only call these tools from someone who can build better ones.

This module gives you the three basic instruments: the language of asymptotic cost, the loop invariant as a tool for proving correctness, and the recurrence as a tool for analysing recursive algorithms.

## Asymptotic notation, precisely

We measure running time as a function $T(n)$ of the input size, counting elementary operations in the **word-RAM model** (arithmetic, comparisons and memory access on machine words each cost one step). For functions $f, g\ge 0$:

- $f = O(g)$ if there are constants $c > 0$ and $n_0$ with $f(n)\le c\,g(n)$ for all $n\ge n_0$ (an upper bound).
- $f = \Omega(g)$ if $f(n)\ge c\,g(n)$ for all large $n$ (a lower bound).
- $f = \Theta(g)$ if both hold (a tight bound).

These hide constants on purpose: an algorithm that is $\Theta(n\log n)$ beats one that is $\Theta(n^2)$ for all sufficiently large inputs, whatever the constants. The hierarchy you need to have in your bones is
$$1\ll\log n\ll\sqrt n\ll n\ll n\log n\ll n^2\ll n^3\ll 2^n\ll n!.$$

:::pitfall Constants are hidden, not absent
Asymptotics tell you what happens as $n\to\infty$, not at your $n$. Python's built-in sort is Timsort, a hybrid that uses insertion sort ($\Theta(n^2)$ in the worst case) on short runs because it is faster there. On modern hardware, an algorithm that reads memory sequentially can beat an asymptotically better one that jumps around, because a cache miss costs on the order of a hundred arithmetic operations. Use asymptotics to choose the shape of a solution, then measure.
:::

## Correctness: the loop invariant

A **loop invariant** is a statement about the program's state that you prove has three properties:

1. **Initialisation.** It is true before the first iteration.
2. **Maintenance.** If it is true before an iteration, it is true after it.
3. **Termination.** When the loop ends, the invariant (together with the exit condition) implies the result you want.

This is induction applied to a loop. Take the merge step of merge sort, which combines sorted lists $L$ and $R$ into one sorted list $\text{out}$, advancing index $i$ through $L$ and $j$ through $R$. The invariant is: *$\text{out}$ contains the $i + j$ smallest elements of $L\cup R$, in sorted order, and $L[i]$ and $R[j]$ are the smallest elements not yet placed.* Initially $\text{out}$ is empty and $i = j = 0$. At each step we append $\min(L[i], R[j])$, the smallest remaining element, so the invariant is maintained. When one list runs out we append the other's remainder, which is sorted and no smaller than anything already placed.

## Recurrences and the master theorem

**Merge sort** splits the list in half, sorts each half recursively and merges in linear time, so
$$T(n) = 2T(n/2) + \Theta(n).$$
Draw the **recursion tree**: level $\ell$ has $2^\ell$ subproblems of size $n/2^\ell$, each doing $c\,n/2^\ell$ work, so every level costs $cn$. There are $\log_2 n$ levels, so $T(n) = \Theta(n\log n)$.

The **master theorem** generalises this. For $T(n) = aT(n/b) + f(n)$ with $a\ge1$ and $b > 1$, compare $f(n)$ with the *watershed* function $n^{\log_b a}$, which is the number of leaves of the recursion tree:

1. If $f(n) = O(n^{\log_b a - \varepsilon})$ for some $\varepsilon > 0$, the leaves dominate and $T(n) = \Theta(n^{\log_b a})$.
2. If $f(n) = \Theta(n^{\log_b a})$, every level costs the same and $T(n) = \Theta(n^{\log_b a}\log n)$.
3. If $f(n) = \Omega(n^{\log_b a + \varepsilon})$ and $af(n/b)\le cf(n)$ for some $c < 1$ (the *regularity condition*), the root dominates and $T(n) = \Theta(f(n))$.

:::example Karatsuba and Strassen: fewer multiplications, smaller exponent
To multiply two $n$-digit numbers, split each as $x = a\cdot10^m + b$, $y = c\cdot10^m + d$. Then $xy = ac\cdot10^{2m} + (ad + bc)10^m + bd$, which looks like four half-size products. Karatsuba's trick (1960) is that $ad + bc = (a + b)(c + d) - ac - bd$, so three products suffice:
$$T(n) = 3T(n/2) + \Theta(n)\implies T(n) = \Theta(n^{\log_2 3})\approx\Theta(n^{1.585}).$$
This is case 1: the leaves dominate, so saving one multiplication per level changes the exponent. Strassen (1969) did the same for matrices, multiplying $2\times2$ block matrices with 7 block products instead of 8, so $T(n) = 7T(n/2) + \Theta(n^2) = \Theta(n^{\log_2 7})\approx\Theta(n^{2.807})$. The best known exponent $\omega$ for matrix multiplication is now about $2.37$, though those algorithms are useless in practice: the constants are astronomical, and GPUs run the $\Theta(n^3)$ algorithm at enormous throughput.
:::

:::check Solve $T(n) = 4T(n/2) + n^2$ and $T(n) = 2T(n/2) + n^2$.
For the first, $n^{\log_2 4} = n^2 = f(n)$: case 2, so $T(n) = \Theta(n^2\log n)$. For the second, $n^{\log_2 2} = n$ and $f(n) = n^2$ is polynomially larger, and $2(n/2)^2 = n^2/2\le\tfrac12 n^2$ satisfies regularity: case 3, so $T(n) = \Theta(n^2)$.
:::

## Divide and conquer that counts: inversions

An **inversion** in a list $a$ is a pair $i < j$ with $a_i > a_j$. The number of inversions measures how far a list is from sorted, and it is exactly the **Kendall tau distance** between two rankings, which is how you compare a model's ranking of items with a human ranking (evaluating rerankers, recommenders or leaderboards). Counting by brute force takes $\Theta(n^2)$. Merge sort counts them for free: during the merge, when $R[j]$ is placed before the remaining elements $L[i], L[i+1], \ldots$ of the left half, it is smaller than every one of them, so it forms exactly $|L| - i$ inversions with them. Add those counts to the inversions inside each half (counted recursively), and you have the total in $\Theta(n\log n)$. You implement this in the lab.

## Randomised selection

To find the $k$-th smallest element you could sort, at $\Theta(n\log n)$. **Quickselect** does better: pick a pivot uniformly at random, partition into elements smaller than, equal to and greater than it, and recurse only into the part that contains position $k$.

Why is the expected time linear? Call a pivot *good* if it lies in the middle half of the current list. Then the part we recurse into has at most $\frac34$ of the elements. A random pivot is good with probability $\frac12$, so we expect to need two pivots per *phase*, where a phase ends when the size has dropped by a factor of $\frac34$. Phase $j$ works on at most $(\frac34)^jn$ elements at linear cost, so
$$\mathbb E[T(n)]\le\sum_{j\ge0}2c\Big(\frac34\Big)^jn = 8cn = O(n).$$
The worst case is still $\Theta(n^2)$ (always picking the largest element), but its probability is vanishingly small. The deterministic *median of medians* algorithm (Blum, Floyd, Pratt, Rivest and Tarjan, 1973) guarantees $O(n)$ in the worst case, at a larger constant.

:::pitfall Fixed pivots invite adversaries
Choosing the first element as the pivot makes quickselect and quicksort quadratic on already-sorted input, which is the most common input there is. Randomise, or use median of three. Libraries that sort untrusted input have been attacked through exactly this weakness.
:::

## A lower bound: you cannot sort faster by comparing

Any comparison-based sorting algorithm can be drawn as a binary **decision tree**: each internal node is a comparison, each leaf an output order. To sort correctly it needs at least $n!$ leaves, one for each permutation, so its height (the worst-case number of comparisons) is at least $\log_2 n!$. Since $n!\ge(n/2)^{n/2}$, we get
$$\log_2 n!\ge\frac n2\log_2\frac n2 = \Omega(n\log n).$$
Merge sort is therefore optimal among comparison sorts. Algorithms that look inside the keys, like counting sort and radix sort, escape this bound by not being comparison sorts. Lower bounds like this one are rare and precious: they tell you when to stop looking.

:::check What is the minimum worst-case number of comparisons needed to sort 5 elements?
At least $\lceil\log_2 5!\rceil = \lceil\log_2 120\rceil = 7$, since $2^6 = 64 < 120\le128 = 2^7$. Seven comparisons do in fact suffice, using a clever merge-insertion scheme.
:::

## In the lab

You will implement merge sort with inversion counting, which must handle a reversed list of 20,000 elements (whose $\binom{20000}2$ inversions would take a quadratic method far too long), randomised quickselect without sorting, and Karatsuba multiplication checked against Python's exact integers.
`,
read:[
{min:360,t:"Cormen, Leiserson, Rivest and Stein, Introduction to Algorithms, 4th ed., ch. 2–4 (getting started, characterising running times, divide and conquer)",u:"https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/",req:true,note:"Loop invariants, asymptotic notation, recursion trees and the master theorem. Do exercises 2.1-3, 3.3-2 and 4.5-1."},
{min:180,t:"MIT 6.006 Introduction to Algorithms (Spring 2020), lectures 1–3 and recitations",u:"https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/",req:true,note:"Algorithms and computation, the word-RAM model, data structures and sorting."},
{min:90,t:"Cormen et al., Introduction to Algorithms, 4th ed., ch. 9 (medians and order statistics)",u:"https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/",req:false,note:"Randomised select and the median-of-medians algorithm."},
{min:120,t:"Jeff Erickson, Algorithms, ch. 1 (recursion), free online",u:"https://jeffe.cs.illinois.edu/teaching/algorithms/",req:false,note:"Includes Karatsuba and a lucid treatment of recursion trees."},
{min:60,t:"Dao et al., FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022)",u:"https://arxiv.org/abs/2205.14135",req:false,note:"An algorithm that changes no arithmetic, only the order of memory traffic, and speeds up attention several times."}],
ex:[
{t:"mc",q:md`Solve $T(n) = 3T(n/3) + n$.`,o:[md`$\Theta(n\log n)$`,md`$\Theta(n)$`,md`$\Theta(n^{\log_3 2})$`,md`$\Theta(n^2)$`],a:0,why:md`$n^{\log_3 3} = n = f(n)$, so this is case 2 of the master theorem: every level of the recursion tree costs $n$ and there are $\log_3 n$ levels.`},
{t:"num",q:md`How many inversions does the list 3, 1, 4, 1, 5, 9, 2, 6 contain? (Equal elements do not form an inversion.)`,a:8,tol:0,why:md`Count, for each element, the smaller elements to its right: 3 has 1, 1, 2 (three); 1 has none; 4 has 1, 2 (two); 1 has none; 5 has 2 (one); 9 has 2, 6 (two); 2 and 6 have none. Total 8.`},
{t:"num",q:md`A divide-and-conquer algorithm makes 5 recursive calls on inputs of half the size and does linear work to combine them. Its running time is $\Theta(n^c)$. Give $c$ to 3 decimal places.`,a:2.3219,tol:5e-4,why:md`$T(n) = 5T(n/2) + \Theta(n)$. Since $n^{\log_2 5}\approx n^{2.32}$ dominates $n$, case 1 gives $c = \log_2 5\approx2.322$.`},
{t:"num",q:md`What is the information-theoretic lower bound on the worst-case number of comparisons needed to sort 6 distinct elements?`,a:10,tol:0,why:md`$\lceil\log_2 6!\rceil = \lceil\log_2 720\rceil = 10$, since $2^9 = 512 < 720\le1024 = 2^{10}$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`$n\log n = O(n^{1.01})$`,md`$2^{n+1} = O(2^n)$`,md`$4^n = O(2^n)$`,md`$\log_2(n!) = \Theta(n\log n)$`,"Randomised quickselect runs in O(n) time in the worst case"],a:[0,1,3],why:md`$\log n$ grows slower than any positive power $n^{0.01}$. $2^{n+1} = 2\cdot2^n$. But $4^n/2^n = 2^n\to\infty$. Stirling gives $\log n! = n\log n - O(n)$. Quickselect is linear in *expectation*; its worst case is quadratic.`},
{t:"proof",q:md`Prove that any comparison-based sorting algorithm must make $\Omega(n\log n)$ comparisons in the worst case on inputs of $n$ distinct elements.`,sol:md`Model the algorithm on inputs of size $n$ as a binary decision tree: each internal node is a comparison $a_i < a_j$ with two outcomes, and each leaf is the output permutation. The algorithm must produce a different output for each of the $n!$ orderings of distinct inputs (two orderings sent to the same leaf would be sorted by the same permutation, and that is wrong for at least one of them), so the tree has at least $n!$ leaves. A binary tree of height $h$ has at most $2^h$ leaves, so $2^h\ge n!$ and $h\ge\log_2 n!$.

Now bound $n!$ below: at least $n/2$ of its factors are each at least $n/2$, so $n!\ge(n/2)^{n/2}$ and
$$h\ge\log_2 n!\ge\frac n2\log_2\frac n2 = \frac n2\log_2 n - \frac n2 = \Omega(n\log n).$$
The height of the tree is the worst-case number of comparisons. ∎`}
],
lab:{title:"Lab: inversions, quickselect and Karatsuba",pkgs:[],
prompt:md`Implement three divide-and-conquer algorithms:

1. \`sort_count(a)\`: return \`(sorted_list, inversions)\` by merge sort, counting inversions during the merge as described in the briefing. It must handle a reversed list of 20,000 elements quickly, so no $\Theta(n^2)$ counting.
2. \`quickselect(a, k)\`: return the $k$-th smallest element (0-based) in expected linear time with a random pivot. Do not sort the list (the tests check your source for a call to \`sorted\`). Handle duplicates by partitioning into less, equal and greater.
3. \`karatsuba(x, y)\`: multiply non-negative integers using three recursive products per level, falling back to \`x * y\` only when one of them is a single digit.`,
starter:md`import random

def sort_count(a):
    pass

def quickselect(a, k, rng=None):
    pass

def karatsuba(x, y):
    pass
`,
tests:md`import random, ast
rng = random.Random(1)
s, inv = sort_count([3, 1, 2])
assert s == [1, 2, 3] and inv == 2
for n in [0, 1, 2, 7, 50]:
    a = [rng.randint(0, 20) for _ in range(n)]
    s, inv = sort_count(a)
    brute = sum(1 for i in range(n) for j in range(i + 1, n) if a[i] > a[j])
    assert s == sorted(a), "sort_count must sort"
    assert inv == brute, f"inversions: expected {brute}, got {inv}"
big = list(range(20000, 0, -1))
s, inv = sort_count(big)
assert inv == 20000 * 19999 // 2, "a reversed list has n(n-1)/2 inversions (and this must run in O(n log n))"
for _ in range(30):
    a = [rng.randint(-100, 100) for _ in range(rng.randint(1, 60))]
    k = rng.randrange(len(a))
    assert quickselect(a, k) == sorted(a)[k], "quickselect must return the k-th smallest (0-based)"
tree = ast.parse(__src__)
qs = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "quickselect"][0]
names = {n.func.id for n in ast.walk(qs) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
assert "sorted" not in names, "quickselect must not sort the whole list"
for _ in range(30):
    x, y = rng.randint(0, 10**40), rng.randint(0, 10**40)
    assert karatsuba(x, y) == x * y
print("all good")
`,
solution:md`import random

def sort_count(a):
    a = list(a)
    if len(a) <= 1:
        return a, 0
    mid = len(a) // 2
    left, x = sort_count(a[:mid])
    right, y = sort_count(a[mid:])
    out, i, j, inv = [], 0, 0, x + y
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
            inv += len(left) - i
    out.extend(left[i:]); out.extend(right[j:])
    return out, inv

def quickselect(a, k, rng=None):
    rng = rng or random.Random(0)
    a = list(a)
    while True:
        if len(a) == 1:
            return a[0]
        p = a[rng.randrange(len(a))]
        lo = [x for x in a if x < p]
        eq = [x for x in a if x == p]
        if k < len(lo):
            a = lo
        elif k < len(lo) + len(eq):
            return p
        else:
            k -= len(lo) + len(eq)
            a = [x for x in a if x > p]

def karatsuba(x, y):
    if x < 10 or y < 10:
        return x * y
    m = max(len(str(x)), len(str(y))) // 2
    p = 10 ** m
    a, b = divmod(x, p)
    c, d = divmod(y, p)
    ac, bd = karatsuba(a, c), karatsuba(b, d)
    mid = karatsuba(a + b, c + d) - ac - bd
    return ac * p * p + mid * p + bd
`}},
{id:"alg2",title:"Graphs: search, topological order and shortest paths",
brief:md`
## Graphs are everywhere in AI

A **graph** $G = (V, E)$ is a set of vertices and a set of edges between them, directed or undirected, possibly weighted. Once you learn to see them, they are everywhere in this field. A neural network's forward computation is a directed acyclic graph of operations, and backpropagation is an algorithm on that graph. A search problem in classical AI is a graph of states connected by actions. Knowledge graphs store facts as labelled edges. Graph neural networks pass messages along edges. A retrieval index like HNSW (module 4) is a navigable graph over embedding vectors. The algorithms in this module are the primitives all of these are built from.

**Representation.** An **adjacency list** stores, for every vertex, the list of its neighbours: $\Theta(|V| + |E|)$ memory, and iterating over the neighbours of $u$ costs $\Theta(\deg u)$. An **adjacency matrix** stores an $|V|\times|V|$ table: $\Theta(|V|^2)$ memory and $O(1)$ edge lookup. Real graphs are usually sparse ($|E|\ll|V|^2$), so lists are the default. A dense matrix is the right choice when the graph is dense, or when you want linear algebra: the $(u, v)$ entry of $A^k$ counts walks of length $k$ from $u$ to $v$, and attention weights form a dense, weighted, fully connected graph over tokens.

## Breadth-first search

BFS explores a graph in layers: first the source $s$, then all vertices at distance 1, then distance 2, and so on, using a FIFO queue.

\`\`\`python
dist = {s: 0}; queue = deque([s])
while queue:
    u = queue.popleft()
    for v in adj[u]:
        if v not in dist:
            dist[v] = dist[u] + 1
            queue.append(v)
\`\`\`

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

You will implement BFS distances, Kahn's topological sort with cycle detection, and Dijkstra with Python's \`heapq\`. The tests compare all three against a brute-force Floyd–Warshall all-pairs computation on random graphs, and run Dijkstra on a 20,000-vertex graph that a quadratic implementation would struggle with.
`,
read:[
{min:360,t:"Cormen et al., Introduction to Algorithms, 4th ed., ch. 20 (elementary graph algorithms) and ch. 22, sections 22.1 and 22.3 (Bellman–Ford, Dijkstra)",u:"https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/",req:true,note:"BFS, DFS, edge classification, topological sort and the two single-source shortest-path algorithms with full correctness proofs."},
{min:300,t:"Jeff Erickson, Algorithms, ch. 5, 6 and 8 (basic graph algorithms, depth-first search, shortest paths)",u:"https://jeffe.cs.illinois.edu/teaching/algorithms/",req:true},
{min:300,t:"MIT 6.006 (Spring 2020), lectures 9–13 (BFS, DFS, weighted shortest paths, Bellman–Ford, Dijkstra)",u:"https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/",req:false},
{min:150,t:"Andrej Karpathy, The spelled-out intro to neural networks and backpropagation: building micrograd (video)",u:"https://www.youtube.com/watch?v=VMj-3S1tku0",req:false,note:"Watch for the topological sort in the backward pass."}],
ex:[
{t:"num",q:md`Directed edges with weights: $s\to a$ (4), $s\to b$ (1), $b\to a$ (2), $a\to c$ (1), $b\to c$ (5). What is the shortest distance from $s$ to $c$?`,a:4,tol:0,why:md`$s\to b\to a\to c$ costs $1 + 2 + 1 = 4$, beating $s\to a\to c$ (5) and $s\to b\to c$ (6).`},
{t:"mc",q:md`What is the running time of BFS on a graph stored as adjacency lists?`,o:[md`$\Theta(|V| + |E|)$`,md`$\Theta(|V|^2)$`,md`$\Theta(|E|\log|V|)$`,md`$\Theta(|V||E|)$`],a:0,why:md`Each vertex is enqueued once and each adjacency list is scanned once. $\Theta(|V|^2)$ is the cost with an adjacency matrix.`},
{t:"num",q:md`How many topological orders does the DAG on vertices $a, b, c, d, e, f$ with edges $a\to b$, $a\to c$, $b\to d$, $c\to d$, $d\to e$ have? (Vertex $f$ has no edges.)`,a:12,tol:0,why:md`Without $f$, the order is $a$, then $b$ and $c$ in either order, then $d$, then $e$: 2 orders. The isolated $f$ can go into any of the 6 positions of each, giving $2\times6 = 12$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A directed graph is acyclic if and only if depth-first search finds no back edge","Dijkstra's algorithm is correct with negative edge weights as long as there is no negative cycle","BFS computes shortest paths in an unweighted graph","Every finite DAG has at least one vertex with in-degree zero","A DAG has exactly one topological order"],a:[0,2,3],why:md`Dijkstra can finalise a vertex before a cheaper path through a negative edge is found, even without negative cycles; use Bellman–Ford. A DAG usually has many topological orders.`},
{t:"num",q:md`An adjacency matrix for a graph with $10^6$ vertices stores one bit per entry. How many gigabytes ($10^9$ bytes) does it need?`,a:125,tol:0.01,why:md`$(10^6)^2 = 10^{12}$ bits $= 1.25\times10^{11}$ bytes $= 125$ GB. Adjacency lists for a sparse graph with a few million edges need only tens of megabytes.`},
{t:"proof",q:md`Prove that a finite directed graph has a topological order if and only if it has no directed cycle.`,sol:md`(Only if.) Suppose there is a topological order and a cycle $v_1\to v_2\to\cdots\to v_k\to v_1$. Every edge points forward in the order, so $\text{pos}(v_1) < \text{pos}(v_2) < \cdots < \text{pos}(v_k) < \text{pos}(v_1)$, a contradiction.

(If.) First, every nonempty finite DAG has a vertex of in-degree zero: otherwise start anywhere and keep walking backwards along incoming edges. With finitely many vertices, the walk must revisit a vertex, which exhibits a directed cycle. Now induct on $|V|$. An empty graph has the empty order. Otherwise pick a vertex $v$ of in-degree zero, place it first, and delete it. The remaining graph is still acyclic, so by induction it has a topological order; append it after $v$. Every edge out of $v$ points forward, and no edge points into $v$, so the result is a topological order. (This proof is exactly Kahn's algorithm.) ∎`}
],
lab:{title:"Lab: BFS, Kahn's algorithm and Dijkstra",pkgs:[],
prompt:md`Graphs are dictionaries mapping each vertex to a list of neighbours (\`adj[u] = [v, ...]\`) or, for weighted graphs, of \`(v, weight)\` pairs. A vertex may be missing from the dictionary if it has no outgoing edges.

1. \`bfs_dist(adj, s)\`: return a dict of shortest hop counts from \`s\` to every **reachable** vertex (unreachable vertices are absent).
2. \`topo_sort(n, edges)\`: vertices are \`0..n-1\` and \`edges\` is a list of \`(u, v)\` pairs. Return a list in topological order, or \`None\` if the graph has a cycle. Use Kahn's algorithm.
3. \`dijkstra(adj, s)\`: non-negative weights; return a dict of shortest distances to every reachable vertex. Use \`heapq\` with lazy deletion.

The tests compare your answers with a brute-force Floyd–Warshall computation on random graphs, and run Dijkstra on a 20,000-vertex graph.`,
starter:md`import heapq
from collections import deque

def bfs_dist(adj, s):
    pass

def topo_sort(n, edges):
    pass

def dijkstra(adj, s):
    pass
`,
tests:md`import random, itertools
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
`,
solution:md`import heapq
from collections import deque

def bfs_dist(adj, s):
    dist = {s: 0}
    q = deque([s])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist

def topo_sort(n, edges):
    indeg = [0] * n
    out = [[] for _ in range(n)]
    for u, v in edges:
        out[u].append(v)
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in out[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order if len(order) == n else None

def dijkstra(adj, s):
    dist = {s: 0}
    pq = [(0, s)]
    done = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        for v, w in adj.get(u, []):
            nd = d + w
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist
`}},
{id:"alg3",title:"Dynamic programming: alignment, subsequences and Viterbi",
brief:md`
## The idea: solve each subproblem once

**Dynamic programming** (DP) applies when a problem has two properties:

1. **Optimal substructure.** An optimal solution is assembled from optimal solutions to smaller subproblems.
2. **Overlapping subproblems.** The same subproblems recur many times in a naive recursion.

The naive recursion for Fibonacci numbers, $F(n) = F(n-1) + F(n-2)$, makes $\Theta(\varphi^n)$ calls, where $\varphi\approx1.618$, because it recomputes $F(n-2)$ twice, $F(n-3)$ three times, and so on. Store each value the first time it is computed and the cost drops to $\Theta(n)$. You can store values on demand during the recursion (**memoisation**, top-down) or fill a table in an order where every dependency is ready (**tabulation**, bottom-up).

The cleanest way to think about any DP is as a **shortest or longest path in a DAG**: the vertices are subproblems, an edge means "this subproblem uses that one", and a topological order of the DAG (module 2) is a valid order to fill the table. The cost is (number of subproblems) $\times$ (work per subproblem). Designing a DP is the art of choosing subproblems that are few and that compose.

Richard Bellman named the method in the 1950s, and his *Bellman equation* is the same idea applied to sequential decisions. It is the foundation of the reinforcement learning course later in this curriculum: value iteration and Q-learning are dynamic programming.

## Edit distance

The **edit distance** (Levenshtein distance) between strings $a$ and $b$ is the minimum number of insertions, deletions and substitutions turning $a$ into $b$. It is how speech recognition is scored (**word error rate** is the edit distance between word sequences, divided by the reference length), how spell-checkers rank corrections, and how biologists align DNA.

Let $D[i][j]$ be the edit distance between the prefixes $a[{:}i]$ and $b[{:}j]$. Look at the last column of an optimal alignment of these prefixes. It is either $a_i$ aligned with $b_j$ (a match or a substitution), $a_i$ deleted, or $b_j$ inserted. Hence
$$D[i][j] = \min\begin{cases}D[i-1][j] + 1 & \text{delete } a_i\\ D[i][j-1] + 1 & \text{insert } b_j\\ D[i-1][j-1] + [a_i\ne b_j] & \text{match or substitute}\end{cases}$$
with $D[i][0] = i$ and $D[0][j] = j$. There are $(n+1)(m+1)$ subproblems at $O(1)$ each, so the cost is $\Theta(nm)$ time. The distance alone needs only two rows, $O(\min(n, m))$ space. To recover *which* edits to make, keep the whole table and **backtrace** from $D[n][m]$, at each cell moving to a predecessor that achieves the minimum. (Hirschberg's algorithm recovers the alignment in linear space by divide and conquer.)

:::example kitten to sitting
$D = 3$: substitute k with s, substitute e with i, and insert g at the end. The alignment is S M M M S M I, reading k/s, i/i, t/t, t/t, e/i, n/n, then an inserted g. The lengths differ by one, so at least one insertion is forced, and filling in the $7\times8$ table confirms that no two edits suffice.
:::

:::pitfall Different cost conventions give different numbers
Jurafsky and Martin's textbook example, *intention* to *execution*, has distance 5 with unit substitution cost but 8 when a substitution costs 2 (equivalent to a deletion plus an insertion). Speech toolkits, spell-checkers and bioinformatics packages all use different costs. Always state the convention.
:::

## Longest increasing subsequence

Given a sequence, find the length of its longest *strictly* increasing subsequence (not necessarily contiguous). The obvious DP lets $L[i]$ be the length of the longest increasing subsequence ending at position $i$, with $L[i] = 1 + \max\{L[j] : j < i, a_j < a_i\}$, which takes $\Theta(n^2)$.

A cleverer invariant gives $\Theta(n\log n)$. Maintain an array $\text{tails}$, where $\text{tails}[k]$ is the *smallest possible last element* of an increasing subsequence of length $k + 1$ among the elements seen so far. Two facts make it work:

1. $\text{tails}$ is strictly increasing. If $\text{tails}[k]\ge\text{tails}[k+1]$, drop the last element of the length-$(k+2)$ subsequence ending at $\text{tails}[k+1]$, and you get a length-$(k+1)$ subsequence ending below $\text{tails}[k+1]\le\text{tails}[k]$, contradicting minimality.
2. A new element $x$ extends the longest subsequence whose tail is less than $x$. So find the first $k$ with $\text{tails}[k]\ge x$ by **binary search**, and set $\text{tails}[k] = x$ (or append if there is none).

The answer is the final length of $\text{tails}$. The array is not itself a valid subsequence, which surprises people.

:::check Run the algorithm on 10, 9, 2, 5, 3, 7, 101, 18.
tails evolves: [10], [9], [2], [2, 5], [2, 3], [2, 3, 7], [2, 3, 7, 101], [2, 3, 7, 18]. The LIS length is 4, for example 2, 3, 7, 18.
:::

## Viterbi decoding: DP over hidden states

A **hidden Markov model** has hidden states $s_t$ following a Markov chain with initial distribution $\pi$ and transition matrix $A$, and observations $o_t$ drawn from emission distributions $B_{s}(o)$. HMMs powered speech recognition and part-of-speech tagging for decades, and their algorithms survive in modern systems. The decoding problem asks for the most probable state sequence given the observations,
$$\arg\max_{s_{1:T}}\ \pi_{s_1}B_{s_1}(o_1)\prod_{t=2}^TA_{s_{t-1}s_t}B_{s_t}(o_t).$$
There are $S^T$ sequences, but the problem has optimal substructure: the best path to state $s$ at time $t$ extends the best path to *some* state at time $t-1$. Let $\delta_t(s)$ be the log-probability of the best path ending in state $s$ at time $t$. Then
$$\delta_1(s) = \log\pi_s + \log B_s(o_1),\qquad\delta_t(s) = \max_r\big[\delta_{t-1}(r) + \log A_{rs}\big] + \log B_s(o_t),$$
and storing the maximising $r$ (the **backpointer**) at each step lets you trace back the best path. The cost is $\Theta(TS^2)$ instead of $\Theta(S^T)$.

Replace every $\max$ with a sum (log-sum-exp in log space) and the same recursion becomes the **forward algorithm**, which computes the total probability of the observations. The two are the same algorithm over different *semirings* (max-plus versus sum-product), an observation that unifies a remarkable amount of probabilistic inference. **Connectionist temporal classification** (CTC; Graves et al., 2006), still used to train speech recognisers, is a forward algorithm that sums over all alignments between audio frames and a label sequence.

:::pitfall Multiply probabilities and you get zero
Over 1,000 time steps with probabilities around 0.1, the product is about $10^{-1000}$, far below the smallest positive double (about $10^{-308}$). It underflows to exactly zero and every path ties. Always work with log-probabilities, where products become sums.
:::

## Pseudo-polynomial time: a warning

The 0/1 **knapsack** problem (choose items with weights $w_i$ and values $v_i$ to maximise value under capacity $W$) has a DP over (items considered, capacity used) that runs in $\Theta(nW)$. That looks polynomial, but the input encodes $W$ in about $\log_2W$ bits, so $\Theta(nW)$ is *exponential in the input size*. Such algorithms are called **pseudo-polynomial**. Knapsack is NP-hard (module 5), and this DP does not contradict that.

:::check How many ways are there to climb 10 stairs taking 1 or 2 steps at a time?
Let $W(n)$ be the count. The last move is a single or a double step, so $W(n) = W(n-1) + W(n-2)$, with $W(0) = W(1) = 1$. That's Fibonacci: $W(10) = 89$.
:::

## In the lab

You will implement edit distance with a backtrace that the tests replay to check it, LIS in $O(n\log n)$ (tested on 200,000 elements), and Viterbi in log space, checked against exhaustive search over every state sequence on random small HMMs.
`,
read:[
{min:300,t:"Cormen et al., Introduction to Algorithms, 4th ed., ch. 14 (dynamic programming)",u:"https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/",req:true,note:"Rod cutting, matrix-chain multiplication, longest common subsequence, and the elements of dynamic programming. Do exercise 14.4-5 (LIS)."},
{min:240,t:"Jeff Erickson, Algorithms, ch. 3 (dynamic programming)",u:"https://jeffe.cs.illinois.edu/teaching/algorithms/",req:true,note:"Includes edit distance and a clear recipe for designing recurrences."},
{min:150,t:"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft: section 2.8 (minimum edit distance) and appendix A (hidden Markov models)",u:"https://web.stanford.edu/~jurafsky/slp3/",req:true},
{min:180,t:"Rabiner, A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition (1989)",u:"https://doi.org/10.1109/5.18626",req:false,note:"The classic tutorial: forward, Viterbi and Baum–Welch."},
{min:90,t:"Graves et al., Connectionist Temporal Classification (ICML 2006)",u:"https://www.cs.toronto.edu/~graves/icml_2006.pdf",req:false,note:"A forward algorithm over alignments, used to train speech recognisers without frame labels."}],
ex:[
{t:"num",q:md`What is the edit distance (unit cost for insertion, deletion and substitution) between *sunday* and *saturday*?`,a:3,tol:0,why:md`Insert a and t after s, then substitute n with r: s(at)u(n→r)day. The lengths differ by 2, so at least two insertions are needed, and the table confirms that two edits are not enough.`},
{t:"num",q:md`What is the length of the longest strictly increasing subsequence of 5, 1, 6, 2, 7, 3, 8, 4, 9?`,a:5,tol:0,why:md`For example 1, 2, 3, 4, 9 or 5, 6, 7, 8, 9. Running the tails algorithm gives a final array of length 5.`},
{t:"mc",q:md`What is the running time of the Viterbi algorithm for an HMM with $S$ states on $T$ observations?`,o:[md`$\Theta(TS^2)$`,md`$\Theta(S^T)$`,md`$\Theta(TS)$`,md`$\Theta(T^2S)$`],a:0,why:md`For each of $T$ time steps and each of $S$ states, it maximises over $S$ predecessors.`},
{t:"num",q:md`0/1 knapsack with capacity 10 and items (weight, value): (5, 10), (4, 40), (6, 30), (3, 50). What is the maximum total value?`,a:90,tol:0,why:md`Take the items of weight 4 and 3 (value 90, weight 7). Every other feasible subset is worse: for example weights 4 + 6 give 70 and 3 + 6 give 80.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`The $\Theta(nW)$ knapsack algorithm runs in time polynomial in the input size`,"The forward algorithm is the Viterbi recursion with max replaced by sum","Memoisation and tabulation of the same recurrence have the same asymptotic running time","At the end of the O(n log n) LIS algorithm, the tails array is itself an increasing subsequence of the input","Edit distance satisfies the triangle inequality"],a:[1,2,4],why:md`$W$ is written in $\log W$ bits, so $nW$ is pseudo-polynomial. The tails array is sorted but its elements need not appear in that order in the input. Edit distance is a metric: editing $a$ to $b$ and then $b$ to $c$ is one way to edit $a$ to $c$.`},
{t:"proof",q:md`Let $D[i][j]$ be the edit distance between the prefixes $a_1\cdots a_i$ and $b_1\cdots b_j$. Prove that for $i, j\ge1$,
$$D[i][j] = \min\big(D[i-1][j] + 1,\ D[i][j-1] + 1,\ D[i-1][j-1] + [a_i\ne b_j]\big).$$`,sol:md`View an edit sequence as an **alignment**: a sequence of columns, each pairing a character of $a$ with a character of $b$ (match or substitution, cost $[a\ne b]$), a character of $a$ with a gap (deletion, cost 1), or a gap with a character of $b$ (insertion, cost 1), using both strings in order. Its cost is the number of edits.

($\le$) Each option on the right extends an optimal alignment of smaller prefixes by one column: deleting $a_i$, inserting $b_j$, or pairing $a_i$ with $b_j$. Each gives a valid alignment of $a_{1..i}$ with $b_{1..j}$ of the stated cost, so the optimum is at most each of them.

($\ge$) Take an optimal alignment of $a_{1..i}$ with $b_{1..j}$ and look at its last column. It is one of three kinds. If it deletes $a_i$, the remaining columns align $a_{1..i-1}$ with $b_{1..j}$ and cost at least $D[i-1][j]$, so the total is at least $D[i-1][j] + 1$. The insertion case is symmetric. If it pairs $a_i$ with $b_j$, the rest costs at least $D[i-1][j-1]$, for a total of at least $D[i-1][j-1] + [a_i\ne b_j]$. In every case the optimum is at least the minimum on the right. ∎`}
],
lab:{title:"Lab: edit distance, LIS and Viterbi",pkgs:[],
prompt:md`1. \`edit_distance(a, b)\`: return \`(distance, ops)\` with unit costs, where \`ops\` is the alignment as a list of \`"M"\` (match), \`"S"\` (substitute), \`"D"\` (delete a character of \`a\`) and \`"I"\` (insert a character of \`b\`). The tests replay your \`ops\` and check that they cost exactly the distance.
2. \`lis_length(a)\`: the length of the longest strictly increasing subsequence, in $O(n\log n)$ with \`bisect\`.
3. \`viterbi(log_pi, log_A, log_B, obs)\`: all arguments are log-probabilities as nested lists: \`log_pi[s]\`, \`log_A[r][s]\` for the transition $r\to s$, \`log_B[s][o]\` for emissions. Return \`(path, logprob)\`: the most probable state sequence and its log-probability. The tests compare with exhaustive search over all state sequences.`,
starter:md`import bisect

def edit_distance(a, b):
    pass

def lis_length(a):
    pass

def viterbi(log_pi, log_A, log_B, obs):
    pass
`,
tests:md`import random, itertools, math, ast
rng = random.Random(3)
def apply(a, b, ops):
    i = j = 0; cost = 0
    for op in ops:
        if op == "M":
            assert a[i] == b[j], "M must align equal characters"; i += 1; j += 1
        elif op == "S":
            assert a[i] != b[j], "S must align different characters"; i += 1; j += 1; cost += 1
        elif op == "D":
            i += 1; cost += 1
        elif op == "I":
            j += 1; cost += 1
        else:
            raise AssertionError("ops must be M, S, D or I")
    assert i == len(a) and j == len(b), "the alignment must consume both strings"
    return cost
d, ops = edit_distance("kitten", "sitting")
assert d == 3 and apply("kitten", "sitting", ops) == 3
assert edit_distance("", "abc")[0] == 3 and edit_distance("abc", "abc")[0] == 0
def brute_ed(a, b):
    if not a: return len(b)
    if not b: return len(a)
    return min(brute_ed(a[1:], b) + 1, brute_ed(a, b[1:]) + 1, brute_ed(a[1:], b[1:]) + (a[0] != b[0]))
for _ in range(40):
    a = "".join(rng.choice("acgt") for _ in range(rng.randint(0, 6)))
    b = "".join(rng.choice("acgt") for _ in range(rng.randint(0, 6)))
    d, ops = edit_distance(a, b)
    assert d == brute_ed(a, b), f"edit_distance({a!r}, {b!r}) should be {brute_ed(a, b)}"
    assert apply(a, b, ops) == d, "the backtrace must cost exactly the distance"
def brute_lis(a):
    best = [1] * len(a)
    for i in range(len(a)):
        for j in range(i):
            if a[j] < a[i]: best[i] = max(best[i], best[j] + 1)
    return max(best, default=0)
assert lis_length([]) == 0 and lis_length([5, 5, 5]) == 1, "LIS is strictly increasing"
for _ in range(40):
    a = [rng.randint(0, 30) for _ in range(rng.randint(1, 40))]
    assert lis_length(a) == brute_lis(a)
big = [rng.random() for _ in range(200000)]
assert lis_length(sorted(big)) == 200000, "lis_length must run in O(n log n)"
for _ in range(15):
    S, V, T = rng.randint(2, 3), rng.randint(2, 3), rng.randint(1, 5)
    def dist(k):
        w = [rng.random() + 0.05 for _ in range(k)]; z = sum(w)
        return [math.log(x / z) for x in w]
    lp = dist(S); lA = [dist(S) for _ in range(S)]; lB = [dist(V) for _ in range(S)]
    obs = [rng.randrange(V) for _ in range(T)]
    def score(p):
        return lp[p[0]] + lB[p[0]][obs[0]] + sum(lA[p[t - 1]][p[t]] + lB[p[t]][obs[t]] for t in range(1, T))
    best = max(itertools.product(range(S), repeat=T), key=score)
    path, lpv = viterbi(lp, lA, lB, obs)
    assert len(path) == T, "the path must have one state per observation"
    assert abs(lpv - score(best)) < 1e-9, "viterbi must return the log-probability of the best path"
    assert abs(score(path) - lpv) < 1e-9, "the returned path must achieve the returned score"
print("all good")
`,
solution:md`import bisect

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
`}},
{id:"alg4",title:"Heaps, hashing and approximate search",
brief:md`
## Priority queues and binary heaps

A **priority queue** supports two operations: insert an item with a key, and extract the item with the smallest (or largest) key. It is the engine inside Dijkstra's algorithm, event simulators, schedulers, A\* search and top-$k$ selection.

The standard implementation is a **binary heap**: a complete binary tree stored in an array, with the children of index $i$ at $2i + 1$ and $2i + 2$ (0-based) and the parent at $\lfloor(i-1)/2\rfloor$. The *heap property* says every parent's key is at most its children's, so the minimum sits at index 0. Insert appends at the end and **sifts up** (swap with the parent while smaller); extract-min moves the last element to the root and **sifts down** (swap with the smaller child while larger). Both cost $O(\log n)$, the height of the tree.

Building a heap from $n$ items by sifting down from the last parent to the root costs only $O(n)$, not $O(n\log n)$. A node at height $h$ sifts down at most $h$ levels, and there are at most $\lceil n/2^{h+1}\rceil$ such nodes, so the total is $\sum_h h\,n/2^{h+1} = O(n)$ because $\sum_h h/2^h = 2$.

**Top-$k$.** To keep the $k$ largest of a stream of $n$ items, maintain a *min*-heap of size $k$. Each new item is compared with the root, the smallest of the current top $k$; if it is larger, it replaces the root and sifts down. That's $O(n\log k)$ time and $O(k)$ memory, and it works on a stream you can only read once. Top-$k$ sampling in language models, $k$-nearest-neighbour classification and leaderboard maintenance all use this pattern.

:::check Why a min-heap for the $k$ largest, not a max-heap?
The decision for each new item is "does it beat the *weakest* member of the current top $k$?" A min-heap puts the weakest member at the root, where it can be inspected in $O(1)$ and replaced in $O(\log k)$. A max-heap would put the strongest member at the root, which is useless for that question.
:::

## Beam search: approximate search over sequences

A language model defines $p(y_1, \ldots, y_T) = \prod_tp(y_t\mid y_{<t})$. Finding the most probable output sequence exactly is hopeless: with a vocabulary of 50,000 tokens there are $50{,}000^T$ sequences. **Greedy decoding** takes the most probable token at each step. **Beam search** keeps the $k$ highest-scoring partial sequences (the *beam*), extends each by every possible next token, and keeps the best $k$ of the extensions, scoring by the sum of log-probabilities. Hypotheses that emit the end-of-sequence token are set aside as finished. With $k = 1$ it is greedy decoding; as $k\to\infty$ it becomes exhaustive search.

:::example How greedy decoding walks into a trap
Suppose $p(\text{A}) = 0.6$ and $p(\text{B}) = 0.4$ for the first token. After A, the model is uncertain: $p(\text{end}\mid\text{A}) = 0.5$. After B it is certain: $p(\text{end}\mid\text{B}) = 1$. Greedy picks A and ends with a sequence of probability $0.6\times0.5 = 0.3$. A beam of width 2 keeps B alive and finds $0.4\times1 = 0.4$. Locally best is not globally best, which is the whole reason search algorithms exist. You test exactly this case in the lab.
:::

:::pitfall Beam search prefers short, bland outputs
Every token adds a negative log-probability, so shorter hypotheses have higher scores, and wide beams in machine translation notoriously return truncated or even empty translations. Systems use *length normalisation* (divide the score by the length raised to some power) or a length penalty. More fundamentally, Meister, Cotterell and Vieira (2020) argue that the most probable sequence is often *not* what we want, and that beam search's errors are partly a useful bias. For open-ended generation, sampling methods (top-$k$, nucleus) usually produce better text than any search for the mode.
:::

## Hashing

A **hash table** stores keys in an array of $m$ buckets at position $h(\text{key})$. With $n$ keys and load factor $\alpha = n/m$ kept below a constant (by resizing), lookups cost $O(1)$ *in expectation*. That expectation needs randomness somewhere. A fixed hash function can be attacked with keys that all collide, so theory uses a **universal family** (Carter and Wegman, 1979): for any two distinct keys $x\ne y$, $\Pr_h[h(x) = h(y)]\le1/m$ when $h$ is drawn at random from the family. The classic family is $h_{a,b}(x) = ((ax + b)\bmod p)\bmod m$ for a prime $p$. Python randomises its string hashing for each process for the same reason, which is also why \`hash("cat")\` differs between runs.

## Similarity search at scale: MinHash and LSH

Deduplicating a pretraining corpus means finding *near*-duplicate documents among billions. Lee et al. (2021) showed that deduplicating training data makes language models memorise less and train more efficiently, and near-duplicate detection by MinHash is now a standard step in building pretraining corpora.

Represent each document as the set of its word $n$-grams (*shingles*). The **Jaccard similarity** of sets $A$ and $B$ is $J(A, B) = |A\cap B|/|A\cup B|$. Comparing all pairs is quadratic in the number of documents, and each comparison touches whole sets. **MinHash** (Broder, 1997) compresses each set to a short signature that preserves Jaccard similarity.

**The key fact.** Apply a random permutation $\pi$ to the universe of shingles. Then
$$\Pr\big[\min\pi(A) = \min\pi(B)\big] = J(A, B).$$
Look at the element of $A\cup B$ that comes first under $\pi$. Every element of $A\cup B$ is equally likely to be first, and the two minima agree exactly when that first element is in $A\cap B$. So with $k$ independent hash functions (standing in for permutations), the fraction of agreeing coordinates is an unbiased estimate of $J$ with variance $J(1 - J)/k$. With $k = 400$ the standard error is at most $0.025$.

**Locality-sensitive hashing.** Signatures still need pairwise comparison. **Banding** fixes that: split each signature into $b$ bands of $r$ rows, hash each band, and call two documents *candidates* if they collide in at least one band. Two documents with similarity $s$ agree on a whole band with probability $s^r$, so
$$\Pr[\text{candidate}] = 1 - (1 - s^r)^b.$$
This is an S-shaped curve in $s$, with its steep part near $s\approx(1/b)^{1/r}$. With $b = 20$ and $r = 5$, that threshold is about $0.55$: pairs at similarity $0.8$ become candidates with probability above $0.99$, and pairs at $0.3$ with probability under $0.05$. Choosing $b$ and $r$ trades false positives against false negatives.

:::pitfall Linear hashes on structured keys
The hash $h(x) = (ax + b)\bmod p$ is universal, but MinHash needs something closer to a random permutation, and on highly structured keys such as consecutive integers the linear hash's minima are correlated, which biases the estimate. Real pipelines first hash shingles with a strong hash function (so the keys look random) and then apply the cheap linear family.
:::

## Bloom filters

A **Bloom filter** (Bloom, 1970) answers "have I seen this item?" with no false negatives and a tunable false-positive rate, using far less memory than storing the items. It is an array of $m$ bits and $k$ hash functions. Insertion sets the $k$ bits $h_1(x), \ldots, h_k(x)$; a query answers "yes" if all $k$ bits are set. After $n$ insertions, a given bit is still 0 with probability $(1 - 1/m)^{kn}\approx e^{-kn/m}$, so the false-positive rate is about
$$\big(1 - e^{-kn/m}\big)^k,$$
which is minimised at $k = (m/n)\ln2$, giving about $0.6185^{m/n}$. Ten bits per item gives under 1% false positives, whatever the items are. Bloom filters are used for exact-duplicate removal in data pipelines, in databases to skip disk reads, and in web crawlers to avoid revisiting URLs.

:::check With $m/n = 10$ bits per item and $k = 7$, what is the false-positive rate?
$(1 - e^{-0.7})^7\approx(0.5034)^7\approx0.0082$, about 0.8%.
:::

## Vector search for retrieval

Retrieval-augmented generation embeds documents as vectors and retrieves the nearest neighbours of a query embedding. Exact search costs $O(nd)$ per query for $n$ vectors in $d$ dimensions, too slow at billions of vectors, and in high dimensions tree-based indexes degrade towards brute force (one face of the *curse of dimensionality*). Production systems therefore use approximate methods. **HNSW** (Malkov and Yashunin, 2016) builds a layered proximity graph and searches it greedily from coarse to fine layers, giving high recall with roughly logarithmic query cost in practice. **Product quantisation** (Jégou, Douze and Schmid, 2011) compresses vectors into short codes so billions fit in memory. Libraries like FAISS combine both ideas.

## In the lab

You will implement heap-based top-$k$ over a stream, beam search over a toy language model (checked against exhaustive search, and against the greedy trap above), MinHash signatures with a Jaccard estimator, and the LSH candidate probability.
`,
read:[
{min:240,t:"Cormen et al., Introduction to Algorithms, 4th ed., ch. 6 (heapsort) and ch. 11 (hash tables)",u:"https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/",req:true,note:"Heaps, priority queues, linear-time heapify, universal hashing and open addressing."},
{min:240,t:"Leskovec, Rajaraman and Ullman, Mining of Massive Datasets, ch. 3 (finding similar items)",u:"http://www.mmds.org/",req:true,note:"Shingling, MinHash, LSH banding and the S-curve. The book is free."},
{min:60,t:"Lee et al., Deduplicating Training Data Makes Language Models Better (2021)",u:"https://arxiv.org/abs/2107.06499",req:true,note:"MinHash near-duplicate removal applied to pretraining corpora, with measured effects on memorisation."},
{min:90,t:"Malkov and Yashunin, Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (2016)",u:"https://arxiv.org/abs/1603.09320",req:false},
{min:60,t:"Meister, Cotterell and Vieira, If Beam Search is the Answer, What was the Question? (2020)",u:"https://arxiv.org/abs/2010.02650",req:false}],
ex:[
{t:"mc",q:md`In a binary heap stored in a 0-based array, where are the children of index $i$?`,o:[md`$2i + 1$ and $2i + 2$`,md`$2i$ and $2i + 1$`,md`$i + 1$ and $i + 2$`,md`$\lfloor i/2\rfloor$ and $\lfloor i/2\rfloor + 1$`],a:0,why:md`With the root at 0, the children are $2i + 1$ and $2i + 2$ and the parent is $\lfloor(i-1)/2\rfloor$. The $2i, 2i + 1$ convention is for 1-based arrays.`},
{t:"num",q:md`LSH with $b = 20$ bands of $r = 5$ rows. What is the probability that two documents with Jaccard similarity $0.5$ become candidates? (3 decimal places)`,a:0.47005,tol:1e-3,why:md`$1 - (1 - 0.5^5)^{20} = 1 - (31/32)^{20}\approx0.470$. Similarity 0.5 sits just below the threshold $(1/20)^{1/5}\approx0.55$.`},
{t:"num",q:md`A Bloom filter has 12 bits per stored item. Rounded to the nearest integer, how many hash functions minimise its false-positive rate?`,a:8,tol:0,why:md`$k = (m/n)\ln2 = 12\times0.693\approx8.32$, so 8.`},
{t:"num",q:md`Two sets have Jaccard similarity $0.5$. What is the standard error of a MinHash estimate with $k = 100$ hash functions?`,a:0.05,tol:1e-6,why:md`Each coordinate agrees with probability $J$, independently, so the estimate is a mean of Bernoulli($J$) variables with standard error $\sqrt{J(1-J)/k} = \sqrt{0.25/100} = 0.05$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Beam search with beam width 1 is greedy decoding","Beam search with a large enough fixed width always returns the most probable sequence of any length","Without length normalisation, beam search scores favour shorter sequences","Building a binary heap from n items takes O(n) time","A Bloom filter can report that an inserted item is absent"],a:[0,2,3],why:md`A fixed width can still prune the optimal prefix early. Bloom filters have false positives but never false negatives.`},
{t:"proof",q:md`Let $A$ and $B$ be nonempty finite subsets of a universe $U$, and let $\pi$ be a uniformly random permutation of $U$. Prove that $\Pr[\min\pi(A) = \min\pi(B)] = J(A, B) = \frac{|A\cap B|}{|A\cup B|}$.`,sol:md`Let $x^\ast$ be the element of $A\cup B$ with the smallest value $\pi(x^\ast)$. Since $\pi$ is a uniformly random permutation, its restriction to $A\cup B$ orders those elements uniformly at random, so $x^\ast$ is uniformly distributed on $A\cup B$.

If $x^\ast\in A\cap B$, then $x^\ast$ achieves the minimum of $\pi$ over both $A$ and $B$, so $\min\pi(A) = \min\pi(B)$. If $x^\ast\in A\setminus B$, then $\min\pi(A) = \pi(x^\ast)$, while every element of $B$ lies in $A\cup B$ and differs from $x^\ast$, so $\min\pi(B) > \pi(x^\ast)$ and the minima differ. The case $x^\ast\in B\setminus A$ is symmetric. Hence the minima agree exactly when $x^\ast\in A\cap B$, which has probability $|A\cap B|/|A\cup B|$. ∎`}
],
lab:{title:"Lab: top-k, beam search and MinHash",pkgs:[],
prompt:md`1. \`topk(xs, k)\`: the \`k\` largest items of any iterable, largest first, using a min-heap of size \`k\` (\`heapq\`).
2. \`beam_search(step_fn, bos, eos, k, maxlen)\`: \`step_fn(seq)\` takes a tuple of tokens and returns a dict mapping each next token to its log-probability. Start from the hypothesis \`(bos,)\` with score 0. For up to \`maxlen\` steps, extend every live hypothesis by every token; an extension ending in \`eos\` is **finished** and set aside; keep the \`k\` best unfinished extensions as the new live set. Return up to \`k\` finished \`(sequence, score)\` pairs, best first.
3. \`minhash_sig(s, num_perm, seed=0)\`: for a set of integers, draw \`num_perm\` hash functions $h(x) = (ax + b)\bmod P$ with \`P\` $= 2^{61} - 1$, using \`rng = random.Random(seed)\` and, for each function in turn, \`a = rng.randrange(1, P)\` then \`b = rng.randrange(0, P)\`. Return the list of minima.
4. \`est_jaccard(sig1, sig2)\`: the fraction of agreeing coordinates.
5. \`lsh_prob(s, b, r)\`: the candidate probability for similarity \`s\` with \`b\` bands of \`r\` rows.`,
starter:md`import heapq, random

def topk(xs, k):
    pass

def beam_search(step_fn, bos, eos, k, maxlen):
    pass

P = (1 << 61) - 1

def minhash_sig(s, num_perm, seed=0):
    pass

def est_jaccard(sig1, sig2):
    pass

def lsh_prob(s, b, r):
    pass
`,
tests:md`import random, math, itertools
rng = random.Random(4)
for _ in range(20):
    xs = [rng.randint(-1000, 1000) for _ in range(rng.randint(1, 300))]
    k = rng.randint(1, 20)
    assert topk(iter(xs), k) == sorted(xs, reverse=True)[:k], "topk must return the k largest, largest first, from any iterable"
# toy language model over tokens a, b and end-of-sequence "</s>"
def lm(seq):
    h = hash(seq) % 1000
    r = random.Random(h)
    w = [r.random() + 0.1 for _ in range(3)]
    if len(seq) == 1:
        w[2] = 0.0001
    z = sum(w)
    return {t: math.log(x / z) for t, x in zip(["a", "b", "</s>"], w)}
best, bs = None, -1e18
for L in range(1, 6):
    for mid in itertools.product("ab", repeat=L - 1):
        seq = ("<s>",) + mid
        sc = 0.0
        for i in range(1, len(seq)):
            sc += lm(seq[:i])[seq[i]]
        sc += lm(seq)["</s>"]
        if sc > bs:
            best, bs = seq + ("</s>",), sc
out = beam_search(lm, "<s>", "</s>", 64, 5)
assert out and out[0][0] == best and abs(out[0][1] - bs) < 1e-9, "a wide beam must find the exhaustive optimum"
assert all(out[i][1] >= out[i + 1][1] for i in range(len(out) - 1)), "results must be sorted by score"
def trap(seq):
    if seq == ("<s>",):
        return {"A": math.log(0.6), "B": math.log(0.4)}
    if seq == ("<s>", "A"):
        return {"</s>": math.log(0.5), "x": math.log(0.5)}
    if seq == ("<s>", "B"):
        return {"</s>": 0.0}
    return {"</s>": 0.0}
g = beam_search(trap, "<s>", "</s>", 1, 2)
b2 = beam_search(trap, "<s>", "</s>", 2, 2)
assert g[0][0] == ("<s>", "A", "</s>"), "with k = 1 beam search is greedy and takes the trap"
assert b2[0][0] == ("<s>", "B", "</s>") and abs(b2[0][1] - math.log(0.4)) < 1e-12, "with k = 2 it should escape the trap"
pool = random.Random(11).sample(range(1 << 30), 4000)
A = set(pool[:3000]); B = set(pool[1000:])
true_j = len(A & B) / len(A | B)
s1, s2 = minhash_sig(A, 400, seed=7), minhash_sig(B, 400, seed=7)
assert len(s1) == 400
s1b = minhash_sig(set(sorted(A)), 400, seed=7)
assert s1b == s1, "the same set and seed must give the same signature"
est = est_jaccard(s1, s2)
assert abs(est - true_j) < 0.08, f"MinHash estimate {est:.3f} is far from the true Jaccard {true_j:.3f}"
assert est_jaccard(s1, s1b) == 1.0
assert abs(lsh_prob(0.8, 20, 5) - (1 - (1 - 0.8 ** 5) ** 20)) < 1e-12
assert lsh_prob(0.3, 20, 5) < 0.05 and lsh_prob(0.8, 20, 5) > 0.99, "the banding S-curve should separate 0.3 from 0.8"
print("all good")
`,
solution:md`import heapq, random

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
`}},
{id:"alg5",title:"Complexity, reductions and NP-hardness in AI",
brief:md`
## Easy and hard problems

Some problems have algorithms whose running time is polynomial in the input size; others, as far as anyone knows, do not. This module makes that distinction precise, teaches you to *prove* that a problem is hard, and then shows what practitioners do anyway, because many of the central problems of AI are provably hard in the worst case and solved every day in practice.

We work with **decision problems** (yes-or-no questions) and measure cost in the length of the input in bits.

- **P** is the class of decision problems solvable in polynomial time.
- **NP** is the class of decision problems where every *yes* instance has a short **certificate** that can be checked in polynomial time. For satisfiability, the certificate is a satisfying assignment: hard to find, perhaps, but easy to check.

Clearly $\text{P}\subseteq\text{NP}$. Whether they are equal is the most famous open problem in computer science. Almost everyone believes $\text{P}\ne\text{NP}$, but nobody has proved it.

:::pitfall NP does not mean "not polynomial"
NP stands for *nondeterministic polynomial time*: problems a machine could solve in polynomial time if it could guess the certificate. Every problem in P is also in NP. "NP-hard" is the term for "at least as hard as everything in NP", and an NP-hard problem need not even be in NP.
:::

## Reductions

A **polynomial-time reduction** from problem $A$ to problem $B$, written $A\le_pB$, is a polynomial-time computable map $f$ from instances of $A$ to instances of $B$ such that $x$ is a yes instance of $A$ if and only if $f(x)$ is a yes instance of $B$. If $A\le_pB$ and $B$ is in P, then so is $A$. Read it as "$B$ is at least as hard as $A$".

A problem $B$ is **NP-hard** if every problem in NP reduces to it, and **NP-complete** if it is also in NP. The **Cook–Levin theorem** (1971) showed that Boolean satisfiability (SAT) is NP-complete by encoding the computation of any polynomial-time verifier as a formula. After that, hardness propagates: to show $B$ is NP-hard, reduce a *known* NP-hard problem to $B$. Karp's 1972 paper did this for 21 problems at once, including clique, vertex cover, Hamiltonian cycle and knapsack.

:::pitfall Reduce in the right direction
To prove your new problem $B$ is hard, reduce the known hard problem *to* $B$: $\text{SAT}\le_pB$. Reducing $B$ to SAT only shows that $B$ is no harder than SAT, which is true of every problem in NP. This is the most common mistake students make, and it is worth saying aloud each time: "if I could solve $B$ quickly, I could solve SAT quickly".
:::

:::example Independent set and vertex cover
In a graph $G = (V, E)$, an **independent set** is a set of vertices with no edge between any two of them, and a **vertex cover** is a set of vertices touching every edge. Claim: $S$ is independent if and only if $V\setminus S$ is a vertex cover. If $S$ is independent, every edge has at most one endpoint in $S$, so at least one endpoint in $V\setminus S$. Conversely, if $V\setminus S$ covers every edge, no edge has both endpoints in $S$. So $G$ has an independent set of size $\ge k$ if and only if it has a vertex cover of size $\le|V| - k$, and the map $(G, k)\mapsto(G, |V| - k)$ is a reduction in both directions. Independent set is NP-complete (by a reduction from 3-SAT: one triangle of vertices per clause, with an edge between every pair of contradictory literals), so vertex cover is too.
:::

## Hardness in AI

A large part of AI consists of problems that are NP-hard or worse in general:

- **Training even a tiny network.** Blum and Rivest (1992) proved that deciding whether a 3-node network of threshold units can fit a given training set exactly is NP-complete.
- **Sparse regression.** Finding the sparsest $w$ with $Xw = y$ (minimising $\|w\|_0$) is NP-hard (Natarajan, 1995). The lasso in DE 202 is the convex relaxation that replaces $\|w\|_0$ with $\|w\|_1$, and compressed sensing explains when the relaxation is exact.
- **Probabilistic inference.** Exact inference in general Bayesian networks is NP-hard (Cooper, 1990), which is why the probabilistic reasoning course spends so long on approximate inference.
- **Optimal decision trees** are NP-complete to learn (Hyafil and Rivest, 1976), so CART and its descendants grow trees greedily.
- **Classical planning** in the STRIPS formalism is PSPACE-complete (Bylander, 1994), a class believed to be harder still than NP.

And yet gradient descent trains networks with billions of parameters, and SAT solvers routinely handle industrial instances with millions of variables. The resolution is that NP-hardness is a statement about the **worst case**. The instances that arise in practice have structure the worst case lacks, and heuristics exploit it. Understanding hardness tells you not to expect a guarantee, and to look for structure, relaxations or approximations instead.

## Solving SAT in practice: DPLL

A formula in **conjunctive normal form** (CNF) is an AND of clauses, each an OR of literals (variables or their negations). The **DPLL** algorithm (Davis, Putnam, Logemann and Loveland, 1962) is backtracking search with inference:

1. **Unit propagation.** If a clause has a single literal left, that literal must be true. Set it, delete every clause it satisfies, and delete its negation from every other clause. Repeat until no unit clauses remain. If a clause becomes empty, this branch is a contradiction.
2. **Branching.** Pick an unassigned literal, try it true, and recurse. If that fails, try it false.
3. If no clauses remain, the formula is satisfied.

Modern **CDCL** solvers add *clause learning*: when a branch fails, they analyse why, record a new clause that rules out that reason, and jump back several levels at once. With good branching heuristics and restarts, they are one of the great engineering successes of computer science, used to verify hardware, check software and solve scheduling problems.

:::check On random 3-SAT, why are instances near 4.27 clauses per variable the hardest?
With few clauses, almost every instance is satisfiable and easy to satisfy; with many, almost every instance is unsatisfiable and contradictions appear quickly. Near a ratio of about 4.27 the probability of satisfiability drops sharply from 1 to 0 (a *phase transition*, studied with tools from statistical physics), and instances there are balanced on the edge, so solvers must search the most.
:::

## When exact is hopeless: approximation algorithms

For an NP-hard optimisation problem you can still ask for a polynomial-time algorithm with a **guaranteed approximation ratio**.

**Greedy set cover.** Given a universe $U$ of $n$ elements and a family of sets covering it, choose as few sets as possible whose union is $U$. Greedy repeatedly picks the set covering the most still-uncovered elements. Its approximation ratio is $H(d) = 1 + \frac12 + \cdots + \frac1d\le1 + \ln d$, where $d$ is the size of the largest set.

*Proof idea (charging).* When greedy picks a set covering $c$ new elements, charge each of them $1/c$; the total charge equals the number of sets greedy picks. Take any set $S$ in the optimal cover and list its elements in the order greedy covers them. When the $i$-th from last is covered, at least $i$ elements of $S$ are still uncovered, and greedy could have picked $S$, so it covered at least $i$ new elements and the charge is at most $1/i$. So the elements of $S$ are charged at most $H(|S|)\le H(d)$ in total, and summing over the optimal sets gives $\text{greedy}\le H(d)\cdot\text{OPT}$.

Remarkably, this is essentially the best possible: Dinur and Steurer (2014) proved that approximating set cover within $(1 - \varepsilon)\ln n$ is NP-hard. Other problems behave differently: vertex cover has a simple 2-approximation (take both endpoints of every edge in a maximal matching), and knapsack has a *fully polynomial approximation scheme* that gets within any factor $1 + \varepsilon$.

:::check Greedy set cover returns 15 sets on an instance whose largest set has 6 elements. What is the smallest OPT could be?
$\text{greedy}\le H(6)\,\text{OPT}$ with $H(6) = 2.45$, so $\text{OPT}\ge15/2.45\approx6.1$, meaning at least 7 sets.
:::

Feature selection, choosing a diverse subset of training examples, and placing sensors all have this covering structure. The greedy algorithm and its guarantee (which extends to maximising any *submodular* function, with ratio $1 - 1/e$) are among the most reused results in applied machine learning.

## In the lab

You will write a DPLL solver with unit propagation (it must solve a planted 60-variable instance, for which brute force over $2^{60}$ assignments is not an option, and prove that five pigeons do not fit in four holes) and greedy set cover, which the tests check against the $H(d)$ bound using brute-force optima.
`,
read:[
{min:360,t:"Cormen et al., Introduction to Algorithms, 4th ed., ch. 34 (NP-completeness) and sections 35.1 and 35.3 (vertex cover, set cover)",u:"https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/",req:true},
{min:240,t:"Jeff Erickson, Algorithms, ch. 12 (NP-hardness)",u:"https://jeffe.cs.illinois.edu/teaching/algorithms/",req:true,note:"An unusually clear account of reductions, with many worked gadgets."},
{min:300,t:"Sipser, Introduction to the Theory of Computation, 3rd ed., ch. 7 (time complexity)",u:"https://math.mit.edu/~sipser/book.html",req:false},
{min:120,t:"Karp, Reducibility Among Combinatorial Problems (1972)",u:"https://doi.org/10.1007/978-1-4684-2001-2_9",req:false,note:"The paper that showed NP-completeness is everywhere."},
{min:60,t:"Blum and Rivest, Training a 3-Node Neural Network is NP-Complete (1992)",u:"https://doi.org/10.1016/S0893-6080(05)80010-3",req:false}],
ex:[
{t:"mc",q:md`You want to prove that a new problem $B$ is NP-hard. Which reduction do you exhibit?`,o:[md`A polynomial-time reduction from a known NP-hard problem (such as 3-SAT) to $B$`,md`A polynomial-time reduction from $B$ to 3-SAT`,md`An exponential-time algorithm for $B$`,md`A proof that $B$ is in NP`],a:0,why:md`$\text{3-SAT}\le_pB$ means a fast algorithm for $B$ would solve 3-SAT fast, so $B$ is at least as hard. Reducing $B$ to 3-SAT shows only that $B$ is no harder than 3-SAT.`},
{t:"num",q:md`Greedy set cover is run on an instance whose largest set has 4 elements. What is its guaranteed approximation ratio $H(4)$? (3 decimal places)`,a:2.08333,tol:1e-3,why:md`$H(4) = 1 + \tfrac12 + \tfrac13 + \tfrac14 = \tfrac{25}{12}\approx2.083$.`},
{t:"multi",q:md`Which decision problems are NP-complete? Select all that apply.`,o:["SAT","Vertex cover (is there a cover of size at most k?)","Shortest path (is there a path of length at most k?)","2-SAT","Knapsack (is there a subset of value at least V and weight at most W?)"],a:[0,1,4],why:md`Shortest path is solvable by Dijkstra or Bellman–Ford, and 2-SAT in linear time via strongly connected components, so both are in P.`},
{t:"mc",q:md`What did Blum and Rivest (1992) prove?`,o:["Deciding whether a 3-node network of threshold units can fit a given training set is NP-complete","Gradient descent cannot train neural networks","Neural networks with 3 nodes are universal approximators","Training any neural network is undecidable"],a:0,why:md`It is a worst-case hardness result for exact fitting. It says nothing about the typical instances that gradient methods handle well in practice.`},
{t:"num",q:md`A graph has 10 vertices and its largest independent set has 4 vertices. What is the size of its smallest vertex cover?`,a:6,tol:0,why:md`$S$ is independent if and only if $V\setminus S$ is a vertex cover, so the minimum cover has size $10 - 4 = 6$.`},
{t:"proof",q:md`Prove that in any graph $G = (V, E)$, a set $S\subseteq V$ is independent if and only if $V\setminus S$ is a vertex cover. Conclude that Independent Set $\le_p$ Vertex Cover.`,sol:md`(⇒) Let $S$ be independent and $\{u, v\}\in E$. Not both $u$ and $v$ lie in $S$, so at least one lies in $V\setminus S$: every edge is covered.

(⇐) Let $V\setminus S$ be a vertex cover and suppose $u, v\in S$ with $\{u, v\}\in E$. Then neither endpoint is in $V\setminus S$, so the edge is uncovered, a contradiction. Hence $S$ is independent.

Reduction: map an instance $(G, k)$ of Independent Set ("is there an independent set of size at least $k$?") to $(G, |V| - k)$ of Vertex Cover ("is there a cover of size at most $|V| - k$?"). This is computable in polynomial time. If $S$ is independent with $|S|\ge k$, then $V\setminus S$ is a cover of size at most $|V| - k$. Conversely, if $C$ is a cover with $|C|\le|V| - k$, then $V\setminus C$ is independent with size at least $k$. So the answers agree. ∎`}
],
lab:{title:"Lab: a DPLL SAT solver and greedy set cover",pkgs:[],
prompt:md`1. \`dpll(clauses, n)\`: clauses use the DIMACS convention: a list of lists of nonzero integers, where \`3\` means $x_3$ and \`-3\` means $\neg x_3$, over variables \`1..n\`. Return a satisfying assignment as a dict \`{var: bool}\` covering **every** variable \`1..n\`, or \`None\` if the formula is unsatisfiable. Implement unit propagation and branching; write any helpers you like. The tests include a planted 60-variable instance and the pigeonhole formula for 5 pigeons in 4 holes.
2. \`greedy_set_cover(universe, sets)\`: \`sets\` is a list of Python sets. Return the list of chosen indices in the order greedy picks them, always taking the set that covers the most uncovered elements (ties to the lowest index), or \`None\` if the sets cannot cover the universe.`,
starter:md`def dpll(clauses, n):
    pass

def greedy_set_cover(universe, sets):
    pass
`,
tests:md`import random, itertools, time
rng = random.Random(5)
def sat(clauses, a):
    return all(any(a[abs(l)] == (l > 0) for l in c) for c in clauses)
def brute(clauses, n):
    for bits in itertools.product([False, True], repeat=n):
        a = {i + 1: bits[i] for i in range(n)}
        if sat(clauses, a):
            return True
    return False
assert dpll([[1], [-1]], 1) is None
a = dpll([[1, 2], [-1], [2, 3]], 3)
assert a is not None and sat([[1, 2], [-1], [2, 3]], a) and set(a) == {1, 2, 3}, "return a full assignment over variables 1..n"
for _ in range(60):
    n = rng.randint(3, 10)
    m = rng.randint(1, int(5 * n))
    cl = [[rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), 3)] for _ in range(m)]
    a = dpll(cl, n)
    if a is None:
        assert not brute(cl, n), "dpll said UNSAT but a satisfying assignment exists"
    else:
        assert sat(cl, a), "the returned assignment does not satisfy every clause"
n = 60
planted = {v: rng.random() < 0.5 for v in range(1, n + 1)}
cl = []
while len(cl) < 220:
    c = [rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), 3)]
    if sat([c], planted):
        cl.append(c)
t = time.time()
a = dpll(cl, n)
assert a is not None and sat(cl, a), "a planted 60-variable instance is satisfiable"
assert time.time() - t < 20, "too slow: you need unit propagation (2^60 assignments is not an option)"
# pigeonhole: 5 pigeons, 4 holes, unsatisfiable; variable p*4 + h + 1 means pigeon p sits in hole h
P, H = 5, 4
var = lambda p, h: p * H + h + 1
php = [[var(p, h) for h in range(H)] for p in range(P)]
php += [[-var(p, h), -var(q, h)] for h in range(H) for p in range(P) for q in range(p + 1, P)]
assert dpll(php, P * H) is None, "five pigeons do not fit in four holes"
U = set(range(1, 11))
S = [set(range(1, 6)), set(range(6, 11)), {1, 2, 3, 6, 7, 8}, {4, 9}, {5, 10}]
ch = greedy_set_cover(U, S)
assert ch is not None and set().union(*[S[i] for i in ch]) == U
assert ch[0] == 2, "greedy must start with the set covering the most uncovered elements"
assert greedy_set_cover({1, 2, 3}, [{1}, {2}]) is None, "return None when the sets cannot cover the universe"
for _ in range(30):
    U = set(range(rng.randint(3, 12)))
    S = [set(rng.sample(sorted(U), rng.randint(1, len(U)))) for _ in range(rng.randint(2, 7))]
    if set().union(*S) != U:
        continue
    ch = greedy_set_cover(U, S)
    assert set().union(*[S[i] for i in ch]) == U
    opt = next(k for k in range(1, len(S) + 1) if any(set().union(*c) == U for c in itertools.combinations(S, k)))
    d = max(len(s) for s in S)
    Hd = sum(1 / i for i in range(1, d + 1))
    assert len(ch) <= Hd * opt + 1e-9, "greedy broke the H(d) approximation bound, so it is not greedy"
print("all good")
`,
solution:md`def simplify(clauses, lit):
    out = []
    for c in clauses:
        if lit in c:
            continue
        nc = [l for l in c if l != -lit]
        if not nc:
            return None
        out.append(nc)
    return out

def dpll(clauses, n):
    def solve(cls, assign):
        while True:
            unit = next((c[0] for c in cls if len(c) == 1), None)
            if unit is None:
                break
            assign = {**assign, abs(unit): unit > 0}
            cls = simplify(cls, unit)
            if cls is None:
                return None
        if not cls:
            return assign
        lit = cls[0][0]
        for choice in (lit, -lit):
            nc = simplify(cls, choice)
            if nc is not None:
                res = solve(nc, {**assign, abs(choice): choice > 0})
                if res is not None:
                    return res
        return None
    res = solve([list(c) for c in clauses], {})
    if res is None:
        return None
    return {v: res.get(v, False) for v in range(1, n + 1)}

def greedy_set_cover(universe, sets):
    left = set(universe)
    chosen = []
    while left:
        i = max(range(len(sets)), key=lambda j: len(left & sets[j]))
        if not left & sets[i]:
            return None
        chosen.append(i)
        left -= sets[i]
    return chosen
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"mc",q:md`Solve $T(n) = 8T(n/2) + n^2$.`,o:[md`$\Theta(n^3)$`,md`$\Theta(n^2\log n)$`,md`$\Theta(n^2)$`,md`$\Theta(n^{8})$`],a:0,why:md`$n^{\log_2 8} = n^3$ polynomially dominates $n^2$, so the leaves dominate (case 1).`},
{t:"num",q:md`How many inversions does 4, 3, 2, 1, 5 contain?`,a:6,tol:0,why:md`The first four elements are fully reversed, giving $\binom42 = 6$ inversions, and 5 is larger than everything before it.`},
{t:"num",q:md`In a $3\times3$ grid graph (each cell joined to its horizontal and vertical neighbours), how many vertices are at BFS distance exactly 2 from a corner?`,a:3,tol:0,why:md`From $(0,0)$: $(2,0)$, $(1,1)$ and $(0,2)$.`},
{t:"num",q:md`What is the edit distance (unit costs) between *flaw* and *lawn*?`,a:2,tol:0,why:md`Delete f and insert n at the end. One edit cannot work, because the strings differ in four aligned positions and have equal length.`},
{t:"num",q:md`A Bloom filter has 8 bits per item and 6 hash functions. What is its false-positive rate, to 4 decimal places?`,a:0.021577,tol:2e-4,why:md`$(1 - e^{-6/8})^6 = (1 - e^{-0.75})^6\approx0.5276^6\approx0.0216$.`},
{t:"mc",q:md`Which statement is correct?`,o:["If any NP-complete problem has a polynomial-time algorithm, then P = NP","NP is the set of problems that cannot be solved in polynomial time","Every NP-hard problem is in NP","It has been proved that P ≠ NP"],a:0,why:md`Every problem in NP reduces to any NP-complete problem, so a polynomial algorithm for one gives one for all. The halting problem is NP-hard but not in NP, and P versus NP is open.`},
{t:"num",q:md`For LSH with $b = 16$ bands of $r = 4$ rows, compute the approximate threshold $(1/b)^{1/r}$.`,a:0.5,tol:1e-6,why:md`$(1/16)^{1/4} = 1/2$.`},
{t:"proof",q:md`Let $G$ be a directed graph with non-negative edge weights. Prove that when Dijkstra's algorithm extracts a vertex $u$ from the priority queue, its tentative distance $d(u)$ equals the true shortest distance $\delta(s, u)$.`,sol:md`Throughout, $d(v)\ge\delta(s, v)$ for every $v$, because every tentative distance is the length of some actual path. Suppose for contradiction that $u$ is the first vertex extracted with $d(u) > \delta(s, u)$. Clearly $u\ne s$, since $d(s) = 0 = \delta(s, s)$. Let $P$ be a shortest path from $s$ to $u$. When $u$ is extracted, $s$ is finished and $u$ is not, so $P$ has a first edge $x\to y$ with $x$ finished and $y$ not.

Since $x$ was extracted before $u$, by minimality of $u$ we have $d(x) = \delta(s, x)$, and when $x$ was extracted it relaxed $x\to y$, so $d(y)\le\delta(s, x) + w(x, y) = \delta(s, y)$, the last step because $P$'s prefix to $y$ is a shortest path. Hence $d(y) = \delta(s, y)$.

Weights are non-negative, so the rest of $P$ from $y$ to $u$ has non-negative length and $\delta(s, y)\le\delta(s, u)$. Therefore
$$d(y) = \delta(s, y)\le\delta(s, u) < d(u).$$
But the algorithm extracts the unfinished vertex with the smallest tentative distance, and $y$ is unfinished with $d(y) < d(u)$, so it would have extracted $y$ before $u$. (If $y = u$, then $d(u) = \delta(s, u)$ directly.) This contradiction proves the claim. ∎`}
]},
project:{hours:12,title:"Deduplicate a pretraining corpus",
brief:md`Build the near-duplicate detection stage of a real pretraining data pipeline, measure it honestly, and show what deduplication does to a model.

**Data.** At least 200,000 documents of web or encyclopaedic text, for example a slice of a public pretraining dataset (C4, FineWeb or Wikipedia dumps), or a code corpus.

**Requirements**

1. **Exact duplicates.** Remove exact duplicates (after whitespace normalisation) with a Bloom filter sized for a 0.1% false-positive rate. Report the memory used, and compare the measured false-positive rate with the formula from module 4.
2. **Near duplicates.** Shingle each document into word 5-grams, hash the shingles with a strong hash, compute MinHash signatures (128 to 256 functions), and use LSH banding to find candidate pairs. Choose $b$ and $r$ for a threshold near Jaccard 0.8, and justify the choice with the S-curve.
3. **Measure it.** Sample at least 500 candidate pairs and 500 random non-candidate pairs, compute their exact Jaccard similarity, and report precision and recall at the 0.8 threshold with confidence intervals (DE 201). Plot the empirical candidate probability against true similarity on top of the theoretical S-curve.
4. **Cluster.** Treat candidate pairs above the threshold as edges and keep one document per connected component (BFS or union–find, module 2). Report the size distribution of the clusters and show the three largest.
5. **Scale.** Report wall-clock time and peak memory for each stage, and the asymptotic cost of each in terms of the number of documents and their length.
6. **Effect on a model (optional but recommended).** Train two small bigram or character-level models (or a tiny transformer if you have the compute) on the corpus before and after deduplication, and compare held-out perplexity and the rate at which they reproduce training passages verbatim.

**Write-up (three pages):** the pipeline, the parameter choices with their justification, the measured precision and recall, what kinds of near duplicate you found (boilerplate, mirrors, templated pages), and what you would change at a hundred times the scale.`,
rubric:["Bloom filter sized from the formula, with the measured false-positive rate compared to theory","MinHash and LSH implemented with b and r justified by the S-curve","Precision and recall measured against exact Jaccard, with intervals","Near-duplicate clusters found with a graph algorithm","Running time and memory reported for every stage, with asymptotic costs","Clear discussion of what was found and how it would scale"]}
});
