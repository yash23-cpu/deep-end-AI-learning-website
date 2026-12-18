## Asymptotic notation, properly

We measure an algorithm's cost by how it grows with the input size $n$, ignoring constant factors that depend on the machine. For functions $f, g : \mathbb N \to \mathbb R_{\ge 0}$:

- $f = O(g)$ if there exist $c > 0$ and $n_0$ with $f(n) \le c\,g(n)$ for all $n \ge n_0$ (an upper bound).
- $f = \Omega(g)$ if $g = O(f)$ (a lower bound).
- $f = \Theta(g)$ if both hold (a tight bound).
- $f = o(g)$ if $f(n)/g(n) \to 0$ (strictly smaller growth).

$O$ is only an upper bound: $5n = O(n\log n)$ is true, just not tight. Constants and lower-order terms vanish: $3n^2 + 100n\log n = \Theta(n^2)$.

:::example Proving a bound from the definition
Claim: $3n^2 + 100 n \log_2 n = O(n^2)$. For $n \ge 1$ we have $\log_2 n \le n$, so $100 n\log_2 n \le 100 n^2$, and the whole expression is at most $103 n^2$. Take $c = 103$ and $n_0 = 1$. The constant is ugly, and that's fine: the definition only asks that *some* constant exists. To show it is *not* $O(n)$, suppose $3n^2 \le c\,n$ for all large $n$. Then $n \le c/3$ for all large $n$, which is false.
:::

Useful facts: every polynomial is $o$ of every exponential ($n^{100} = o(1.01^n)$), and every power of $\log n$ is $o$ of every positive power of $n$ ($(\log n)^{10} = o(n^{0.01})$). Logarithms to different bases differ by a constant factor, which is why we write $O(\log n)$ without a base.

:::pitfall Asymptotics hide constants
An $O(n)$ algorithm with constant $10^4$ loses to an $O(n^2)$ algorithm with constant 1 for every $n < 10^4$. That's why real sorting routines switch to insertion sort for small arrays, and why a vectorised $O(n^2)$ NumPy computation often beats a pure-Python $O(n\log n)$ loop at realistic sizes. Asymptotics tell you what happens as $n$ grows. Profiling tells you what happens at your $n$.
:::

## What Python's containers cost

| Operation | `list` (dynamic array) | `dict` / `set` (hash table) |
|---|---|---|
| index / lookup by key | $O(1)$ | $O(1)$ average |
| `x in c` | $O(n)$ | $O(1)$ average |
| append / insert key | $O(1)$ amortised | $O(1)$ amortised |
| insert or delete at front | $O(n)$ | n/a |
| sort | $O(n\log n)$ | n/a |

Use `collections.deque` when you need $O(1)$ operations at both ends, for example a breadth-first search queue. `heapq` gives $O(\log n)$ push and pop-min on a list.

### Amortised analysis of a growing array

A **list** is a contiguous array of references with spare capacity. When it is full, Python allocates a bigger block and copies every element. A single append can therefore cost $\Theta(n)$, yet appending $n$ items costs $\Theta(n)$ in total.

**Aggregate argument.** Suppose capacity starts at 1 and doubles when full. Appending $n$ items triggers copies of size $1, 2, 4, \ldots, 2^{\lfloor\log_2(n-1)\rfloor}$, which sum to less than $2n$. The writes cost $n$, so the total is less than $3n$, and the **amortised cost** per append is below 3, which is $O(1)$.

**Why the growth must be geometric.** If capacity grew by a constant $k$ each time, there would be about $n/k$ resizes copying $k, 2k, 3k, \ldots$ elements, for a total of about $n^2/(2k)$: quadratic. Any growth factor $r > 1$ gives $O(1)$ amortised cost, with total copying about $n/(r-1)$. CPython uses $r \approx 1.125$ to waste less memory, at the price of more frequent copies.

:::check Starting from capacity 1 with doubling, how many element copies does appending 17 items cause?
Resizes happen when appending the 2nd, 3rd, 5th, 9th and 17th items, copying $1 + 2 + 4 + 8 + 16 = 31$ elements. That's under $2 \times 17 = 34$, as the bound promises.
:::

### Hash tables

A **dict** maps each key through a hash function to a slot in an array. If the hash spreads keys uniformly and the table keeps its **load factor** $\alpha = n/m$ (items per slot) below a constant by resizing geometrically, then an unsuccessful lookup probes $O(1/(1-\alpha))$ slots on average under open addressing, which is $O(1)$. The worst case is $O(n)$ when many keys collide, and this has been exploited in denial-of-service attacks, which is why Python randomises string hashing per process.

Keys must be **hashable**: their hash must never change, and equal keys must have equal hashes. That's why mutable lists can't be keys. If you mutated a list after inserting it, its hash would change and the dict could never find it again. Tuples of hashables, strings, numbers and `frozenset`s are fine. Since Python 3.7, dicts preserve insertion order.

## Lower bounds: what no algorithm can beat

Upper bounds come from algorithms. Lower bounds come from arguments about *every possible* algorithm.

**Theorem.** Any comparison-based sorting algorithm makes $\Omega(n\log n)$ comparisons in the worst case.

*Proof.* Model the algorithm on inputs of size $n$ as a binary **decision tree**. Each internal node is a comparison $a_i < a_j$, its two children are the two outcomes, and each leaf is the permutation the algorithm outputs. To sort correctly, it must reach a different leaf for each of the $n!$ orderings of distinct inputs, so the tree has at least $n!$ leaves. A binary tree of height $h$ has at most $2^h$ leaves, so $h \ge \log_2 n!$. Finally, $n! \ge (n/2)^{n/2}$, because the largest $n/2$ factors are each at least $n/2$. So $\log_2 n! \ge \tfrac n2 \log_2 \tfrac n2 = \Omega(n\log n)$. $\blacksquare$

Stirling's formula sharpens this to $\log_2 n! = n\log_2 n - n\log_2 e + O(\log n)$. Merge sort and Python's Timsort meet the bound. Counting sort and radix sort beat it only by *not comparing*: they exploit integer keys from a known range.

:::check What does the decision-tree argument say about finding the maximum of $n$ numbers? Is the bound tight?
There are only $n$ possible answers, so the bound is $\log_2 n$, which is weak. A different argument does better: every element except the maximum must lose at least one comparison, and each comparison has one loser, so $n-1$ comparisons are necessary. A linear scan uses exactly $n-1$, so that bound is tight.
:::

## The ML lens: counting is modelling

The simplest language model predicts the next character from the current one. Given a text $x_1 x_2 \ldots x_n$, the **maximum-likelihood estimate** of a bigram model is
$$\hat P(b \mid a) = \frac{\operatorname{count}(ab)}{\sum_{b'} \operatorname{count}(ab')}.$$
Why is counting the MLE? The log-likelihood of the text is $\sum_{a,b}\operatorname{count}(ab)\log P(b\mid a)$. For each context $a$ separately, maximise $\sum_b c_b \log p_b$ subject to $\sum_b p_b = 1$. A Lagrange multiplier gives $c_b/p_b = \lambda$, so $p_b \propto c_b$: normalised counts.

A dict of dicts, or a `collections.Counter` per context, builds this table in one $O(n)$ pass. The data structure question here is the same one modern systems face. A dense $V \times V$ array costs $V^2$ memory, which is fine for 100 characters (10,000 cells) and hopeless for a 100,000-token vocabulary ($10^{10}$ cells). A sparse hash map stores only the pairs that actually occur.

The model is judged by **perplexity**, $\exp\!\big(-\tfrac1N\sum_i \log \hat P(x_i \mid x_{i-1})\big)$, which is the effective number of equally likely choices it is torn between at each step. MLE assigns probability zero to unseen pairs, so one unseen bigram in the test text makes perplexity infinite. **Add-$k$ smoothing**, $\hat P(b\mid a) = (\operatorname{count}(ab) + k)/(\operatorname{count}(a\cdot) + kV)$, fixes that, and choosing $k$ on held-out data is your first encounter with tuning a hyperparameter.
