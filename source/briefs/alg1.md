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
