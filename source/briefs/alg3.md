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
