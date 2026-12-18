## Agents and search problems

Classical AI frames intelligence as **rational agency**: an agent perceives its environment and chooses actions that maximise its expected performance. The first and most general tool such an agent has is **search**: when you can describe the world precisely, you can find a good plan by systematically exploring what your actions would do. Search sits underneath route planners, puzzle solvers, theorem provers, game engines, compilers, and the tree search that modern reasoning models perform over chains of thought.

A **search problem** consists of a set of states, an initial state, a set of actions with a transition model giving the result of each action, a goal test, and a non-negative action cost. A **solution** is a sequence of actions from the initial state to a goal, and an **optimal** solution has minimum total cost. The states and transitions form a graph, usually far too large to write down: the 8-puzzle has $9!/2 = 181{,}440$ reachable states, the 15-puzzle about $10^{13}$, a Rubik's cube about $4.3\times10^{19}$. Search algorithms generate this graph lazily, as they explore it.

## Uninformed search

Search algorithms keep a **frontier** of generated but unexpanded nodes, and repeatedly pick one to expand. What distinguishes them is the order.

| Algorithm | Frontier | Complete? | Optimal? | Time | Space |
|---|---|---|---|---|---|
| Breadth-first | FIFO queue | yes | for unit costs | $O(b^d)$ | $O(b^d)$ |
| Uniform-cost | priority on path cost $g$ | yes (costs $\ge\varepsilon > 0$) | yes | $O(b^{1 + C^\ast/\varepsilon})$ | same |
| Depth-first | LIFO stack | no (infinite paths) | no | $O(b^m)$ | $O(bm)$ |
| Iterative deepening | repeated depth-limited DFS | yes | for unit costs | $O(b^d)$ | $O(bd)$ |

Here $b$ is the branching factor, $d$ the depth of the shallowest goal, $m$ the maximum depth and $C^\ast$ the optimal cost. **Memory**, not time, is usually what kills breadth-first search: at $b = 10$ and $d = 12$ it needs to store $10^{12}$ nodes. Iterative deepening repeats work at shallow depths, but because the deepest level dominates, the overhead is only a factor of about $b/(b - 1)$, and it uses linear memory. It is the default uninformed method when the search space is large.

Uniform-cost search is Dijkstra's algorithm (DE 203) run on an implicit graph and stopped at the first goal *popped* from the frontier (not the first goal generated, which might be reached later by a cheaper path).

## Informed search and A\*

A **heuristic** $h(n)$ estimates the cost from node $n$ to the nearest goal. **A\*** (Hart, Nilsson and Raphael, 1968) expands nodes in order of
$$f(n) = g(n) + h(n),$$
the cost so far plus the estimated cost to go: an estimate of the cheapest solution through $n$.

A heuristic is **admissible** if it never overestimates: $h(n)\le h^\ast(n)$, the true cost to go. It is **consistent** (monotone) if $h(n)\le c(n, n') + h(n')$ for every action from $n$ to $n'$, a triangle inequality. Consistency implies admissibility (when $h$ is zero at goals).

**Theorem.** With a consistent heuristic, A\* graph search returns an optimal solution. *Proof sketch.* Consistency makes $f$ non-decreasing along any path, since $f(n') = g(n) + c + h(n')\ge g(n) + h(n) = f(n)$. So nodes are expanded in non-decreasing order of $f$, and the first time a node is expanded, it has been reached by an optimal path (any cheaper path would have a frontier node with smaller $f$, expanded first). When the goal is popped, $f = g$ is the optimal cost. ∎

With an admissible but inconsistent heuristic, A\* is still optimal if it is allowed to *reopen* nodes when it finds a cheaper path to them; the lab's implementation does this by keeping the best $g$ for every state.

:::example Heuristics for the 8-puzzle
Two admissible heuristics: $h_1$ counts misplaced tiles (each must move at least once), and $h_2$ sums the Manhattan distances of the tiles from their goal squares (each move moves one tile one square). Both are exact solution costs of **relaxed problems**: $h_1$ is the cost if a tile could jump anywhere, and $h_2$ the cost if tiles could slide through each other. Since $h_2(n)\ge h_1(n)$ for every $n$, we say $h_2$ **dominates** $h_1$, and A\* with $h_2$ never expands more nodes (ignoring ties). On typical instances of depth 20, $h_2$ expands a few hundred nodes where $h_1$ expands thousands and breadth-first search a large fraction of all 181,440 states.
:::

:::check Is $\max(h_1, h_2)$ admissible? Is $h_1 + h_2$?
The maximum of admissible heuristics is admissible (each is below $h^\ast$, so their maximum is too) and dominates both. The sum is not admissible in general: for a state one move from the goal, $h_1 = h_2 = 1$, but the sum is 2.
:::

**Where heuristics come from.** Relaxing the problem's constraints is the systematic method, and module 5 shows how planners compute such heuristics automatically from an action description. **Pattern databases** store exact costs of subproblems (for instance, placing tiles 1 to 4 while ignoring the rest), precomputed by backward search. They solved the 15-puzzle routinely and Rubik's cube optimally (Korf, 1997). In AlphaGo and its successors, the heuristic is a learned **value network**, and learned heuristics now guide search in theorem proving and program synthesis.

:::pitfall Greedy search is not A\*
**Greedy best-first search** expands by $h$ alone. It can be much faster but is neither optimal nor, in graph search without care, complete. Weighted A\* with $f = g + wh$ for $w > 1$ interpolates: it finds solutions faster, and the solution cost is at most $w$ times optimal. Know which one you are running, because the guarantee is the reason to use A\*.
:::

## Local search

When the path doesn't matter, only the final state (scheduling, layout, configuration), **local search** keeps a single current state and moves to neighbours. Hill climbing moves to the best neighbour and gets stuck in local optima and plateaux. **Simulated annealing** accepts a worse move with probability $e^{-\Delta/T}$ and lowers the temperature $T$ slowly; with a slow enough schedule it finds a global optimum with probability approaching one. Random restarts and **beam search** (DE 203) are other escapes. Gradient descent is local search in a continuous space, which is why the optimisation course's questions about local minima and saddle points are search questions in disguise.

:::check Iterative deepening on a tree with $b = 10$ and the goal at depth 5: about how many nodes are generated, compared with breadth-first search?
Breadth-first generates about $\sum_{i=1}^5 10^i\approx111{,}110$. Iterative deepening generates level $i$ a total of $6 - i$ times: $5\cdot10 + 4\cdot100 + 3\cdot1000 + 2\cdot10^4 + 10^5 = 123{,}450$, only about 11% more, while using memory proportional to the depth.
:::

## In the lab

You will implement A\* with path reconstruction for any search problem, then the 8-puzzle's successor function and both heuristics. The tests check optimality against breadth-first search, confirm that Manhattan distance expands fewer nodes, and solve one of the hardest 8-puzzle instances (31 moves).
