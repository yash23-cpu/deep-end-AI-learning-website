## Constraint satisfaction problems

Search in modules 1 and 2 treats states as black boxes. A **constraint satisfaction problem** (CSP) opens the box: a state is an assignment of values to **variables** $X_1, \ldots, X_n$, each with a **domain** $D_i$, and the goal is an assignment satisfying a set of **constraints**, each restricting the values of some subset of the variables. Map colouring, Sudoku, $n$-queens, timetabling, register allocation, circuit layout and configuration problems are all CSPs. Because the structure is explicit, general-purpose algorithms can exploit it in ways no black-box search can, and CSP solvers routinely handle problems with thousands of variables.

A **binary CSP** has constraints only between pairs of variables, and can be drawn as a **constraint graph** with an edge between constrained variables. Sudoku is a binary CSP with 81 variables, domains $\{1, \ldots, 9\}$, and an $\ne$ constraint between every pair of cells sharing a row, column or box: each cell has 20 neighbours.

## Backtracking search

The basic algorithm assigns variables one at a time and backtracks as soon as a constraint is violated. Two observations make it far better than generic search: assignments **commute** (the order of assignment doesn't change the result, so only one variable needs to be branched on at each level), and violations can be detected **early**, on partial assignments. Three families of heuristic then make it practical.

**Variable ordering: minimum remaining values (MRV).** Choose the variable with the fewest legal values left. It is the "fail-first" principle: if a variable is going to cause a failure, find out now, before building a large subtree above it. Break ties by the **degree heuristic** (the variable involved in the most constraints with unassigned variables).

**Value ordering: least constraining value.** Try first the value that rules out the fewest choices for neighbouring variables. This is "succeed-first": we need only one solution, so try the values most likely to lead to one.

**Inference: propagate constraints.** After each assignment, prune the neighbours' domains. **Forward checking** removes values inconsistent with the new assignment from the domains of directly constrained variables. **Maintaining arc consistency** (MAC) goes further, as follows.

## Arc consistency and AC-3

An arc $X\to Y$ is **arc consistent** if for every value $x$ in $D_X$ there is some value $y$ in $D_Y$ satisfying the constraint between them. **AC-3** (Mackworth, 1977) makes every arc consistent:

1. Put every arc in a queue.
2. Pop an arc $X\to Y$ and delete from $D_X$ every value with no support in $D_Y$.
3. If anything was deleted, push every arc $Z\to X$ for neighbours $Z\ne Y$, since their support may have vanished. If $D_X$ becomes empty, the CSP has no solution.

For $n$ variables with domains of size $d$ and $c$ binary constraints, AC-3 runs in $O(cd^3)$: each arc is re-added at most $d$ times (once per deletion from its head) and each check costs $O(d^2)$.

:::example Arc consistency solves easy Sudoku
In a Sudoku cell whose row, column and box already contain eight distinct digits, arc consistency removes those eight values, leaving one, and that deletion propagates to the cell's 20 neighbours, and so on. Puzzles rated "easy" in newspapers are typically solved by AC-3 alone, without a single guess. "Hard" puzzles need search, but with MRV and MAC the search is tiny: the lab's hard puzzle needs only about a hundred assignments, out of a naive space of $9^{64}$.
:::

Arc consistency is not enough to guarantee a solution exists: three variables with domains $\{1, 2\}$ and pairwise $\ne$ constraints are arc consistent, yet have no solution. Stronger consistencies (path consistency, $k$-consistency) catch more, at higher cost. The engineering art is choosing how much inference to do at each node of the search.

:::check Why does MRV pick a variable with one remaining value immediately?
Its value is forced, so assigning it costs no branching, and propagating it may shrink other domains. If a domain has zero values, MRV picks it at once and fails immediately, pruning the whole subtree. Both are the fail-first principle at work.
:::

## Structure

The constraint graph's shape determines how hard a CSP is. **Tree-structured CSPs** can be solved in $O(nd^2)$ time: order the variables so each has one parent, make every arc from parent to child consistent working from the leaves up, then assign values from the root down without ever backtracking. Nearly-tree-structured problems can be reduced to trees, either by fixing a small **cycle cutset** of variables (try each of their joint assignments, and solve the remaining tree) or by **tree decomposition**. The complexity is exponential only in the graph's *treewidth*. This same idea, exploiting graph structure to make inference tractable, is the central theme of the probabilistic reasoning course, where variable elimination and junction trees play the role of these algorithms.

## Local search for CSPs

**Min-conflicts** (Minton et al., 1992) starts from a complete, typically inconsistent assignment and repeatedly picks a conflicted variable and gives it the value that minimises the number of violated constraints, breaking ties randomly. On $n$-queens it is astonishing: from a greedy initial assignment it solves a million queens in an average of about 50 steps, apparently independent of $n$, because solutions are densely distributed throughout the space. Min-conflicts was used to schedule observations for the Hubble Space Telescope, cutting the time to schedule a week from three weeks of computation to about ten minutes.

:::pitfall Local search cannot prove there is no solution
Min-conflicts and simulated annealing either find a solution or give up. When a problem might be unsatisfiable, only a systematic method (backtracking, or a SAT solver from DE 203 after encoding the CSP as clauses) can report "no solution" with certainty.
:::

CSPs, SAT and integer programming are close relatives, and real systems pick whichever solver suits the structure. Constraint programming toolkits like OR-Tools CP-SAT combine propagation, clause learning and linear relaxations, and they now handle industrial scheduling problems that once required bespoke code.

## In the lab

You will implement AC-3 and backtracking search with MRV and arc-consistency maintenance for any binary CSP, then encode Sudoku and $n$-queens. The tests solve an easy Sudoku by propagation alone and a hard one with a small search, detect an unsolvable puzzle, and run min-conflicts on 100 queens.
