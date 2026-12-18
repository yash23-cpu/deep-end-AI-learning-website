DE.course({
id:"cai",code:"DE 301",zone:3,order:1,title:"Classical Artificial Intelligence",
tagline:"Search, games, constraint satisfaction, logic and planning: the ideas AI was built on, and the history of how the field got here.",
modeled:[["UC Berkeley CS188 Introduction to Artificial Intelligence","https://inst.eecs.berkeley.edu/~cs188/"],["MIT 6.034 Artificial Intelligence (Patrick Winston)","https://ocw.mit.edu/courses/6-034-artificial-intelligence-fall-2010/"]],
texts:[["Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed.","https://aima.cs.berkeley.edu/"]],
prereq:["alg","prob"],
intro:md`Before machine learning dominated the field, AI was the science of rational agents that search, reason and plan, and those ideas never went away. A* finds routes on every map. Alpha-beta and Monte Carlo tree search are inside every game engine, including AlphaGo. Constraint solvers schedule airlines and telescopes. SAT and theorem provers verify chips and mathematics. Planners are reappearing as the backbone of reliable language-model agents.

This course follows Berkeley's CS188 and Russell and Norvig's *Artificial Intelligence: A Modern Approach*. You will prove why A* is optimal, implement the game-tree algorithms behind Deep Blue and AlphaGo, solve CSPs with propagation and search, prove entailment by resolution, derive planning heuristics from an action language, and read the founding arguments about what intelligence is.

**Format.** Six modules. Five labs build working solvers that are tested against brute force; the sixth module is history and philosophy, with a proof about perceptrons.`,
modules:[
{id:"cai1",title:"Search: uninformed, heuristic and local",
brief:md`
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
`,
read:[
{min:300,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 3 (solving problems by searching)",u:"https://aima.cs.berkeley.edu/",req:true,note:"Read 3.5–3.6 on A* and heuristics twice. Do exercises 3.27 and 3.32 (or their equivalents in your edition)."},
{min:180,t:"UC Berkeley CS188, lectures on uninformed search, A* search and heuristics",u:"https://inst.eecs.berkeley.edu/~cs188/",req:true,note:"The Pacman projects are excellent extra practice."},
{min:60,t:"Hart, Nilsson and Raphael, A Formal Basis for the Heuristic Determination of Minimum Cost Paths (1968)",u:"https://doi.org/10.1109/TSSC.1968.300136",req:false,note:"The original A* paper."},
{min:60,t:"Korf, Depth-First Iterative-Deepening: An Optimal Admissible Tree Search (1985)",u:"https://doi.org/10.1016/0004-3702(85)90084-0",req:false}],
ex:[
{t:"num",q:md`How many states of the 8-puzzle are reachable from a given state?`,a:181440,tol:0,why:md`$9!/2 = 181{,}440$. Every move preserves a parity invariant, which splits the $9!$ arrangements into two halves that cannot reach each other.`},
{t:"mc",q:md`When should uniform-cost search stop?`,o:["When a goal node is removed from the frontier for expansion","When a goal node is first generated","When the frontier contains a goal","After a fixed number of expansions"],a:0,why:md`A goal can be generated first along an expensive path and later reached more cheaply. Only when it is popped, with the smallest path cost on the frontier, is its cost known to be optimal.`},
{t:"num",q:md`Iterative deepening on a tree with branching factor 10 finds a goal at depth 4. How many nodes does it generate in total, not counting the root?`,a:12340,tol:0,why:md`Level $i$ is generated $5 - i$ times: $4\cdot10 + 3\cdot100 + 2\cdot1000 + 1\cdot10^4 = 12{,}340$, against $11{,}110$ for breadth-first search.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The maximum of two admissible heuristics is admissible","A consistent heuristic that is zero at goals is admissible","The sum of two admissible heuristics is admissible","Greedy best-first search returns optimal solutions","A* with h = 0 everywhere behaves like uniform-cost search"],a:[0,1,4],why:md`The sum can overestimate (both heuristics equal 1 one move from the goal). Greedy search ignores the path cost, so it can return a longer solution.`},
{t:"num",q:md`With the goal (1, 2, 3, 4, 5, 6, 7, 8, blank) laid out row by row, what is the Manhattan-distance heuristic of the state (7, 2, 4, 5, blank, 6, 8, 3, 1)?`,a:14,tol:0,why:md`Summing each tile's row and column distance from its goal square: tile 1 is 4 away, 2 is 0, 3 is 3, 4 is 3, 5 is 1, 6 is 0, 7 is 2 and 8 is 1, a total of 14.`},
{t:"proof",q:md`A heuristic is consistent if $h(n)\le c(n, n') + h(n')$ for every action from $n$ to $n'$, and $h(g) = 0$ for every goal $g$. Prove that a consistent heuristic is admissible: $h(n)\le h^\ast(n)$, the cost of an optimal path from $n$ to a goal.`,sol:md`If no goal is reachable from $n$, then $h^\ast(n) = \infty$ and the claim holds. Otherwise, let $n = n_0, n_1, \ldots, n_k = g$ be an optimal path to a goal, with step costs $c_i = c(n_{i-1}, n_i)$, so $h^\ast(n) = \sum_ic_i$. We prove $h(n_i)\le\sum_{j>i}c_j$ by induction on $k - i$. For $i = k$, $h(n_k) = h(g) = 0$. For $i < k$, consistency and the induction hypothesis give
$$h(n_i)\le c_{i+1} + h(n_{i+1})\le c_{i+1} + \sum_{j>i+1}c_j = \sum_{j>i}c_j.$$
At $i = 0$ this is $h(n)\le h^\ast(n)$. ∎`}
],
lab:{title:"Lab: A* and the 8-puzzle",pkgs:[],
prompt:md`1. \`astar(start, is_goal, successors, h)\`: \`successors(s)\` returns a list of \`(next_state, cost)\` pairs, and states are hashable. Return \`(path, cost, expanded)\`, where \`path\` is the list of states from start to goal, and \`expanded\` counts the states you expanded. Keep the best known $g$ for each state, and skip stale entries popped from the heap. Return \`(None, inf, expanded)\` if there is no solution.
2. 8-puzzle states are tuples of 9 numbers read row by row, with 0 for the blank and goal \`GOAL\`. Write \`puzzle_moves(s)\` (slide a neighbouring tile into the blank, cost 1), \`misplaced(s)\` (tiles, not the blank, out of place) and \`manhattan(s)\`.

The tests compare with breadth-first search, check that every heuristic value is admissible, and require Manhattan distance to expand fewer nodes in total.`,
starter:md`import heapq, itertools

def astar(start, is_goal, successors, h):
    pass

GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)

def puzzle_moves(s):
    pass

def misplaced(s):
    pass

def manhattan(s):
    pass
`,
tests:md`import random
from collections import deque
rng = random.Random(1)
def bfs_len(s):
    seen = {s: 0}; q = deque([s])
    while q:
        u = q.popleft()
        if u == GOAL: return seen[u]
        for v, _ in puzzle_moves(u):
            if v not in seen:
                seen[v] = seen[u] + 1; q.append(v)
assert len(puzzle_moves(GOAL)) == 2, "the blank in a corner has 2 moves"
assert len(puzzle_moves((1, 2, 3, 4, 0, 5, 6, 7, 8))) == 4
assert misplaced(GOAL) == 0 and manhattan(GOAL) == 0
s = (8, 6, 7, 2, 5, 4, 3, 0, 1)
assert misplaced(s) == 7 and manhattan(s) == 21, "check your heuristics on (8,6,7,2,5,4,3,0,1)"
def scramble(k):
    s = GOAL
    for _ in range(k):
        s = rng.choice(puzzle_moves(s))[0]
    return s
tot_mis = tot_man = 0
for _ in range(12):
    s = scramble(rng.randint(10, 40))
    true = bfs_len(s)
    for h in (misplaced, manhattan):
        assert h(s) <= true, "heuristics must be admissible"
    p1, c1, e1 = astar(s, lambda x: x == GOAL, puzzle_moves, misplaced)
    p2, c2, e2 = astar(s, lambda x: x == GOAL, puzzle_moves, manhattan)
    assert c1 == true and c2 == true, "A* with an admissible heuristic must return an optimal cost"
    assert p2[0] == s and p2[-1] == GOAL and len(p2) == c2 + 1, "the path must run from start to goal"
    for a, b in zip(p2, p2[1:]):
        assert b in [t for t, _ in puzzle_moves(a)], "every step of the path must be a legal move"
    tot_mis += e1; tot_man += e2
assert tot_man < tot_mis, "Manhattan distance dominates misplaced tiles, so it should expand fewer nodes"
hard = (8, 6, 7, 2, 5, 4, 3, 0, 1)
p, c, e = astar(hard, lambda x: x == GOAL, puzzle_moves, manhattan)
assert c == 31, "this is one of the hardest 8-puzzle instances: 31 moves"
g = {"S": [("A", 1), ("B", 4)], "A": [("B", 2), ("G", 12)], "B": [("G", 3)], "G": []}
p, c, e = astar("S", lambda x: x == "G", lambda x: g[x], lambda x: 0)
assert p == ["S", "A", "B", "G"] and c == 6, "with h = 0, A* is uniform-cost search"
print("all good")
`,
solution:md`import heapq, itertools

def astar(start, is_goal, successors, h):
    tie = itertools.count()
    frontier = [(h(start), next(tie), 0, start)]
    parent = {start: None}
    g = {start: 0}
    expanded = 0
    while frontier:
        f, _, gs, s = heapq.heappop(frontier)
        if gs > g[s]:
            continue
        if is_goal(s):
            path = []
            while s is not None:
                path.append(s); s = parent[s]
            return path[::-1], gs, expanded
        expanded += 1
        for t, c in successors(s):
            ng = gs + c
            if t not in g or ng < g[t]:
                g[t] = ng
                parent[t] = s
                heapq.heappush(frontier, (ng + h(t), next(tie), ng, t))
    return None, float("inf"), expanded

GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)

def puzzle_moves(s):
    i = s.index(0)
    r, c = divmod(i, 3)
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < 3 and 0 <= cc < 3:
            j = rr * 3 + cc
            t = list(s); t[i], t[j] = t[j], t[i]
            out.append((tuple(t), 1))
    return out

def misplaced(s):
    return sum(1 for i, v in enumerate(s) if v and v != GOAL[i])

def manhattan(s):
    d = 0
    for i, v in enumerate(s):
        if v:
            gi = v - 1
            d += abs(i // 3 - gi // 3) + abs(i % 3 - gi % 3)
    return d
`}},
{id:"cai2",title:"Adversarial search: minimax, alpha-beta and Monte Carlo tree search",
brief:md`
## Games as search against an adversary

In a two-player, zero-sum game of perfect information (chess, Go, checkers, tic-tac-toe), the other player is not part of a fixed environment: they choose moves to make you lose. Games were AI's first great benchmark, from Turing's hand-simulated chess program (1950) and Samuel's self-learning checkers player (1959) to Deep Blue (1997), Chinook's proof that checkers is a draw (2007), AlphaGo (2016) and AlphaZero (2017). The algorithms in this module, minimax, alpha-beta and Monte Carlo tree search, are still the core of every game engine, and MCTS reappears in modern work on planning and reasoning with language models.

## Minimax

Call the players MAX and MIN, and let the utility of a terminal position be its value to MAX ($+1$ win, $0$ draw, $-1$ loss). The **minimax value** of a position is
$$\text{MM}(s) = \begin{cases}\text{utility}(s) & s\text{ terminal}\\ \max_a\text{MM}(\text{result}(s, a)) & \text{MAX to move}\\ \min_a\text{MM}(\text{result}(s, a)) & \text{MIN to move.}\end{cases}$$
It is the outcome under optimal play by both sides, and the move achieving it is optimal for MAX *against an optimal opponent*. Against a weak opponent, other moves may win more often, which is where expectimax and opponent modelling come in.

Minimax explores the whole game tree: $O(b^m)$ time for branching factor $b$ and depth $m$. For tic-tac-toe that is fine: the full tree has 549,946 nodes, and its value is a draw. For chess, with $b\approx35$ and games of about 80 plies, it is about $10^{123}$, so engines search to a limited depth and apply an **evaluation function** that estimates the value of non-terminal positions: material, mobility, king safety, or, since AlphaZero and NNUE, a neural network.

## Alpha-beta pruning

Many branches can't affect the decision. Alpha-beta search carries two bounds: $\alpha$, the best value MAX can already guarantee on the path to the root, and $\beta$, the best value MIN can guarantee. If a MIN node finds a reply with value $\le\alpha$, MAX will never allow this position, so its remaining children can be skipped (and symmetrically for MAX nodes with values $\ge\beta$).

:::example One cut
MAX has two moves. The first leads to a MIN node whose children are worth 3, 12 and 8, so it is worth 3, and now $\alpha = 3$. The second leads to a MIN node whose first child is worth 2. That MIN node is worth at most 2, which is less than the 3 MAX already has, so its other children need not be examined, whatever they are. The decision is unchanged, and the pruned subtrees might have been enormous.
:::

Alpha-beta returns exactly the minimax value at the root. Its savings depend on **move ordering**. With perfect ordering (the best move examined first everywhere), it examines about $O(b^{m/2})$ nodes, effectively doubling the searchable depth for the same effort; with random ordering, about $O(b^{3m/4})$. Engines get good ordering from iterative deepening (the previous iteration's best move is tried first), killer moves and history heuristics, and use **transposition tables** to recognise positions reached by different move orders. On tic-tac-toe, even plain left-to-right ordering cuts the 549,946 nodes to under 20,000.

:::check Why can't alpha-beta prune anything when every leaf has the same value?
Pruning needs strict evidence that a branch is worse than an alternative. When all values are equal, a MIN node's first child ties $\alpha$ rather than falling below it. Implementations that cut on $\alpha\ge\beta$ (non-strict) do prune ties, which is still correct for the root's value, because a tied branch cannot change it.
:::

## Chance: expectimax

When dice or cards are involved, add **chance nodes** whose value is the probability-weighted average of their children. The resulting expectiminimax computes optimal play in expectation. Unlike minimax, it is sensitive to the *scale* of the evaluation function, not just its ordering: a transformation that preserves the order of outcomes can change the best move, because averages are not preserved. TD-Gammon (Tesauro, 1992) combined a shallow expectiminimax search with a neural evaluation trained by self-play, and reached world-class backgammon decades before AlphaGo.

## Monte Carlo tree search

For Go, with $b\approx250$ and no good handcrafted evaluation, minimax-style search failed for decades. **Monte Carlo tree search** (Coulom, 2006; Kocsis and Szepesvári, 2006) estimates values by *simulation* instead, growing an asymmetric tree towards the most promising lines. Each iteration has four steps:

1. **Selection.** From the root, descend the existing tree by choosing at each node the child maximising the **UCT** score
$$\frac{W_i}{N_i} + c\sqrt{\frac{\ln N}{N_i}},$$
where $W_i/N_i$ is the child's average result (from the perspective of the player choosing), $N_i$ its visit count and $N$ the parent's.
2. **Expansion.** Add one new child node.
3. **Simulation.** Play random moves (a *rollout*) from there to the end of the game.
4. **Backpropagation.** Add the result to the statistics of every node on the path.

Finally, play the root move with the most visits. The UCT formula is the **UCB1** rule from multi-armed bandits (DE 104 previewed it): the first term exploits moves that have done well, the second explores moves tried rarely. Kocsis and Szepesvári proved that UCT's value estimates converge to the minimax values as the number of iterations grows.

**AlphaGo and AlphaZero** replaced the random rollouts with a learned value network and biased the selection with a learned policy network (the PUCT rule), then trained both networks by self-play on the search's own output. The search improves the policy, and the improved policy improves the search: a policy-improvement loop that you will meet again in the reinforcement learning course. MuZero (2020) went further and learned the model of the game itself.

:::pitfall MCTS is not minimax
MCTS converges to the minimax value, but with a finite budget it estimates *average* outcomes under its current tree policy, and it can miss narrow tactical traps, where only one precise reply refutes an attractive move, that a full-width alpha-beta search finds immediately. That is why strong chess engines stayed with alpha-beta until neural networks supplied evaluations good enough to make MCTS competitive.
:::

## In the lab

You will write the rules of tic-tac-toe, minimax with a node count (which must reproduce the famous 549,946), alpha-beta with the same values on random positions and a tenth of the nodes, and a UCT Monte Carlo tree search that must find winning moves and block threats from simulation alone.
`,
read:[
{min:240,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 5 (adversarial search and games)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:90,t:"Silver et al., Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm (AlphaZero, 2017)",u:"https://arxiv.org/abs/1712.01815",req:true,note:"How MCTS, a policy network and a value network replace handcrafted evaluation."},
{min:60,t:"Kocsis and Szepesvári, Bandit Based Monte-Carlo Planning (2006)",u:"https://doi.org/10.1007/11871842_29",req:false,note:"The UCT algorithm and its convergence proof."},
{min:90,t:"Knuth and Moore, An Analysis of Alpha-Beta Pruning (1975)",u:"https://doi.org/10.1016/0004-3702(75)90019-3",req:false}],
ex:[
{t:"num",q:md`MAX moves first and chooses among three MIN nodes, whose leaves are $(3, 12, 8)$, $(2, 4, 6)$ and $(14, 5, 2)$. What is the minimax value of the root?`,a:3,tol:0,why:md`The MIN nodes are worth 3, 2 and 2, and MAX takes the largest, 3.`},
{t:"num",q:md`In the same tree, alpha-beta evaluates the leaves left to right. How many of the nine leaves does it evaluate?`,a:7,tol:0,why:md`All three under the first MIN node (giving $\alpha = 3$). Under the second, the first leaf, 2, is already at most $\alpha$, so the other two are pruned. Under the third, 14 and 5 don't fall to $\alpha$, so all three are needed. That's $3 + 1 + 3 = 7$.`},
{t:"mc",q:md`With perfect move ordering, how many nodes does alpha-beta examine in a uniform tree of branching factor $b$ and depth $m$?`,o:[md`$O(b^{m/2})$`,md`$O(b^m)$`,md`$O(b^{3m/4})$`,md`$O(bm)$`],a:0,why:md`Knuth and Moore showed that the best case is about $b^{\lceil m/2\rceil} + b^{\lfloor m/2\rfloor} - 1$ leaves, so alpha-beta can search about twice as deep as minimax in the same time.`},
{t:"num",q:md`In UCT with $c = \sqrt2$, a child has won 6 of its 10 visits and its parent has 100 visits. What is its UCT score? (3 decimal places)`,a:1.559705,tol:1e-3,why:md`$0.6 + \sqrt2\sqrt{\ln100/10}\approx0.6 + 1.414\times0.679\approx1.560$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Alpha-beta pruning returns the same root value as minimax","Expectiminimax decisions are unchanged by any order-preserving transformation of the evaluation function","MCTS needs no evaluation function, only the ability to simulate the game to the end","AlphaZero replaced random rollouts with a learned value network","Tic-tac-toe is a win for the first player with perfect play"],a:[0,2,3],why:md`Averages at chance nodes are not preserved by order-preserving transformations, so expectiminimax depends on the scale of the evaluation. Tic-tac-toe is a draw.`},
{t:"proof",q:md`In a finite two-player zero-sum game of perfect information, let MAX play a minimax strategy (at each MAX node, a move achieving the minimax value). Prove that MAX's utility is at least the root's minimax value against every strategy of MIN.`,sol:md`We prove by induction on the height of the subtree that from any node $s$, MAX's minimax strategy guarantees a final utility of at least $\text{MM}(s)$ against any MIN strategy.

If $s$ is terminal, the utility is exactly $\text{MM}(s)$.

If MAX is to move, the strategy picks a child $s'$ with $\text{MM}(s') = \text{MM}(s)$. By induction, play from $s'$ guarantees at least $\text{MM}(s') = \text{MM}(s)$.

If MIN is to move, MIN picks some child $s'$, whatever its strategy. By definition, $\text{MM}(s) = \min_{s''}\text{MM}(s'')\le\text{MM}(s')$, and by induction play from $s'$ guarantees at least $\text{MM}(s')\ge\text{MM}(s)$.

Applying this at the root proves the claim. (Symmetrically, MIN can hold MAX to at most $\text{MM}(\text{root})$, so the minimax value is the game's value.) ∎`}
],
lab:{title:"Lab: minimax, alpha-beta and MCTS for tic-tac-toe",pkgs:[],
prompt:md`Boards are tuples of 9 strings (\`"X"\`, \`"O"\` or \`" "\`), read row by row. Utilities are from X's point of view: $+1$, $0$ or $-1$.

1. \`winner(b)\` (using the 8 \`LINES\`), \`moves(b)\` (indices of empty squares, ascending), \`play(b, i, p)\`, \`other(p)\`, and \`terminal_value(b)\`, which returns the utility for a finished game and \`None\` otherwise.
2. \`minimax(b, p)\`: return \`(value, nodes)\` where \`nodes\` counts every position visited, including \`b\` and terminal positions.
3. \`alphabeta(b, p)\`: the same, with pruning, trying moves in index order.
4. \`mcts_move(b, p, iters=2000, seed=0, c=1.4)\`: UCT with random rollouts using \`random.Random(seed)\`. Return the index of the root move with the most visits.`,
starter:md`import math, random

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]

def winner(b):
    pass

def moves(b):
    pass

def play(b, i, p):
    pass

def other(p):
    pass

def terminal_value(b):
    pass

def minimax(b, p):
    pass

def alphabeta(b, p):
    pass

def mcts_move(b, p, iters=2000, seed=0, c=1.4):
    pass
`,
tests:md`E = tuple(" " * 9)
assert winner(("X", "X", "X", " ", "O", "O", " ", " ", " ")) == "X"
assert winner(("O", "X", "X", " ", "O", "X", " ", " ", "O")) == "O", "diagonals count"
assert winner(E) is None
v, n = minimax(E, "X")
assert v == 0, "tic-tac-toe is a draw with perfect play"
assert n == 549946, f"the full game tree has 549,946 nodes (counting the root); you visited {n}"
va, na = alphabeta(E, "X")
assert va == 0 and na < n / 10, "alpha-beta must return the same value while visiting far fewer nodes"
import random
rng = random.Random(7)
checked = 0
while checked < 40:
    b, p = E, "X"
    for _ in range(rng.randint(1, 6)):
        if terminal_value(b) is not None: break
        b = play(b, rng.choice(moves(b)), p); p = other(p)
    if terminal_value(b) is not None: continue
    assert alphabeta(b, p)[0] == minimax(b, p)[0], "alpha-beta disagrees with minimax"
    checked += 1
win = ("X", "X", " ", "O", "O", " ", " ", " ", " ")
assert mcts_move(win, "X", 1000, seed=1) == 2, "MCTS should take the immediate win"
assert mcts_move(win, "O", 1000, seed=1) == 5, "MCTS should take the immediate win for O too"
blk = ("X", "X", " ", "O", " ", " ", " ", " ", " ")
assert mcts_move(blk, "O", 2000, seed=2) == 2, "MCTS should block X's threat"
print("all good")
`,
solution:md`import math, random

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
`}},
{id:"cai3",title:"Constraint satisfaction and local search",
brief:md`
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
`,
read:[
{min:240,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 6 (constraint satisfaction problems)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:90,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., section 4.1 (local search and optimisation problems)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:45,t:"Peter Norvig, Solving Every Sudoku Puzzle",u:"https://norvig.com/sudoku.html",req:true,note:"Constraint propagation and search in about a page of Python."},
{min:60,t:"Minton et al., Minimizing Conflicts: A Heuristic Repair Method for Constraint Satisfaction and Scheduling Problems (1992)",u:"https://doi.org/10.1016/0004-3702(92)90007-K",req:false}],
ex:[
{t:"num",q:md`How many other cells does each Sudoku cell share a constraint with?`,a:20,tol:0,why:md`8 in its row, 8 in its column, and 4 more in its box that are not in its row or column.`},
{t:"mc",q:md`Which variable does the minimum-remaining-values heuristic choose?`,o:["The unassigned variable with the fewest legal values left","The variable involved in the fewest constraints","The variable whose values rule out the fewest options for its neighbours","A random unassigned variable"],a:0,why:md`MRV is fail-first: the variable most likely to cause a failure is tried first, so failures are discovered high in the tree. The third option describes least-constraining-value, a value-ordering heuristic.`},
{t:"num",q:md`Colour the map of Australia's seven states and territories (WA, NT, SA, Q, NSW, V, T) with 3 colours so that neighbours differ. How many solutions are there? (SA borders WA, NT, Q, NSW and V; the other borders are WA–NT, NT–Q, Q–NSW and NSW–V; Tasmania borders nothing.)`,a:18,tol:0,why:md`SA can take any of 3 colours. The other mainland states form a path WA–NT–Q–NSW–V, all adjacent to SA, so they must alternate between the remaining 2 colours: 2 ways. Tasmania is free: 3 ways. $3\times2\times3 = 18$.`},
{t:"num",q:md`How many directed arcs does AC-3 put in its initial queue for Sudoku?`,a:1620,tol:0,why:md`Each of the 81 cells has 20 neighbours, and each neighbour gives one arc into it: $81\times20 = 1620$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A CSP can be arc consistent and still have no solution","A tree-structured binary CSP can be solved in O(nd²) time","Min-conflicts can prove that a CSP has no solution","Forward checking detects every failure that arc consistency detects","The order in which variables are assigned does not change the set of solutions"],a:[0,1,4],why:md`Three variables with domains $\{1, 2\}$ and pairwise $\ne$ are arc consistent but unsatisfiable. Local search cannot prove unsatisfiability. Forward checking only checks arcs into the newly assigned variable's neighbours, so it misses failures that propagate further.`},
{t:"proof",q:md`A binary CSP has a tree-structured constraint graph. Order the variables $X_1, \ldots, X_n$ so that each variable's parent comes before it, and make every arc $\text{parent}(X_j)\to X_j$ consistent, processing $j = n, n-1, \ldots, 2$. Prove that if no domain is empty, assigning $X_1, X_2, \ldots, X_n$ in order, each to any value consistent with its parent's value, never fails.`,sol:md`Processing $j$ in decreasing order makes each arc $\text{parent}(X_j)\to X_j$ consistent, so every value left in the parent's domain has a supporting value in $X_j$'s domain. Deleting values from a parent's domain never breaks the consistency of the arcs from that parent to its other children, since each remaining parent value keeps its support. And because each variable's domain is final before its parent's arc is processed (children have larger indices), arcs already processed stay consistent.

Now assign in order. $X_1$ gets any value in its nonempty domain. When we reach $X_j$, its parent $X_p$ has already been assigned some value $v$ in $D_p$. The arc $X_p\to X_j$ is consistent, so some value in $D_j$ is compatible with $v$; choose it. In a tree, $X_j$'s only constraint with earlier variables is with its parent, so this value violates no constraint. By induction, the assignment completes without backtracking, in $O(nd^2)$ total time. ∎`}
],
lab:{title:"Lab: AC-3, backtracking with MRV, and min-conflicts",pkgs:[],
prompt:md`A binary CSP is given by \`domains\` (variable to set of values), \`neighbors\` (variable to set of variables) and \`constraint(X, x, Y, y)\`, which returns True if $X = x$ and $Y = y$ are compatible.

1. \`ac3(domains, neighbors, constraint)\`: make every arc consistent, **modifying \`domains\` in place**. Return False if a domain becomes empty, True otherwise.
2. \`backtrack(domains, neighbors, constraint)\`: return \`(solution, nodes)\`, where \`solution\` maps every variable to a value (or is \`None\`), and \`nodes\` counts value assignments tried during search. Start with AC-3, choose variables by MRV, try values in sorted order, and run AC-3 after every assignment on a **copy** of the domains. Never modify the caller's domains.
3. \`sudoku_csp(grid)\` (a 9×9 list of lists, 0 for blank) returning \`(domains, neighbors)\` with cells \`(r, c)\`; and \`queens_csp(n)\` returning \`(domains, neighbors, constraint)\` with one variable per row whose value is the queen's column.
4. \`conflicts(cols, r, c)\` and \`min_conflicts_queens(n, max_steps, seed)\`, returning \`(cols, steps)\` or \`(None, max_steps)\`.`,
starter:md`import random
from collections import deque

def ac3(domains, neighbors, constraint):
    pass

def backtrack(domains, neighbors, constraint):
    pass

def sudoku_csp(grid):
    pass

def queens_csp(n):
    pass

def conflicts(cols, r, c):
    pass

def min_conflicts_queens(n, max_steps=100000, seed=0):
    pass
`,
tests:md`def P(s):
    s = s.replace(".", "0")
    return [[int(s[9 * r + c]) for c in range(9)] for r in range(9)]
ne = lambda x, a, y, b: a != b
def valid_sudoku(sol, grid):
    for r in range(9):
        for c in range(9):
            if grid[r][c]: assert sol[(r, c)] == grid[r][c], "givens must be kept"
    units = [[(r, c) for c in range(9)] for r in range(9)] + [[(r, c) for r in range(9)] for c in range(9)]
    units += [[(br + i, bc + j) for i in range(3) for j in range(3)] for br in (0, 3, 6) for bc in (0, 3, 6)]
    for u in units:
        assert sorted(sol[x] for x in u) == list(range(1, 10)), "every row, column and box must contain 1 to 9"
d, nb = sudoku_csp(P("003020600900305001001806400008102900700000008006708200002609500800203009005010300"))
assert len(nb[(0, 0)]) == 20, "each Sudoku cell has 20 neighbours"
assert ac3(d, nb, ne) and all(len(v) == 1 for v in d.values()), "this easy puzzle is solved by arc consistency alone"
g2 = P("4.....8.5.3..........7......2.....6.....8.4......1.......6.3.7.5..2.....1.4......")
d, nb = sudoku_csp(g2)
d0 = {k: set(v) for k, v in d.items()}
sol, nodes = backtrack(d, nb, ne)
assert d == d0, "backtrack must not modify the domains it is given"
assert sol is not None
valid_sudoku(sol, g2)
assert nodes < 2000, "with MRV and arc consistency this puzzle needs only a few hundred assignments"
bad = [row[:] for row in g2]; bad[0][1] = 4
d, nb = sudoku_csp(bad)
assert backtrack(d, nb, ne)[0] is None, "two 4s in the first row: no solution"
for n, ok_exp in [(3, False), (4, True), (8, True)]:
    d, nb, ok = queens_csp(n)
    sol, _ = backtrack(d, nb, ok)
    assert (sol is not None) == ok_exp, f"{n}-queens solvable: {ok_exp}"
    if sol:
        for r1 in range(n):
            for r2 in range(r1 + 1, n):
                assert ok(r1, sol[r1], r2, sol[r2]), "queens attack each other"
cols, steps = min_conflicts_queens(100, 10000, seed=1)
assert cols is not None and len(cols) == 100
assert all(conflicts(cols, r, cols[r]) == 0 for r in range(100)), "min-conflicts must return a conflict-free board"
print("all good")
`,
solution:md`import random
from collections import deque

def ac3(domains, neighbors, constraint):
    queue = deque((x, y) for x in domains for y in neighbors[x])
    while queue:
        x, y = queue.popleft()
        removed = {a for a in domains[x] if not any(constraint(x, a, y, b) for b in domains[y])}
        if removed:
            domains[x] -= removed
            if not domains[x]:
                return False
            for z in neighbors[x]:
                if z != y:
                    queue.append((z, x))
    return True

def backtrack(domains, neighbors, constraint):
    nodes = [0]
    def rec(doms):
        if all(len(d) == 1 for d in doms.values()):
            return {v: next(iter(d)) for v, d in doms.items()}
        var = min((v for v in doms if len(doms[v]) > 1), key=lambda v: len(doms[v]))
        for val in sorted(doms[var]):
            nodes[0] += 1
            new = {v: set(d) for v, d in doms.items()}
            new[var] = {val}
            if ac3(new, neighbors, constraint):
                res = rec(new)
                if res is not None:
                    return res
        return None
    start = {v: set(d) for v, d in domains.items()}
    if not ac3(start, neighbors, constraint):
        return None, 0
    return rec(start), nodes[0]

def sudoku_csp(grid):
    cells = [(r, c) for r in range(9) for c in range(9)]
    domains = {}
    for (r, c) in cells:
        v = grid[r][c]
        domains[(r, c)] = {v} if v else set(range(1, 10))
    neighbors = {}
    for (r, c) in cells:
        n = {(r, k) for k in range(9)} | {(k, c) for k in range(9)}
        br, bc = 3 * (r // 3), 3 * (c // 3)
        n |= {(br + i, bc + j) for i in range(3) for j in range(3)}
        n.discard((r, c))
        neighbors[(r, c)] = n
    return domains, neighbors

def queens_csp(n):
    domains = {r: set(range(n)) for r in range(n)}
    neighbors = {r: set(range(n)) - {r} for r in range(n)}
    def ok(r1, c1, r2, c2):
        return c1 != c2 and abs(c1 - c2) != abs(r1 - r2)
    return domains, neighbors, ok

def conflicts(cols, r, c):
    return sum(1 for r2, c2 in enumerate(cols) if r2 != r and (c2 == c or abs(c2 - c) == abs(r2 - r)))

def min_conflicts_queens(n, max_steps=100000, seed=0):
    rng = random.Random(seed)
    cols = []
    for r in range(n):
        cols.append(0)
        best = min(conflicts(cols, r, c) for c in range(n))
        cols[r] = rng.choice([c for c in range(n) if conflicts(cols, r, c) == best])
    for step in range(max_steps):
        bad = [r for r in range(n) if conflicts(cols, r, cols[r]) > 0]
        if not bad:
            return cols, step
        r = rng.choice(bad)
        scores = [conflicts(cols, r, c) for c in range(n)]
        m = min(scores)
        cols[r] = rng.choice([c for c in range(n) if scores[c] == m])
    return None, max_steps
`}},
{id:"cai4",title:"Logic, inference and knowledge representation",
brief:md`
## Knowledge, representation and reasoning

For its first three decades, most of AI was the attempt to give machines **knowledge** in an explicit, formal language and to derive new conclusions from it by **inference**. That programme produced expert systems, logic programming, theorem provers, the semantic web and formal verification. It also ran into hard limits: brittle knowledge bases, the difficulty of encoding common sense, and the cost of inference. Today's language models reason in a very different way, but logic remains the language in which we state what correct reasoning *is*: when we ask whether a model's chain of thought is valid, or verify a program, a chip or a proof, logic is the standard of evidence.

## Propositional logic

**Syntax.** Sentences are built from proposition symbols ($P$, $Q$, $B_{1,1}$) with the connectives $\neg$ (not), $\wedge$ (and), $\vee$ (or), $\Rightarrow$ (implies) and $\Leftrightarrow$ (if and only if).

**Semantics.** A **model** assigns true or false to every symbol, and the truth of a compound sentence follows from truth tables. Note that $P\Rightarrow Q$ is false only when $P$ is true and $Q$ false, so a false premise makes an implication true; it is not a statement about causation.

**Entailment.** A knowledge base $KB$ **entails** a sentence $\alpha$, written $KB\models\alpha$, if $\alpha$ is true in every model in which $KB$ is true. Entailment is the central notion: it is what "follows from" means. Two facts connect it to computation:

- **Deduction theorem.** $KB\models\alpha$ if and only if $KB\Rightarrow\alpha$ is **valid** (true in every model).
- **Refutation.** $KB\models\alpha$ if and only if $KB\wedge\neg\alpha$ is **unsatisfiable**.

So entailment checking reduces to SAT, and DE 203's DPLL solver is a theorem prover for propositional logic. Since SAT is NP-complete, propositional entailment is co-NP-complete: no known algorithm is efficient in the worst case.

:::example The wumpus world
In AIMA's wumpus world, an agent in a grid of rooms feels a breeze in any room next to a pit. Let $P_{x,y}$ mean "pit in room $(x, y)$" and $B_{x,y}$ "breeze in $(x, y)$". The agent knows $\neg P_{1,1}$, the rules $B_{1,1}\Leftrightarrow(P_{1,2}\vee P_{2,1})$ and $B_{2,1}\Leftrightarrow(P_{1,1}\vee P_{2,2}\vee P_{3,1})$, and its percepts $\neg B_{1,1}$ and $B_{2,1}$. Then $KB\models\neg P_{1,2}$ (no breeze in $(1,1)$ rules out both its neighbours), and $KB\models P_{2,2}\vee P_{3,1}$, but $KB$ entails neither $P_{2,2}$ nor $\neg P_{2,2}$. A logical agent knows exactly what it knows: it can tell a safe square from a square it cannot yet rule out. You check all three claims in the lab.
:::

## Model checking and inference rules

The simplest entailment algorithm **enumerates all models**: for each of the $2^n$ assignments to the $n$ symbols, check that whenever $KB$ is true, $\alpha$ is too. It is sound and complete, and exponential.

The alternative is **proof**: derive $\alpha$ from $KB$ by applying inference rules, such as modus ponens (from $\alpha$ and $\alpha\Rightarrow\beta$, infer $\beta$). An inference procedure is **sound** if it derives only entailed sentences, and **complete** if it can derive every entailed sentence.

## Resolution

Convert every sentence to **conjunctive normal form** (CNF), a conjunction of **clauses**, each a disjunction of literals:

1. Eliminate $\Leftrightarrow$: $\alpha\Leftrightarrow\beta$ becomes $(\alpha\Rightarrow\beta)\wedge(\beta\Rightarrow\alpha)$.
2. Eliminate $\Rightarrow$: $\alpha\Rightarrow\beta$ becomes $\neg\alpha\vee\beta$.
3. Push $\neg$ inward with De Morgan's laws and cancel double negations (negation normal form).
4. Distribute $\vee$ over $\wedge$.

Step 4 can blow up exponentially; the **Tseitin transformation** avoids this by introducing new variables, producing an equisatisfiable formula of linear size. That's what real SAT-based tools do.

The **resolution rule** takes two clauses containing complementary literals and produces their union without that pair:
$$\frac{\ell_1\vee\cdots\vee\ell_k\vee A\qquad\neg A\vee m_1\vee\cdots\vee m_j}{\ell_1\vee\cdots\vee\ell_k\vee m_1\vee\cdots\vee m_j}.$$
To prove $KB\models\alpha$, convert $KB\wedge\neg\alpha$ to clauses and resolve pairs repeatedly. If the **empty clause** (a contradiction) appears, $\alpha$ is entailed. If no new clauses can be produced, it is not. **Resolution is refutation-complete** for propositional logic (Robinson, 1965): if $KB\wedge\neg\alpha$ is unsatisfiable, resolution will derive the empty clause.

:::check Resolve $P\vee Q$ with $\neg P\vee R$, then the result with $\neg Q$ and $\neg R$. What do you get?
$P\vee Q$ and $\neg P\vee R$ give $Q\vee R$. With $\neg Q$, that gives $R$. With $\neg R$, the empty clause. So $\{P\vee Q, \neg P\vee R, \neg Q\}\models R$.
:::

**Horn clauses**, with at most one positive literal, such as $(A\wedge B)\Rightarrow C$, allow inference in **linear time** by forward chaining (fire every rule whose premises are known, until nothing changes) or backward chaining (work back from the query). That restriction is what made Prolog and rule-based expert systems practical, and Datalog, a Horn-clause language, is alive today in program analysis and databases.

## First-order logic

Propositional logic cannot say "every room next to a pit is breezy" without writing one sentence per room. **First-order logic** adds objects, relations, functions, and quantifiers:
$$\forall x\,\forall y\ \big(\text{Pit}(y)\wedge\text{Adjacent}(x, y)\Rightarrow\text{Breezy}(x)\big).$$
Its expressive power has a price. Entailment in first-order logic is **semidecidable** (Church and Turing, 1936): a sound and complete procedure exists (Gödel's completeness theorem, 1929; resolution with unification, Robinson, 1965), and it halts with a proof whenever the sentence is entailed, but there is no algorithm that always halts when it isn't.

:::pitfall Logic is not common sense
A logical knowledge base believes exactly what follows from its axioms. If the axioms omit that birds fly unless they are penguins, ostriches, injured, dead, in a cage, or made of chocolate, the system can't conclude that Tweety flies. Trying to write down everything that *doesn't* change when an action occurs (the **frame problem**, McCarthy and Hayes, 1969) and every exception to every default (the **qualification problem**) defeated many knowledge-engineering projects. Non-monotonic logics, probabilistic reasoning (the next course) and, eventually, learning from data were the responses.
:::

## Logic and modern AI

Logic didn't disappear. SAT and SMT solvers verify hardware and software at industrial scale. Interactive theorem provers like Lean and Isabelle check mathematics, and language models trained with Lean's verifier as a reward signal now solve olympiad problems (AlphaProof, 2024). Knowledge graphs store facts as logical triples. And when researchers evaluate whether a language model *reasons* correctly, the benchmarks are often logic puzzles with known entailments, exactly the kind of check you implement in this lab.

## In the lab

You will implement a formula evaluator, truth-table entailment, conversion to CNF (tested for equivalence on random formulas), and resolution refutation, which must agree with model checking on random knowledge bases and settle the wumpus-world queries above.
`,
read:[
{min:300,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 7 (logical agents)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:240,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 8 and sections 9.1–9.2 and 9.5 (first-order logic, unification, resolution)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:60,t:"Robinson, A Machine-Oriented Logic Based on the Resolution Principle (1965)",u:"https://doi.org/10.1145/321250.321253",req:false},
{min:60,t:"McCarthy and Hayes, Some Philosophical Problems from the Standpoint of Artificial Intelligence (1969)",u:"http://jmc.stanford.edu/articles/mcchay69.html",req:false,note:"The paper that named the frame problem."}],
ex:[
{t:"mc",q:md`Which condition is equivalent to $KB\models\alpha$?`,o:[md`$KB\wedge\neg\alpha$ is unsatisfiable`,md`$KB\wedge\alpha$ is satisfiable`,md`$\neg KB\wedge\alpha$ is unsatisfiable`,md`$KB\vee\neg\alpha$ is valid`],a:0,why:md`$KB$ entails $\alpha$ when no model makes $KB$ true and $\alpha$ false, which is exactly unsatisfiability of $KB\wedge\neg\alpha$. This is why resolution and SAT solvers prove entailment by refutation.`},
{t:"num",q:md`How many of the 8 models over $P, Q, R$ satisfy $(P\vee Q)\wedge(\neg P\vee R)$?`,a:4,tol:0,why:md`If $P$ is true, $R$ must be true and $Q$ is free (2 models). If $P$ is false, $Q$ must be true and $R$ is free (2 models).`},
{t:"mc",q:md`What is the resolvent of $A\vee B\vee C$ and $\neg B\vee D$?`,o:[md`$A\vee C\vee D$`,md`$A\vee B\vee C\vee D$`,md`$A\wedge C\wedge D$`,"They do not resolve"],a:0,why:md`Remove the complementary pair $B$, $\neg B$ and take the union of the rest.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Entailment over Horn clauses can be decided in linear time","Entailment in first-order logic is semidecidable","Converting to CNF by distributing ∨ over ∧ can produce exponentially many clauses","Resolution is refutation-complete for propositional logic","P ⇒ Q is false whenever P is false"],a:[0,1,2,3],why:md`An implication with a false premise is true.`},
{t:"num",q:md`How many rows does a truth table over 20 proposition symbols have?`,a:1048576,tol:0,why:md`$2^{20} = 1{,}048{,}576$. Model checking by enumeration is exponential in the number of symbols.`},
{t:"proof",q:md`Prove that the resolution rule is sound: every model that satisfies both $\ell_1\vee\cdots\vee\ell_k\vee A$ and $\neg A\vee m_1\vee\cdots\vee m_j$ also satisfies $\ell_1\vee\cdots\vee\ell_k\vee m_1\vee\cdots\vee m_j$.`,sol:md`Take a model $M$ satisfying both premises. Either $A$ is true in $M$ or it is false.

If $A$ is true, then $\neg A$ is false, so the second premise is satisfied by some $m_i$. That $m_i$ appears in the resolvent, so the resolvent is true in $M$.

If $A$ is false, the first premise is satisfied by some $\ell_i$, which appears in the resolvent, so again the resolvent is true in $M$.

In both cases $M$ satisfies the resolvent. (If both remainders are empty, the premises are $A$ and $\neg A$, which no model satisfies, so deriving the empty clause correctly signals a contradiction.) ∎`}
],
lab:{title:"Lab: model checking, CNF and resolution",pkgs:[],
prompt:md`Formulas are nested tuples: \`("var", "P")\`, \`("not", f)\`, and \`("and", f, g)\`, \`("or", f, g)\`, \`("imp", f, g)\`, \`("iff", f, g)\`. A literal is a string, \`"P"\` or \`"-P"\`; a clause is a \`frozenset\` of literals.

1. \`symbols(f)\`, \`evaluate(f, model)\` (a model maps symbol names to booleans), and \`tt_entails(kb, q)\` by enumerating models.
2. \`neg(lit)\` and \`to_cnf(f)\`: return a list of clauses equivalent to \`f\` (eliminate ⇔ and ⇒, push negations inward, distribute ∨ over ∧). You may drop tautological clauses.
3. \`pl_resolution(kb, q)\`: decide $kb\models q$ by resolution refutation on the clauses of $kb\wedge\neg q$, saturating until the empty clause appears or nothing new can be derived.`,
starter:md`import itertools

def symbols(f):
    pass

def evaluate(f, m):
    pass

def tt_entails(kb, q):
    pass

def neg(l):
    pass

def to_cnf(f):
    pass

def pl_resolution(kb, q):
    pass
`,
tests:md`import random, itertools
V = lambda s: ("var", s)
def AND(*fs):
    out = fs[0]
    for f in fs[1:]: out = ("and", out, f)
    return out
def OR(*fs):
    out = fs[0]
    for f in fs[1:]: out = ("or", out, f)
    return out
P11, P12, P21, P22, P31, B11, B21 = map(V, ["P11", "P12", "P21", "P22", "P31", "B11", "B21"])
kb = AND(("not", P11), ("iff", B11, OR(P12, P21)), ("iff", B21, OR(P11, P22, P31)), ("not", B11), B21)
assert tt_entails(kb, ("not", P12)), "AIMA's wumpus world: no pit in [1,2]"
assert not tt_entails(kb, P22), "the KB does not tell you whether [2,2] has a pit"
assert tt_entails(kb, OR(P22, P31)), "but there is a pit in [2,2] or [3,1]"
assert pl_resolution(kb, ("not", P12)) and not pl_resolution(kb, P22) and pl_resolution(kb, OR(P22, P31))
rng = random.Random(4)
def rand_formula(d, syms):
    if d == 0 or rng.random() < 0.25: return V(rng.choice(syms))
    op = rng.choice(["not", "and", "or", "imp", "iff"])
    if op == "not": return ("not", rand_formula(d - 1, syms))
    return (op, rand_formula(d - 1, syms), rand_formula(d - 1, syms))
def cnf_eval(cnf, m):
    return all(any((not m[l[1:]]) if l.startswith("-") else m[l] for l in c) for c in cnf)
syms = ["A", "B", "C", "D"]
for _ in range(60):
    f = rand_formula(4, syms)
    cnf = to_cnf(f)
    assert all(isinstance(c, frozenset) for c in cnf), "to_cnf returns a list of frozensets of literals"
    for vals in itertools.product([False, True], repeat=4):
        m = dict(zip(syms, vals))
        assert cnf_eval(cnf, m) == evaluate(f, m), f"to_cnf changed the meaning of {f}"
for _ in range(40):
    k = rand_formula(3, syms[:3]); q = rand_formula(2, syms[:3])
    assert pl_resolution(k, q) == tt_entails(k, q), "resolution must agree with model checking (it is sound and complete)"
print("all good")
`,
solution:md`import itertools

def symbols(f):
    if f[0] == "var":
        return {f[1]}
    return set().union(*(symbols(g) for g in f[1:]))

def evaluate(f, m):
    op = f[0]
    if op == "var":
        return m[f[1]]
    if op == "not":
        return not evaluate(f[1], m)
    a, b = evaluate(f[1], m), evaluate(f[2], m)
    if op == "and":
        return a and b
    if op == "or":
        return a or b
    if op == "imp":
        return (not a) or b
    if op == "iff":
        return a == b
    raise ValueError(op)

def tt_entails(kb, q):
    syms = sorted(symbols(kb) | symbols(q))
    for vals in itertools.product([False, True], repeat=len(syms)):
        m = dict(zip(syms, vals))
        if evaluate(kb, m) and not evaluate(q, m):
            return False
    return True

def _elim(f):
    op = f[0]
    if op == "var":
        return f
    if op == "not":
        return ("not", _elim(f[1]))
    a, b = _elim(f[1]), _elim(f[2])
    if op == "imp":
        return ("or", ("not", a), b)
    if op == "iff":
        return ("and", ("or", ("not", a), b), ("or", ("not", b), a))
    return (op, a, b)

def _nnf(f):
    op = f[0]
    if op == "var":
        return f
    if op == "not":
        g = f[1]
        if g[0] == "var":
            return f
        if g[0] == "not":
            return _nnf(g[1])
        if g[0] == "and":
            return ("or", _nnf(("not", g[1])), _nnf(("not", g[2])))
        if g[0] == "or":
            return ("and", _nnf(("not", g[1])), _nnf(("not", g[2])))
    return (op, _nnf(f[1]), _nnf(f[2]))

def _clauses(f):
    op = f[0]
    if op == "var":
        return [frozenset([f[1]])]
    if op == "not":
        return [frozenset(["-" + f[1][1]])]
    if op == "and":
        return _clauses(f[1]) + _clauses(f[2])
    left, right = _clauses(f[1]), _clauses(f[2])
    return [a | b for a in left for b in right]

def neg(l):
    return l[1:] if l.startswith("-") else "-" + l

def to_cnf(f):
    out = set()
    for c in _clauses(_nnf(_elim(f))):
        if not any(neg(l) in c for l in c):
            out.add(c)
    return list(out)

def pl_resolution(kb, q):
    clauses = set(to_cnf(("and", kb, ("not", q))))
    while True:
        new = set()
        cl = list(clauses)
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                for l in cl[i]:
                    if neg(l) in cl[j]:
                        r = (cl[i] - {l}) | (cl[j] - {neg(l)})
                        if not r:
                            return True
                        if not any(neg(x) in r for x in r):
                            new.add(frozenset(r))
        if new <= clauses:
            return False
        clauses |= new
`}},
{id:"cai5",title:"Classical planning",
brief:md`
## Planning: search with a language of actions

A **planner** finds a sequence of actions that achieves a goal, given a description of the initial state, the goal, and the actions in a **factored** representation: states are sets of facts, and actions say which facts they require and which they change. Planning is search (module 1), but with a crucial difference: because the actions are described in a structured language rather than as a black-box successor function, a planner can **derive its own heuristics** from the problem description. Planning is how AI systems schedule spacecraft operations, manage logistics, control robots, and, increasingly, how agents built on language models break a task into steps.

## STRIPS

The classic representation is **STRIPS** (Fikes and Nilsson, 1971), from the Stanford Research Institute's Shakey robot project. A state is a set of ground facts, under the closed-world assumption that anything not listed is false. An action has:

- **preconditions**: facts that must hold for the action to be applicable;
- an **add list**: facts it makes true;
- a **delete list**: facts it makes false.

Applying action $a$ to state $s$ gives $(s\setminus\text{del}(a))\cup\text{add}(a)$. A goal is a set of facts, and any state containing them is a goal state. Modern planners use **PDDL**, the Planning Domain Definition Language, which extends STRIPS with typed parameters, conditional effects, numbers and time, and is the input language of the International Planning Competition.

:::example Blocks world and the Sussman anomaly
Blocks sit on a table or on each other, and a block can be moved only if nothing is on it. With facts $\text{On}(b, x)$, $\text{OnTable}(b)$ and $\text{Clear}(b)$, the action $\text{Move}(b, x, y)$ (from block $x$ to block $y$) has preconditions $\text{On}(b, x), \text{Clear}(b), \text{Clear}(y)$, adds $\text{On}(b, y), \text{Clear}(x)$, and deletes $\text{On}(b, x), \text{Clear}(y)$.

Start with C on A, and A and B on the table; the goal is A on B and B on C. Achieving the goals one at a time fails: putting A on B first requires clearing A, and then B can't be moved onto C without undoing A on B; putting B on C first buries C, which sits on A. The optimal plan interleaves the subgoals: move C to the table, B onto C, A onto B. This example, found by Gerald Sussman in 1975, showed that early planners which achieved goals independently and in sequence were incomplete.
:::

## Planning as heuristic search

For decades, planning was dominated by specialised algorithms (partial-order planning, Graphplan, SAT encodings). Since about 2000, the best general-purpose planners have been **forward state-space search with automatically derived heuristics** (Bonet and Geffner's HSP, Hoffmann's FF, and Fast Downward). The key idea is **delete relaxation**: ignore every action's delete list. In the relaxed problem, facts once achieved stay true forever, so a fact's cost can be computed by a fixpoint:
$$\text{cost}(f) = 0\text{ if }f\in s,\qquad\text{cost}(f) = \min_{a: f\in\text{add}(a)}\Big(1 + \text{combine}_{p\in\text{pre}(a)}\text{cost}(p)\Big).$$
Two ways to combine the costs of an action's preconditions, and of the goal's facts, give two classic heuristics:

- **$h_{\max}$** takes the maximum: the cost of the hardest precondition. It is **admissible**, because any real plan must achieve the hardest fact, and it never costs less than the relaxed plan. But it is usually weak.
- **$h_{\text{add}}$** takes the sum. It counts shared work twice, so it is **not admissible**, but it is far more informative and guides greedy search very well in practice.

FF's heuristic extracts an actual relaxed plan and counts its actions, a compromise between the two. Optimal planners use admissible heuristics with A\*; satisficing planners use informative ones with greedy or weighted search.

:::check In the Sussman anomaly, $h_{\max} = 2$ and $h_{\text{add}} = 3$ for the initial state. Why does $h_{\max}$ underestimate?
Each goal fact is cheap on its own in the relaxed problem: $\text{On}(B, C)$ costs 1 (C is clear in the initial state and B is clear, so B moves at once), and $\text{On}(A, B)$ costs 2 (first move C off A, then A onto B). $h_{\max}$ reports the larger, 2. The true cost is 3 because achieving both requires all three moves, which $h_{\max}$, by looking only at the hardest single fact, cannot see. Here $h_{\text{add}} = 1 + 2 = 3$ happens to be exact.
:::

## Hardness

Deciding whether a STRIPS problem has a plan is **PSPACE-complete** (Bylander, 1994): harder, in all likelihood, than NP-complete problems, because optimal plans can be exponentially long. (The Towers of Hanoi with $n$ disks needs $2^n - 1$ moves.) Particular domains are easier: blocks world without optimality is solvable in polynomial time (put everything on the table, then build the goal towers), but finding an *optimal* blocks-world plan is NP-hard (Gupta and Nau, 1992). Heuristic search succeeds in practice for the same reason SAT solvers do: real problems have structure.

:::pitfall Language models are not planners by default
Benchmarks built from blocks world and other PDDL domains (for instance Valmeekam et al.'s PlanBench, 2023) showed that large language models, asked to write plans directly, often produce plans that violate preconditions or fail to reach the goal, especially when the domain's names are obfuscated so that memorised examples don't help. Reasoning-trained models do much better, but the robust pattern in deployed systems is to pair a language model with a verifier: have it propose plans, or translate a request into PDDL, and let a classical planner or plan checker guarantee validity. The simulation in this lab's tests is exactly such a checker.
:::

## Beyond classical planning

Classical planning assumes a fully observable, deterministic world with known actions. Relaxing each assumption leads to a different field: **Markov decision processes** for stochastic outcomes, **POMDPs** for partial observability, **reinforcement learning** when the model is unknown, and **hierarchical task networks** when plans are built by refining abstract tasks, as human planners do. All of them appear later in this curriculum; classical planning is where the ideas of state, action, goal and heuristic are cleanest.

## In the lab

You will implement STRIPS state progression, $h_{\max}$ and $h_{\text{add}}$ by fixpoint iteration, and A\* over plans, then generate a blocks-world domain. The tests solve the Sussman anomaly optimally, verify $h_{\max}$'s admissibility and A\*'s optimality against breadth-first search on random problems, and validate every plan by simulation.
`,
read:[
{min:240,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 11 (automated planning)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:90,t:"Bonet and Geffner, Planning as Heuristic Search (2001)",u:"https://doi.org/10.1016/S0004-3702(01)00108-4",req:true,note:"Where h_max and h_add come from."},
{min:90,t:"Hoffmann and Nebel, The FF Planning System: Fast Plan Generation Through Heuristic Search (2001)",u:"https://doi.org/10.1613/jair.855",req:false},
{min:60,t:"Valmeekam et al., PlanBench: An Extensible Benchmark for Evaluating Large Language Models on Planning and Reasoning about Change (2023)",u:"https://arxiv.org/abs/2206.10498",req:false}],
ex:[
{t:"num",q:md`How many moves does an optimal solution to the Towers of Hanoi with 10 disks take?`,a:1023,tol:0,why:md`$2^{10} - 1 = 1023$. Optimal plans can be exponentially long in the size of the problem description, one reason planning is PSPACE-complete.`},
{t:"mc",q:md`Which delete-relaxation heuristic is admissible?`,o:[md`$h_{\max}$`,md`$h_{\text{add}}$`,"Both","Neither"],a:0,why:md`$h_{\max}$ charges only for the most expensive precondition or goal, which any real plan must also pay for. $h_{\text{add}}$ counts shared subgoals more than once and can overestimate.`},
{t:"num",q:md`In the blocks world of the lab, how many ground actions are there with 4 blocks?`,a:48,tol:0,why:md`$n(n-1) = 12$ moves from a block to the table, 12 from the table to a block, and $n(n-1)(n-2) = 24$ from one block to another: 48.`},
{t:"num",q:md`A STRIPS action has preconditions $\{a, b\}$, add list $\{c\}$ and delete list $\{a\}$. Applied to the state $\{a, b, d\}$, how many facts does the resulting state contain?`,a:3,tol:0,why:md`$(\{a, b, d\}\setminus\{a\})\cup\{c\} = \{b, c, d\}$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Deciding whether a STRIPS planning problem has a solution is PSPACE-complete","Finding an optimal blocks-world plan is NP-hard","The Sussman anomaly shows that solving goals one at a time, in sequence, can fail","Ignoring delete lists makes a problem harder","PDDL extends STRIPS with features such as typed parameters and conditional effects"],a:[0,1,2,4],why:md`Ignoring delete lists relaxes the problem, making it easier, which is why relaxed costs give heuristics.`},
{t:"proof",q:md`Define $h_{\max}$ by the fixpoint $\text{cost}(f) = 0$ for $f\in s$ and $\text{cost}(f) = \min_{a: f\in\text{add}(a)}\big(1 + \max_{p\in\text{pre}(a)}\text{cost}(p)\big)$, and $h_{\max}(s) = \max_{g\in G}\text{cost}(g)$. Prove that $h_{\max}(s)$ is at most the length of any plan from $s$ that achieves goal $G$.`,sol:md`Fix a valid plan $a_1, \ldots, a_k$ from $s$, with states $s_0 = s, s_1, \ldots, s_k$. For a fact $f$ that holds in some $s_i$, let $t(f)$ be the first index with $f\in s_{t(f)}$. We show $\text{cost}(f)\le t(f)$ by strong induction on $t(f)$.

If $t(f) = 0$, then $f\in s$ and $\text{cost}(f) = 0$.

If $t(f) = i > 0$, then $f$ was added by $a_i$, so $f\in\text{add}(a_i)$, and $a_i$ was applicable in $s_{i-1}$, so every precondition $p$ of $a_i$ holds in $s_{i-1}$ and has $t(p)\le i - 1$. By induction, $\text{cost}(p)\le i - 1$. The fixpoint definition then gives
$$\text{cost}(f)\le1 + \max_{p\in\text{pre}(a_i)}\text{cost}(p)\le1 + (i - 1) = i.$$
Every goal fact $g$ holds in $s_k$, so $t(g)\le k$ and $\text{cost}(g)\le k$. Taking the maximum over $G$ gives $h_{\max}(s)\le k$. ∎`}
],
lab:{title:"Lab: STRIPS, delete-relaxation heuristics and A*",pkgs:[],
prompt:md`A state is a \`frozenset\` of facts (tuples). An action is a tuple \`(name, pre, add, delete)\` whose last three entries are frozensets.

1. \`applicable(state, a)\` and \`apply(state, a)\`.
2. \`relaxed_costs(state, actions, combine)\`: the delete-relaxation fixpoint from the briefing, where \`combine\` maps a list of precondition costs to one number (use \`max\` or \`sum\`, with 0 for an empty list). Return a dict from reachable facts to costs.
3. \`h_max(state, goal, actions)\` and \`h_add(state, goal, actions)\`, returning \`inf\` if a goal fact is unreachable.
4. \`plan(init, goal, actions, h, weight=1.0)\`: A* with $f = g + w\cdot h$, unit action costs. Return the list of action names, or \`None\`.
5. \`blocks_actions(blocks)\`: all ground actions named \`move(b,x,table)\`, \`move(b,table,x)\` and \`move(b,x,y)\`, using facts \`("on", b, x)\`, \`("ontable", b)\` and \`("clear", b)\`, as in the briefing.`,
starter:md`import heapq, itertools

def applicable(state, a):
    pass

def apply(state, a):
    pass

def relaxed_costs(state, actions, combine):
    pass

def h_max(state, goal, actions):
    pass

def h_add(state, goal, actions):
    pass

def plan(init, goal, actions, h, weight=1.0):
    pass

def blocks_actions(blocks):
    pass
`,
tests:md`import random
from collections import deque
assert len(blocks_actions(["A", "B", "C"])) == 18, "3 blocks: 6 moves to the table, 6 from the table, 6 between blocks"
def simulate(init, goal, acts, p):
    by = {a[0]: a for a in acts}
    s = frozenset(init)
    for name in p:
        a = by[name]
        assert applicable(s, a), f"{name} is not applicable"
        s = frozenset(apply(s, a))
    assert goal <= s, "the plan does not reach the goal"
def bfs_len(init, goal, acts):
    s0 = frozenset(init); seen = {s0: 0}; q = deque([s0])
    while q:
        s = q.popleft()
        if goal <= s: return seen[s]
        for a in acts:
            if applicable(s, a):
                t = frozenset(apply(s, a))
                if t not in seen: seen[t] = seen[s] + 1; q.append(t)
acts = blocks_actions(["A", "B", "C"])
init = {("on", "C", "A"), ("ontable", "A"), ("ontable", "B"), ("clear", "C"), ("clear", "B")}
goal = frozenset({("on", "A", "B"), ("on", "B", "C")})
assert h_max(frozenset(init), goal, acts) == 2 and h_add(frozenset(init), goal, acts) == 3
p = plan(init, goal, acts, h_max)
simulate(init, goal, acts, p)
assert len(p) == 3, "the Sussman anomaly takes 3 moves"
rng = random.Random(5)
B4 = ["A", "B", "C", "D"]; acts4 = blocks_actions(B4)
def random_state():
    bl = B4[:]; rng.shuffle(bl); s = set(); towers = [[]]
    for b in bl:
        if towers[-1] and rng.random() < 0.4: towers.append([])
        towers[-1].append(b)
    for t in towers:
        if not t: continue
        s.add(("ontable", t[0])); s.add(("clear", t[-1]))
        for x, y in zip(t, t[1:]): s.add(("on", y, x))
    return s
for _ in range(8):
    i, gstate = random_state(), random_state()
    goal = frozenset(f for f in gstate if f[0] == "on")
    if not goal: continue
    true = bfs_len(i, goal, acts4)
    hm = h_max(frozenset(i), goal, acts4); ha = h_add(frozenset(i), goal, acts4)
    assert hm <= true, "h_max must be admissible"
    assert ha >= hm, "h_add is never below h_max"
    p = plan(i, goal, acts4, h_max)
    simulate(i, goal, acts4, p)
    assert len(p) == true, "A* with the admissible h_max must find an optimal plan"
bl = ["A", "B", "C", "D", "E", "F"]
acts6 = blocks_actions(bl)
init = {("ontable", "A"), ("clear", "F")} | {("on", bl[k + 1], bl[k]) for k in range(5)}
goal = frozenset({("on", bl[k], bl[k + 1]) for k in range(5)})
p = plan(init, goal, acts6, h_add)
simulate(init, goal, acts6, p)
print("all good")
`,
solution:md`import heapq, itertools

def applicable(state, a):
    return a[1] <= state

def apply(state, a):
    return (state - a[3]) | a[2]

def relaxed_costs(state, actions, combine):
    cost = {f: 0 for f in state}
    changed = True
    while changed:
        changed = False
        for name, pre, add, dele in actions:
            if all(p in cost for p in pre):
                c = 1 + combine([cost[p] for p in pre])
                for f in add:
                    if c < cost.get(f, float("inf")):
                        cost[f] = c
                        changed = True
    return cost

def h_max(state, goal, actions):
    cost = relaxed_costs(state, actions, lambda xs: max(xs, default=0))
    return max((cost.get(g, float("inf")) for g in goal), default=0)

def h_add(state, goal, actions):
    cost = relaxed_costs(state, actions, lambda xs: sum(xs))
    return sum(cost.get(g, float("inf")) for g in goal)

def plan(init, goal, actions, h, weight=1.0):
    tie = itertools.count()
    start = frozenset(init)
    g = {start: 0}
    parent = {start: None}
    pq = [(weight * h(start, goal, actions), next(tie), start)]
    while pq:
        _, _, s = heapq.heappop(pq)
        if goal <= s:
            out = []
            while parent[s] is not None:
                s, name = parent[s]
                out.append(name)
            return out[::-1]
        for a in actions:
            if applicable(s, a):
                t = frozenset(apply(s, a))
                if t not in g or g[s] + 1 < g[t]:
                    g[t] = g[s] + 1
                    parent[t] = (s, a[0])
                    hv = h(t, goal, actions)
                    if hv < float("inf"):
                        heapq.heappush(pq, (g[t] + weight * hv, next(tie), t))
    return None

def blocks_actions(blocks):
    acts = []
    for b in blocks:
        for x in blocks:
            if x == b:
                continue
            acts.append((f"move({b},{x},table)", frozenset({("on", b, x), ("clear", b)}),
                         frozenset({("ontable", b), ("clear", x)}), frozenset({("on", b, x)})))
            acts.append((f"move({b},table,{x})", frozenset({("ontable", b), ("clear", b), ("clear", x)}),
                         frozenset({("on", b, x)}), frozenset({("ontable", b), ("clear", x)})))
            for y in blocks:
                if y in (b, x):
                    continue
                acts.append((f"move({b},{x},{y})", frozenset({("on", b, x), ("clear", b), ("clear", y)}),
                             frozenset({("on", b, y), ("clear", x)}), frozenset({("on", b, x), ("clear", y)})))
    return acts
`}},
{id:"cai6",title:"History, philosophy and the arguments about intelligence",
brief:md`
## Why study the history

AI has been declared solved, and declared dead, several times. Each time, the confident predictions came from smart people extrapolating from real successes. Knowing the history doesn't tell you what will happen next, but it does teach you which questions to ask about a claim: what was actually demonstrated, on what benchmark, with how much engineering, and what failed quietly. This module covers the field's founding questions, its main paradigms, and the arguments about what intelligence is that are still unresolved.

## Founding questions (1943–1956)

- **McCulloch and Pitts (1943)** modelled neurons as threshold logic units and showed that networks of them can compute any logical function. This is the root of neural networks.
- **Turing (1950)**, in *Computing Machinery and Intelligence*, replaced the question "Can machines think?" with the **imitation game**: can a machine converse so that an interrogator cannot reliably tell it from a person? He answered nine objections, from theology to "Lady Lovelace's objection" that machines only do what they're told, and proposed that the route to intelligence was a **child machine** that learns. The paper is short and still worth reading in full.
- **The Dartmouth workshop (1956)**, proposed by McCarthy, Minsky, Rochester and Shannon, coined the term *artificial intelligence*. Its proposal conjectured that every aspect of learning and intelligence could in principle be described precisely enough for a machine to simulate it, and that a significant advance could be made in one summer.

## Symbolic AI and its limits (1956–1990)

Early programs were dazzling. Newell, Shaw and Simon's **Logic Theorist** (1956) proved theorems from *Principia Mathematica*; their **General Problem Solver** used means–ends analysis; Samuel's checkers program learned to beat its creator. Simon and Newell predicted in 1958 that within ten years a computer would be world chess champion. (It took nearly forty.)

The first **AI winter** followed in the 1970s. Programs that worked on toy problems failed to scale: **combinatorial explosion** (module 1's exponential trees) defeated naive search, and the 1973 **Lighthill report** led the UK to cut AI funding. Minsky and Papert's *Perceptrons* (1969) proved that single-layer perceptrons cannot compute functions like XOR, and the field largely abandoned neural networks for over a decade, although the limitation did not apply to multi-layer networks.

The 1980s brought **expert systems**: hand-built rule bases capturing a specialist's knowledge. MYCIN diagnosed blood infections about as well as specialists; XCON configured computer orders for DEC and saved millions a year. The boom collapsed in the late 1980s (the second winter) because knowledge bases were expensive to build, brittle outside their narrow domain, and impossible to maintain: the **knowledge acquisition bottleneck**.

## Statistical and connectionist AI (1986–2012)

Two currents rose instead. **Probabilistic reasoning** (Pearl's *Probabilistic Reasoning in Intelligent Systems*, 1988) gave AI a principled way to handle uncertainty, and is the subject of the next course. **Machine learning** replaced hand-written rules with models estimated from data: decision trees, support vector machines, ensembles. Backpropagation was popularised by Rumelhart, Hinton and Williams (1986), and LeCun's convolutional networks read cheques in the 1990s, but neural networks were overshadowed until data and compute caught up.

## Deep learning and scale (2012–)

In 2012, AlexNet (Krizhevsky, Sutskever and Hinton) won the ImageNet challenge by a huge margin using a GPU-trained convolutional network, and deep learning swept speech, vision and translation within five years. The transformer (Vaswani et al., 2017) and the discovery that language-model loss improves predictably with scale (Kaplan et al., 2020; Hoffmann et al., 2022) led to GPT-3 (2020), ChatGPT (2022) and today's frontier models, trained with reinforcement learning to reason and act as agents. The Abyssal and Hadal zones of this curriculum cover that era in depth.

:::example The bitter lesson
Rich Sutton's 2019 essay *The Bitter Lesson* argues that the biggest lesson of 70 years of AI research is that "general methods that leverage computation are ultimately the most effective, and by a large margin". Chess fell to search, Go to search and learning, speech and vision to learning from data, each time defeating approaches that encoded human knowledge about the domain. The counterargument is that the winning methods still embody hard-won structure: convolution, attention, tree search and the training objectives were all human insights. A useful reading is that knowledge should be built into *methods that scale* (architectures, objectives, search procedures), not into hand-written content.
:::

## The arguments that remain open

**Can a machine understand?** Searle's **Chinese room** (1980) imagines a person who follows rules to manipulate Chinese symbols, producing fluent answers without understanding Chinese, and argues that programs manipulate syntax without semantics. The *systems reply* holds that the whole system (person plus rulebook) understands. The argument is now posed about language models: Bender and Koller's (2020) argument that meaning cannot be learned from form alone, against evidence from interpretability (Abyssal and Hadal zones) that models build structured internal world representations.

**Is the Turing test the right goal?** Large language models now hold conversations that people often cannot reliably distinguish from human ones, yet few researchers think the question of machine intelligence is settled. The test measured *indistinguishability in conversation*, which turns out to be separable from reliability, grounding, and the capacity to act competently in the world.

**What is intelligence for an AI system?** Russell and Norvig define the goal as **rational agents** that do the right thing given their information. Russell's later work (*Human Compatible*, 2019) argues that the standard model, where machines optimise a fixed objective given to them, is itself dangerous when objectives are mis-specified, and proposes machines that are uncertain about human preferences. That question opens the safety and alignment course at the end of this curriculum.

:::pitfall Benchmarks are not abilities
Every era of AI has produced systems that reached human-level scores on a benchmark without the general ability the benchmark was meant to measure. Expert systems excelled inside their rule bases; ImageNet classifiers fail on images with small, structured changes; language models have scored highly on exam questions that appeared in their training data. When you read a claim of a breakthrough, ask what the benchmark actually tests, whether the test data could have leaked into training, and what happens just outside its distribution.
:::

:::check Which limitation did Minsky and Papert prove, and why did it not doom neural networks?
They proved that a single-layer perceptron cannot represent functions that are not linearly separable, such as XOR or connectedness of a figure. A network with a hidden layer can represent XOR, and backpropagation (popularised in 1986) gave a way to train such networks. The proof was correct; its interpretation as a verdict on neural networks in general was not.
:::

## In this module

There is no lab. Read Turing's paper, Sutton's essay, and the history chapter of AIMA, then work the problem set, whose proof question asks you to show the XOR result above.
`,
read:[
{min:75,t:"Turing, Computing Machinery and Intelligence (1950)",u:"https://doi.org/10.1093/mind/LIX.236.433",req:true,note:"Read all of it, including the nine objections."},
{min:15,t:"Rich Sutton, The Bitter Lesson (2019)",u:"http://www.incompleteideas.net/IncIdeas/BitterLesson.html",req:true},
{min:180,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 1 and ch. 27 (introduction and history; philosophy, ethics and safety of AI)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:60,t:"Searle, Minds, Brains, and Programs (1980)",u:"https://doi.org/10.1017/S0140525X00005756",req:false,note:"The Chinese room argument, published with replies from 27 critics."},
{min:45,t:"Bender and Koller, Climbing towards NLU: On Meaning, Form, and Understanding in the Age of Data (2020)",u:"https://aclanthology.org/2020.acl-main.463/",req:false}],
ex:[
{t:"mc",q:md`What did Turing propose in place of the question "Can machines think?"`,o:["Whether a machine can play the imitation game well enough that an interrogator cannot reliably tell it from a human","Whether a machine can prove mathematical theorems","Whether a machine can beat a human at chess","Whether a machine has conscious experiences"],a:0,why:md`Turing replaced an ill-defined question with an operational test, and devoted most of the paper to objections to it.`},
{t:"mc",q:md`What did Minsky and Papert's *Perceptrons* (1969) prove?`,o:["Single-layer perceptrons cannot represent functions that are not linearly separable, such as XOR","Multi-layer networks cannot be trained","Neural networks cannot approximate continuous functions","The perceptron learning rule never converges"],a:0,why:md`The result concerns single-layer networks. The perceptron rule does converge whenever the data are linearly separable (Novikoff, 1962).`},
{t:"mc",q:md`What was the main reason the expert-systems boom of the 1980s collapsed?`,o:["Knowledge bases were expensive to build and maintain, and brittle outside their narrow domains","Computers were too slow to run rule-based inference","Expert systems were never used commercially","They were replaced by deep neural networks"],a:0,why:md`Systems such as XCON were commercially valuable, but the knowledge acquisition bottleneck and brittleness made them hard to extend and maintain. Deep learning arrived two decades later.`},
{t:"mc",q:md`What is the central claim of Sutton's *The Bitter Lesson*?`,o:["General methods that scale with computation, such as search and learning, ultimately beat methods that build in human knowledge of the domain","Neural networks will never match symbolic AI","Progress in AI comes mainly from better handcrafted features","AI research should stop using benchmarks"],a:0,why:md`Sutton draws on chess, Go, speech and vision, where methods that leveraged computation won over approaches encoding human domain knowledge.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The term artificial intelligence was coined for the 1956 Dartmouth workshop","AlexNet won the 2012 ImageNet challenge with a GPU-trained convolutional network","Backpropagation was popularised by Rumelhart, Hinton and Williams in 1986","IBM's Deep Blue defeated Garry Kasparov in a match in 1997","Expert systems learned their rules automatically from large datasets"],a:[0,1,2,3],why:md`Expert systems' rules were written by knowledge engineers interviewing human experts, which is exactly what made them expensive.`},
{t:"proof",q:md`A perceptron outputs 1 if $w_1x_1 + w_2x_2 + b > 0$ and 0 otherwise. Prove that no choice of $w_1, w_2, b$ computes XOR on $\{0, 1\}^2$.`,sol:md`Suppose a perceptron computes XOR. Then:
- $(0, 0)\mapsto0$: $b\le0$.
- $(1, 1)\mapsto0$: $w_1 + w_2 + b\le0$.
- $(1, 0)\mapsto1$: $w_1 + b > 0$.
- $(0, 1)\mapsto1$: $w_2 + b > 0$.

Adding the last two gives $w_1 + w_2 + 2b > 0$. Adding the first two gives $w_1 + w_2 + 2b\le0$. That's a contradiction, so no such perceptron exists. Geometrically, the points with output 1 and output 0 lie on the two diagonals of the square, and no line separates them. A network with one hidden layer computes XOR, for example as $\text{OR}(x_1, x_2)\wedge\neg\text{AND}(x_1, x_2)$. ∎`}
]}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`How many proper 3-colourings does a path of 4 vertices have?`,a:24,tol:0,why:md`3 choices for the first vertex and 2 for each of the next three: $3\cdot2^3 = 24$.`},
{t:"num",q:md`MAX chooses between two chance nodes. The first gives 5 or 9 with probability ½ each; the second gives 2 or 14 with probability ½ each. What is the expectimax value of the root?`,a:8,tol:0,why:md`The chance nodes are worth 7 and 8, so MAX chooses the second, worth 8. (Minimax, treating the chance nodes as MIN, would choose the first, worth 5.)`},
{t:"mc",q:md`Which uninformed search algorithm is complete and optimal for unit step costs while using memory linear in the depth of the solution?`,o:["Iterative deepening search","Breadth-first search","Depth-first search","Greedy best-first search"],a:0,why:md`Breadth-first search is complete and optimal for unit costs but needs exponential memory; depth-first search uses linear memory but is neither.`},
{t:"num",q:md`What is the Manhattan-distance heuristic of the 8-puzzle state (1, 2, 3, 4, 5, 6, blank, 7, 8) for the goal (1, 2, 3, 4, 5, 6, 7, 8, blank)?`,a:2,tol:0,why:md`Tiles 7 and 8 are each one square left of their goal squares. The true distance is also 2.`},
{t:"mc",q:md`Variables $X, Y, Z$ have domains $\{1, 2\}$ and pairwise $\ne$ constraints. What does AC-3 do?`,o:["It removes nothing, yet the problem has no solution","It empties a domain and reports failure","It reduces each domain to one value","It finds a solution"],a:0,why:md`Every value of each variable is supported by the other value of each neighbour, so every arc is consistent. Arc consistency cannot see that three variables need three colours.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A* with an admissible heuristic that may be inconsistent is optimal if it reopens nodes when a cheaper path is found","Monte Carlo tree search requires a handcrafted evaluation function","Resolution can prove entailment in propositional logic by deriving the empty clause from KB ∧ ¬α","h_add is admissible","Min-conflicts solves very large n-queens problems in a number of steps roughly independent of n"],a:[0,2,4],why:md`MCTS estimates values by simulation, which is why it succeeded in Go. $h_{\text{add}}$ double-counts shared subgoals.`},
{t:"num",q:md`In UCT with $c = 1$, what is the exploration term for a child visited 10 times whose parent has 1000 visits? (3 decimal places)`,a:0.831129,tol:1e-3,why:md`$\sqrt{\ln1000/10} = \sqrt{0.6908}\approx0.831$.`},
{t:"proof",q:md`Let $h$ be consistent: $h(n)\le c(n, n') + h(n')$ for every action from $n$ to $n'$. With $f(n) = g(n) + h(n)$, prove that $f$ is non-decreasing along every path, and explain why this means A\* graph search expands nodes in non-decreasing order of $f$.`,sol:md`Let $n'$ be reached from $n$ by an action of cost $c$, so $g(n') = g(n) + c$ along this path. Then
$$f(n') = g(n) + c + h(n')\ge g(n) + h(n) = f(n),$$
using $c + h(n')\ge h(n)$, which is consistency. By induction, $f$ is non-decreasing along every path.

A\* always expands a frontier node of minimum $f$. Suppose it expands $n$ with value $f(n)$ and later expands $m$. Either $m$ was already on the frontier when $n$ was expanded, in which case $f(m)\ge f(n)$ because $n$ was chosen as a minimum; or $m$ was generated afterwards, as a descendant of some node expanded at or after $n$, in which case $f(m)$ is at least that ancestor's $f$ value, by the first part, and by induction on the expansion order that ancestor's value is at least $f(n)$. Either way $f(m)\ge f(n)$, so the expansion order is non-decreasing in $f$. Consequently, the first time the goal is expanded, every node with smaller $f$ has already been expanded, and since $h(\text{goal}) = 0$, its cost $g = f$ is optimal. ∎`}
]},
project:{hours:14,title:"A game-playing agent, measured properly",
brief:md`Build two competing agents for Connect Four (or another two-player game of similar size, such as Othello on a 6×6 board), and run a tournament that measures their strength with statistical care.

**Requirements**

1. **Rules engine.** A fast, tested implementation of the game: legal moves, terminal detection, and an efficient state representation (bitboards are worth learning). Include tests for every winning direction and for draws.
2. **Agent A: alpha-beta.** Iterative deepening, a transposition table keyed by a Zobrist hash, move ordering from the previous iteration and from killer moves, and a handcrafted evaluation function. Report nodes per second and the depth reached in one second per move, with and without each enhancement.
3. **Agent B: MCTS.** UCT with random rollouts, then an improved version with a heuristic rollout policy or a small learned value function. Tune $c$.
4. **Tournament.** Play at least 400 games between every pair of agents (including a random baseline) at a fixed time per move, alternating colours. Estimate Elo ratings with confidence intervals (bootstrap the games, DE 201), and report the first-player advantage.
5. **Analysis.** Find positions where the agents disagree, and use a deep alpha-beta search (or the known solution: Connect Four on the standard board is a first-player win) as ground truth to say which agent was right. Relate the failure modes to the briefing (tactical traps for MCTS, horizon effects for alpha-beta).

**Write-up (three pages):** the engine's design, the enhancement measurements, the tournament results with uncertainty, and the analysis of disagreements.`,
rubric:["Correct, tested rules engine with an efficient representation","Alpha-beta with iterative deepening, transposition table and move ordering, each measured","UCT agent with a tuned exploration constant and one improvement","At least 400 games per pairing, with Elo and confidence intervals","Disagreement positions checked against deep search","Failure modes connected to the theory"]}
});
