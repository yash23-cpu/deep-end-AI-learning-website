import sys; sys.path.insert(0,'/tmp/gen')
from common import *
LABDIR[0]='/tmp/cailab'
AIMA="https://aima.cs.berkeley.edu/"
CS188="https://inst.eecs.berkeley.edu/~cs188/"
mods=[]
mods.append(r'''{id:"cai1",title:"Search: uninformed, heuristic and local",
brief:md`x`,
'''+reads(
rd(300,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 3 (solving problems by searching)",AIMA,True,"Read 3.5–3.6 on A* and heuristics twice. Do exercises 3.27 and 3.32 (or their equivalents in your edition)."),
rd(180,"UC Berkeley CS188, lectures on uninformed search, A* search and heuristics",CS188,True,"The Pacman projects are excellent extra practice."),
rd(60,"Hart, Nilsson and Raphael, A Formal Basis for the Heuristic Determination of Minimum Cost Paths (1968)","https://doi.org/10.1109/TSSC.1968.300136",False,"The original A* paper."),
rd(60,"Korf, Depth-First Iterative-Deepening: An Optimal Admissible Tree Search (1985)","https://doi.org/10.1016/0004-3702(85)90084-0",False))+r'''ex:[
{t:"num",q:md`How many states of the 8-puzzle are reachable from a given state?`,a:181440,tol:0,why:md`$9!/2 = 181{,}440$. Every move preserves a parity invariant, which splits the $9!$ arrangements into two halves that cannot reach each other.`},
{t:"mc",q:md`When should uniform-cost search stop?`,o:["When a goal node is removed from the frontier for expansion","When a goal node is first generated","When the frontier contains a goal","After a fixed number of expansions"],a:0,why:md`A goal can be generated first along an expensive path and later reached more cheaply. Only when it is popped, with the smallest path cost on the frontier, is its cost known to be optimal.`},
{t:"num",q:md`Iterative deepening on a tree with branching factor 10 finds a goal at depth 4. How many nodes does it generate in total, not counting the root?`,a:12340,tol:0,why:md`Level $i$ is generated $5 - i$ times: $4\cdot10 + 3\cdot100 + 2\cdot1000 + 1\cdot10^4 = 12{,}340$, against $11{,}110$ for breadth-first search.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The maximum of two admissible heuristics is admissible","A consistent heuristic that is zero at goals is admissible","The sum of two admissible heuristics is admissible","Greedy best-first search returns optimal solutions","A* with h = 0 everywhere behaves like uniform-cost search"],a:[0,1,4],why:md`The sum can overestimate (both heuristics equal 1 one move from the goal). Greedy search ignores the path cost, so it can return a longer solution.`},
{t:"num",q:md`With the goal (1, 2, 3, 4, 5, 6, 7, 8, blank) laid out row by row, what is the Manhattan-distance heuristic of the state (7, 2, 4, 5, blank, 6, 8, 3, 1)?`,a:14,tol:0,why:md`Summing each tile's row and column distance from its goal square: tile 1 is 4 away, 2 is 0, 3 is 3, 4 is 3, 5 is 1, 6 is 0, 7 is 2 and 8 is 1, a total of 14.`},
{t:"proof",q:md`A heuristic is consistent if $h(n)\le c(n, n') + h(n')$ for every action from $n$ to $n'$, and $h(g) = 0$ for every goal $g$. Prove that a consistent heuristic is admissible: $h(n)\le h^\ast(n)$, the cost of an optimal path from $n$ to a goal.`,sol:md`If no goal is reachable from $n$, then $h^\ast(n) = \infty$ and the claim holds. Otherwise, let $n = n_0, n_1, \ldots, n_k = g$ be an optimal path to a goal, with step costs $c_i = c(n_{i-1}, n_i)$, so $h^\ast(n) = \sum_ic_i$. We prove $h(n_i)\le\sum_{j>i}c_j$ by induction on $k - i$. For $i = k$, $h(n_k) = h(g) = 0$. For $i < k$, consistency and the induction hypothesis give
$$h(n_i)\le c_{i+1} + h(n_{i+1})\le c_{i+1} + \sum_{j>i+1}c_j = \sum_{j>i}c_j.$$
At $i = 0$ this is $h(n)\le h^\ast(n)$. ∎`}
],
'''+lab("Lab: A* and the 8-puzzle",r'''1. \`astar(start, is_goal, successors, h)\`: \`successors(s)\` returns a list of \`(next_state, cost)\` pairs, and states are hashable. Return \`(path, cost, expanded)\`, where \`path\` is the list of states from start to goal, and \`expanded\` counts the states you expanded. Keep the best known $g$ for each state, and skip stale entries popped from the heap. Return \`(None, inf, expanded)\` if there is no solution.
2. 8-puzzle states are tuples of 9 numbers read row by row, with 0 for the blank and goal \`GOAL\`. Write \`puzzle_moves(s)\` (slide a neighbouring tile into the blank, cost 1), \`misplaced(s)\` (tiles, not the blank, out of place) and \`manhattan(s)\`.

The tests compare with breadth-first search, check that every heuristic value is admissible, and require Manhattan distance to expand fewer nodes in total.''',"cai1_sol.py","cai1_test.py",pkgs=())+r'''},''')
mods.append(r'''{id:"cai2",title:"Adversarial search: minimax, alpha-beta and Monte Carlo tree search",
brief:md`x`,
'''+reads(
rd(240,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 5 (adversarial search and games)",AIMA,True),
rd(90,"Silver et al., Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm (AlphaZero, 2017)","https://arxiv.org/abs/1712.01815",True,"How MCTS, a policy network and a value network replace handcrafted evaluation."),
rd(60,"Kocsis and Szepesvári, Bandit Based Monte-Carlo Planning (2006)","https://doi.org/10.1007/11871842_29",False,"The UCT algorithm and its convergence proof."),
rd(90,"Knuth and Moore, An Analysis of Alpha-Beta Pruning (1975)","https://doi.org/10.1016/0004-3702(75)90019-3",False))+r'''ex:[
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
'''+lab("Lab: minimax, alpha-beta and MCTS for tic-tac-toe",r'''Boards are tuples of 9 strings (\`"X"\`, \`"O"\` or \`" "\`), read row by row. Utilities are from X's point of view: $+1$, $0$ or $-1$.

1. \`winner(b)\` (using the 8 \`LINES\`), \`moves(b)\` (indices of empty squares, ascending), \`play(b, i, p)\`, \`other(p)\`, and \`terminal_value(b)\`, which returns the utility for a finished game and \`None\` otherwise.
2. \`minimax(b, p)\`: return \`(value, nodes)\` where \`nodes\` counts every position visited, including \`b\` and terminal positions.
3. \`alphabeta(b, p)\`: the same, with pruning, trying moves in index order.
4. \`mcts_move(b, p, iters=2000, seed=0, c=1.4)\`: UCT with random rollouts using \`random.Random(seed)\`. Return the index of the root move with the most visits.''',"cai2_sol.py","cai2_test.py",pkgs=())+r'''},''')
mods.append(r'''{id:"cai3",title:"Constraint satisfaction and local search",
brief:md`x`,
'''+reads(
rd(240,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 6 (constraint satisfaction problems)",AIMA,True),
rd(90,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., section 4.1 (local search and optimisation problems)",AIMA,True),
rd(45,"Peter Norvig, Solving Every Sudoku Puzzle","https://norvig.com/sudoku.html",True,"Constraint propagation and search in about a page of Python."),
rd(60,"Minton et al., Minimizing Conflicts: A Heuristic Repair Method for Constraint Satisfaction and Scheduling Problems (1992)","https://doi.org/10.1016/0004-3702(92)90007-K",False))+r'''ex:[
{t:"num",q:md`How many other cells does each Sudoku cell share a constraint with?`,a:20,tol:0,why:md`8 in its row, 8 in its column, and 4 more in its box that are not in its row or column.`},
{t:"mc",q:md`Which variable does the minimum-remaining-values heuristic choose?`,o:["The unassigned variable with the fewest legal values left","The variable involved in the fewest constraints","The variable whose values rule out the fewest options for its neighbours","A random unassigned variable"],a:0,why:md`MRV is fail-first: the variable most likely to cause a failure is tried first, so failures are discovered high in the tree. The third option describes least-constraining-value, a value-ordering heuristic.`},
{t:"num",q:md`Colour the map of Australia's seven states and territories (WA, NT, SA, Q, NSW, V, T) with 3 colours so that neighbours differ. How many solutions are there? (SA borders WA, NT, Q, NSW and V; the other borders are WA–NT, NT–Q, Q–NSW and NSW–V; Tasmania borders nothing.)`,a:18,tol:0,why:md`SA can take any of 3 colours. The other mainland states form a path WA–NT–Q–NSW–V, all adjacent to SA, so they must alternate between the remaining 2 colours: 2 ways. Tasmania is free: 3 ways. $3\times2\times3 = 18$.`},
{t:"num",q:md`How many directed arcs does AC-3 put in its initial queue for Sudoku?`,a:1620,tol:0,why:md`Each of the 81 cells has 20 neighbours, and each neighbour gives one arc into it: $81\times20 = 1620$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A CSP can be arc consistent and still have no solution","A tree-structured binary CSP can be solved in O(nd²) time","Min-conflicts can prove that a CSP has no solution","Forward checking detects every failure that arc consistency detects","The order in which variables are assigned does not change the set of solutions"],a:[0,1,4],why:md`Three variables with domains $\{1, 2\}$ and pairwise $\ne$ are arc consistent but unsatisfiable. Local search cannot prove unsatisfiability. Forward checking only checks arcs into the newly assigned variable's neighbours, so it misses failures that propagate further.`},
{t:"proof",q:md`A binary CSP has a tree-structured constraint graph. Order the variables $X_1, \ldots, X_n$ so that each variable's parent comes before it, and make every arc $\text{parent}(X_j)\to X_j$ consistent, processing $j = n, n-1, \ldots, 2$. Prove that if no domain is empty, assigning $X_1, X_2, \ldots, X_n$ in order, each to any value consistent with its parent's value, never fails.`,sol:md`Processing $j$ in decreasing order makes each arc $\text{parent}(X_j)\to X_j$ consistent, so every value left in the parent's domain has a supporting value in $X_j$'s domain. Deleting values from a parent's domain never breaks the consistency of the arcs from that parent to its other children, since each remaining parent value keeps its support. And because each variable's domain is final before its parent's arc is processed (children have larger indices), arcs already processed stay consistent.

Now assign in order. $X_1$ gets any value in its nonempty domain. When we reach $X_j$, its parent $X_p$ has already been assigned some value $v$ in $D_p$. The arc $X_p\to X_j$ is consistent, so some value in $D_j$ is compatible with $v$; choose it. In a tree, $X_j$'s only constraint with earlier variables is with its parent, so this value violates no constraint. By induction, the assignment completes without backtracking, in $O(nd^2)$ total time. ∎`}
],
'''+lab("Lab: AC-3, backtracking with MRV, and min-conflicts",r'''A binary CSP is given by \`domains\` (variable to set of values), \`neighbors\` (variable to set of variables) and \`constraint(X, x, Y, y)\`, which returns True if $X = x$ and $Y = y$ are compatible.

1. \`ac3(domains, neighbors, constraint)\`: make every arc consistent, **modifying \`domains\` in place**. Return False if a domain becomes empty, True otherwise.
2. \`backtrack(domains, neighbors, constraint)\`: return \`(solution, nodes)\`, where \`solution\` maps every variable to a value (or is \`None\`), and \`nodes\` counts value assignments tried during search. Start with AC-3, choose variables by MRV, try values in sorted order, and run AC-3 after every assignment on a **copy** of the domains. Never modify the caller's domains.
3. \`sudoku_csp(grid)\` (a 9×9 list of lists, 0 for blank) returning \`(domains, neighbors)\` with cells \`(r, c)\`; and \`queens_csp(n)\` returning \`(domains, neighbors, constraint)\` with one variable per row whose value is the queen's column.
4. \`conflicts(cols, r, c)\` and \`min_conflicts_queens(n, max_steps, seed)\`, returning \`(cols, steps)\` or \`(None, max_steps)\`.''',"cai3_sol.py","cai3_test.py",pkgs=())+r'''},''')
mods.append(r'''{id:"cai4",title:"Logic, inference and knowledge representation",
brief:md`x`,
'''+reads(
rd(300,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 7 (logical agents)",AIMA,True),
rd(240,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 8 and sections 9.1–9.2 and 9.5 (first-order logic, unification, resolution)",AIMA,True),
rd(60,"Robinson, A Machine-Oriented Logic Based on the Resolution Principle (1965)","https://doi.org/10.1145/321250.321253",False),
rd(60,"McCarthy and Hayes, Some Philosophical Problems from the Standpoint of Artificial Intelligence (1969)","http://jmc.stanford.edu/articles/mcchay69.html",False,"The paper that named the frame problem."))+r'''ex:[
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
'''+lab("Lab: model checking, CNF and resolution",r'''Formulas are nested tuples: \`("var", "P")\`, \`("not", f)\`, and \`("and", f, g)\`, \`("or", f, g)\`, \`("imp", f, g)\`, \`("iff", f, g)\`. A literal is a string, \`"P"\` or \`"-P"\`; a clause is a \`frozenset\` of literals.

1. \`symbols(f)\`, \`evaluate(f, model)\` (a model maps symbol names to booleans), and \`tt_entails(kb, q)\` by enumerating models.
2. \`neg(lit)\` and \`to_cnf(f)\`: return a list of clauses equivalent to \`f\` (eliminate ⇔ and ⇒, push negations inward, distribute ∨ over ∧). You may drop tautological clauses.
3. \`pl_resolution(kb, q)\`: decide $kb\models q$ by resolution refutation on the clauses of $kb\wedge\neg q$, saturating until the empty clause appears or nothing new can be derived.''',"cai4_sol.py","cai4_test.py",pkgs=(),hide=("_elim","_nnf","_clauses"))+r'''},''')
mods.append(r'''{id:"cai5",title:"Classical planning",
brief:md`x`,
'''+reads(
rd(240,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 11 (automated planning)",AIMA,True),
rd(90,"Bonet and Geffner, Planning as Heuristic Search (2001)","https://doi.org/10.1016/S0004-3702(01)00108-4",True,"Where h_max and h_add come from."),
rd(90,"Hoffmann and Nebel, The FF Planning System: Fast Plan Generation Through Heuristic Search (2001)","https://doi.org/10.1613/jair.855",False),
rd(60,"Valmeekam et al., PlanBench: An Extensible Benchmark for Evaluating Large Language Models on Planning and Reasoning about Change (2023)","https://arxiv.org/abs/2206.10498",False))+r'''ex:[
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
'''+lab("Lab: STRIPS, delete-relaxation heuristics and A*",r'''A state is a \`frozenset\` of facts (tuples). An action is a tuple \`(name, pre, add, delete)\` whose last three entries are frozensets.

1. \`applicable(state, a)\` and \`apply(state, a)\`.
2. \`relaxed_costs(state, actions, combine)\`: the delete-relaxation fixpoint from the briefing, where \`combine\` maps a list of precondition costs to one number (use \`max\` or \`sum\`, with 0 for an empty list). Return a dict from reachable facts to costs.
3. \`h_max(state, goal, actions)\` and \`h_add(state, goal, actions)\`, returning \`inf\` if a goal fact is unreachable.
4. \`plan(init, goal, actions, h, weight=1.0)\`: A* with $f = g + w\cdot h$, unit action costs. Return the list of action names, or \`None\`.
5. \`blocks_actions(blocks)\`: all ground actions named \`move(b,x,table)\`, \`move(b,table,x)\` and \`move(b,x,y)\`, using facts \`("on", b, x)\`, \`("ontable", b)\` and \`("clear", b)\`, as in the briefing.''',"cai5_sol.py","cai5_test.py",pkgs=())+r'''},''')
mods.append(r'''{id:"cai6",title:"History, philosophy and the arguments about intelligence",
brief:md`x`,
'''+reads(
rd(75,"Turing, Computing Machinery and Intelligence (1950)","https://doi.org/10.1093/mind/LIX.236.433",True,"Read all of it, including the nine objections."),
rd(15,"Rich Sutton, The Bitter Lesson (2019)","http://www.incompleteideas.net/IncIdeas/BitterLesson.html",True),
rd(180,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 1 and ch. 27 (introduction and history; philosophy, ethics and safety of AI)",AIMA,True),
rd(60,"Searle, Minds, Brains, and Programs (1980)","https://doi.org/10.1017/S0140525X00005756",False,"The Chinese room argument, published with replies from 27 critics."),
rd(45,"Bender and Koller, Climbing towards NLU: On Meaning, Form, and Understanding in the Age of Data (2020)","https://aclanthology.org/2020.acl-main.463/",False))+r'''ex:[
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
]},''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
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
]},'''
project=r'''project:{hours:14,title:"A game-playing agent, measured properly",
brief:md`Build two competing agents for Connect Four (or another two-player game of similar size, such as Othello on a 6×6 board), and run a tournament that measures their strength with statistical care.

**Requirements**

1. **Rules engine.** A fast, tested implementation of the game: legal moves, terminal detection, and an efficient state representation (bitboards are worth learning). Include tests for every winning direction and for draws.
2. **Agent A: alpha-beta.** Iterative deepening, a transposition table keyed by a Zobrist hash, move ordering from the previous iteration and from killer moves, and a handcrafted evaluation function. Report nodes per second and the depth reached in one second per move, with and without each enhancement.
3. **Agent B: MCTS.** UCT with random rollouts, then an improved version with a heuristic rollout policy or a small learned value function. Tune $c$.
4. **Tournament.** Play at least 400 games between every pair of agents (including a random baseline) at a fixed time per move, alternating colours. Estimate Elo ratings with confidence intervals (bootstrap the games, DE 201), and report the first-player advantage.
5. **Analysis.** Find positions where the agents disagree, and use a deep alpha-beta search (or the known solution: Connect Four on the standard board is a first-player win) as ground truth to say which agent was right. Relate the failure modes to the briefing (tactical traps for MCTS, horizon effects for alpha-beta).

**Write-up (three pages):** the engine's design, the enhancement measurements, the tournament results with uncertainty, and the analysis of disagreements.`,
rubric:["Correct, tested rules engine with an efficient representation","Alpha-beta with iterative deepening, transposition table and move ordering, each measured","UCT agent with a tuned exploration constant and one improvement","At least 400 games per pairing, with Elo and confidence intervals","Disagreement positions checked against deep search","Failure modes connected to the theory"]}
});'''
head=r'''DE.course({
id:"cai",code:"DE 301",zone:3,order:1,title:"Classical Artificial Intelligence",
tagline:"Search, games, constraint satisfaction, logic and planning: the ideas AI was built on, and the history of how the field got here.",
modeled:[["UC Berkeley CS188 Introduction to Artificial Intelligence","https://inst.eecs.berkeley.edu/~cs188/"],["MIT 6.034 Artificial Intelligence (Patrick Winston)","https://ocw.mit.edu/courses/6-034-artificial-intelligence-fall-2010/"]],
texts:[["Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed.","https://aima.cs.berkeley.edu/"]],
prereq:["alg","prob"],
intro:md`Before machine learning dominated the field, AI was the science of rational agents that search, reason and plan, and those ideas never went away. A* finds routes on every map. Alpha-beta and Monte Carlo tree search are inside every game engine, including AlphaGo. Constraint solvers schedule airlines and telescopes. SAT and theorem provers verify chips and mathematics. Planners are reappearing as the backbone of reliable language-model agents.

This course follows Berkeley's CS188 and Russell and Norvig's *Artificial Intelligence: A Modern Approach*. You will prove why A* is optimal, implement the game-tree algorithms behind Deep Blue and AlphaGo, solve CSPs with propagation and search, prove entailment by resolution, derive planning heuristics from an action language, and read the founding arguments about what intelligence is.

**Format.** Six modules. Five labs build working solvers that are tested against brute force; the sixth module is history and philosophy, with a proof about perceptrons.`,
modules:[
'''
assemble(head,mods,exam,project,'/home/user/deepend/content/3-1-cai.js')
