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
