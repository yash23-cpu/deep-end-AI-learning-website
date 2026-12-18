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
