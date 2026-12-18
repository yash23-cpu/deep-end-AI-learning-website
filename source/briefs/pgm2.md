## The inference problem

Given a Bayesian network, evidence $\mathbf e$ (observed values of some variables) and a query variable $X$, **inference** means computing the posterior $P(X\mid\mathbf e)$. Every other variable is **hidden** and must be summed out:
$$P(X\mid\mathbf e) = \alpha\sum_{\mathbf h}P(X, \mathbf e, \mathbf h) = \alpha\sum_{\mathbf h}\prod_iP\big(x_i\mid\text{parents}(x_i)\big),$$
where $\alpha$ normalises. **Inference by enumeration** evaluates this sum term by term: $O(n2^n)$ for $n$ Boolean variables. The whole subject of exact inference is about doing this sum cleverly.

## Pushing sums inward

The key observation is the distributive law, $ab + ac = a(b + c)$, applied to products of CPTs. For the alarm network,
$$P(b\mid j, m) = \alpha P(b)\sum_eP(e)\sum_aP(a\mid b, e)P(j\mid a)P(m\mid a).$$
$P(b)$ doesn't depend on $e$ or $a$, so it moves outside both sums, and $P(e)$ moves outside the sum over $a$. Each innermost sum is computed once instead of being recomputed for every outer value.

## Factors and variable elimination

**Variable elimination** (VE) organises this computation with **factors**: functions from assignments of a set of variables (the factor's *scope*) to non-negative numbers. Every CPT is a factor. Three operations suffice:

1. **Restrict** a factor to the evidence, by keeping only rows consistent with it and dropping the evidence variables from the scope.
2. **Multiply** two factors, giving a factor over the union of their scopes, whose value on each assignment is the product of the two factors' values on the corresponding sub-assignments.
3. **Sum out** a variable, giving a factor over the scope minus that variable, by adding the rows that differ only in it.

The algorithm: restrict every CPT factor to the evidence; then, for each hidden variable $Z$ in some **elimination order**, multiply together all factors that mention $Z$, sum $Z$ out, and put the result back. At the end, multiply the remaining factors (all over the query variable alone) and normalise.

:::example Eliminating in the alarm network
To compute $P(B\mid j, m)$, restrict $P(J\mid A)$ and $P(M\mid A)$ to $j$ and $m$, giving factors $f_J(A)$ and $f_M(A)$. Eliminating $A$ multiplies $P(A\mid B, E)$, $f_J(A)$ and $f_M(A)$ into a factor over $(A, B, E)$ and sums out $A$, giving $f_1(B, E)$. Eliminating $E$ multiplies $P(E)$ and $f_1(B, E)$ and sums out $E$, giving $f_2(B)$. Finally $P(B\mid j, m)\propto P(B)f_2(B)$, which normalises to $(0.284, 0.716)$. The largest factor had 3 variables, not 5.
:::

## Elimination order and treewidth

VE's cost is dominated by the largest factor it creates, which is exponential in that factor's scope size. That depends entirely on the **elimination order**.

:::check A hub variable $H$ has 8 children $L_1, \ldots, L_8$ and no other edges. What is the largest factor created if you eliminate $H$ first? If you eliminate the leaves first?
Eliminating $H$ first multiplies all 9 CPTs, each of which mentions $H$, into one factor over all 9 variables: $2^9$ entries. Eliminating each leaf first just sums its CPT $P(L_i\mid H)$ over $L_i$ (giving the constant 1 if $L_i$ is unobserved), so no factor ever has more than 2 variables.
:::

Eliminating a variable connects all its neighbours in the graph (its factor mentions all of them). The size of the largest factor, minus one, minimised over all orders, is the graph's **treewidth**. VE runs in time exponential in the treewidth and linear in the number of variables. Trees and chains have treewidth 1, so inference on them is linear: the 40-variable chain in the lab, where enumeration would need $2^{40}\approx10^{12}$ terms, takes a few hundred multiplications. Grids of side $k$ have treewidth $k$, and densely connected networks are hopeless.

Finding the best order is itself NP-hard (DE 203 again), but greedy heuristics work well in practice: **min-degree** (eliminate the variable with the fewest neighbours) and **min-fill** (eliminate the variable whose elimination adds the fewest new edges).

**Irrelevant variables.** Any hidden variable that is not an ancestor of the query or the evidence can be removed before inference begins: summing out its CPT gives 1. In the alarm network, querying $P(J\mid b)$ never needs $M$.

:::pitfall Exact inference is #P-hard
Computing posteriors in a general Bayesian network is #P-hard (Cooper, 1990; Roth, 1996), harder than NP-complete problems: a polynomial algorithm would count the satisfying assignments of any Boolean formula. Even approximating posteriors to within a fixed absolute error is NP-hard (Dagum and Luby, 1993). Treewidth is the escape hatch for exact inference; the next two modules give the approximate alternatives: sampling and variational methods.
:::

## Belief propagation and junction trees

Variable elimination answers one query. To get the posterior of *every* variable, VE would repeat a lot of shared work. **Belief propagation** (Pearl, 1982) caches it as **messages** on a tree-structured graph: each node sends each neighbour a message summarising everything on its side of the tree. On a tree, two passes (leaves to root, then root to leaves) compute all marginals exactly, for the cost of about two VE runs. The **forward–backward algorithm** for hidden Markov models (module 4) is exactly this on a chain, and the **sum-product** semiring is the same one you saw in DE 203's Viterbi module, where max-product gave the most probable explanation.

For graphs with cycles, the **junction tree algorithm** clusters variables into a tree of cliques and runs message passing on it, at a cost exponential in the treewidth. Or you can simply run belief propagation on the loopy graph and hope: **loopy belief propagation** is not guaranteed to converge or be exact, but it is remarkably accurate on some problems. It is how turbo codes and LDPC codes, the error-correcting codes in your phone (DE 204), are decoded.

## In the lab

You will implement factors with restrict, multiply and sum-out, then variable elimination with a user-supplied order, and check it against enumeration on random networks. A 40-variable chain checks that your implementation is genuinely efficient, and a star network shows the effect of elimination order on factor size.
