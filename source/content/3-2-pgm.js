DE.course({
id:"pgm",code:"DE 302",zone:3,order:2,title:"Probabilistic Reasoning",
tagline:"Bayesian networks and Markov networks, exact and approximate inference, temporal models, learning with hidden variables, and causal inference.",
modeled:[["Stanford CS228 Probabilistic Graphical Models","https://ermongroup.github.io/cs228-notes/"],["CMU 10-708 Probabilistic Graphical Models","https://www.cs.cmu.edu/~epxing/Class/10708/"]],
texts:[["Koller and Friedman, Probabilistic Graphical Models (MIT Press)","https://mitpress.mit.edu/9780262013192/probabilistic-graphical-models/"],["Bishop, Pattern Recognition and Machine Learning (free PDF)","https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/"],["Hernán and Robins, Causal Inference: What If (free)","https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/"]],
prereq:["prob","info"],
intro:md`An intelligent system must act on incomplete, noisy information. This course teaches the mathematics of doing that well: representing uncertainty compactly with graphs, computing posteriors exactly when the structure allows and approximately when it doesn't, tracking hidden states through time, learning models with hidden variables, and telling correlation from causation.

It follows Stanford's CS228 and Koller and Friedman's *Probabilistic Graphical Models*, with AIMA and Bishop as companions and Hernán and Robins for causality. These ideas are the foundations of the variational autoencoders and diffusion models of the Abyssal zone, of Bayesian deep learning, of robot localisation, and of the causal interventions used in interpretability research.

**Format.** Seven modules, each with a lab tested against exact answers: d-separation, variable elimination, four Monte Carlo methods, three filters, EM, mean-field inference on the Ising model, and causal adjustment.`,
modules:[
{id:"pgm1",title:"Bayesian networks and conditional independence",
brief:md`
## Reasoning under uncertainty needs structure

An agent in the real world never knows everything. Sensors are noisy, causes are hidden, and the future is uncertain. Probability theory (DE 104) tells you how to reason correctly: condition on what you observe and marginalise what you don't. The catch is scale. A full joint distribution over $n$ binary variables has $2^n - 1$ free parameters: about a million for 20 variables, $10^{30}$ for 100. You can neither store it, nor estimate it from data, nor sum over it.

**Probabilistic graphical models** escape this by exploiting **conditional independence**: most variables interact directly with only a few others. Judea Pearl's *Probabilistic Reasoning in Intelligent Systems* (1988) turned this idea into the dominant framework of AI for two decades, and won him the Turing Award. Medical diagnosis, spam filtering, speech recognition, error-correcting codes, robot localisation and the first generation of probabilistic programming languages all run on it. And the ideas survive inside deep learning: variational autoencoders and diffusion models are latent-variable graphical models, and attention can be read as inference over a graph.

## Bayesian networks

A **Bayesian network** is a directed acyclic graph with one node per random variable, together with a **conditional probability table** (CPT) for each node given its parents. It represents the joint distribution
$$P(X_1, \ldots, X_n) = \prod_{i=1}^nP\big(X_i\mid\text{Parents}(X_i)\big).$$
By the chain rule (DE 104), *any* joint distribution can be written as $\prod_iP(X_i\mid X_1, \ldots, X_{i-1})$. The network asserts that each variable depends on its predecessors only through its parents. If every node has at most $k$ parents, the network needs at most $n2^k$ numbers instead of $2^n$.

:::example The burglar alarm
Pearl's classic network has five Boolean variables: Burglary and Earthquake both cause the Alarm, and the Alarm causes calls from two neighbours, John and Mary. With $P(b) = 0.001$, $P(e) = 0.002$, a CPT for the alarm given both causes, and CPTs for each call given the alarm, the network has $1 + 1 + 4 + 2 + 2 = 10$ parameters instead of 31. Any entry of the joint is a product: for instance,
$$P(\neg b, \neg e, a, j, m) = 0.999\times0.998\times0.001\times0.90\times0.70\approx0.00063.$$
If both neighbours call, the probability of a burglary rises from 0.001 to about 0.284. You compute this by enumeration in the lab and by variable elimination in the next module.
:::

**Causal ordering helps.** You can build a network in any variable order, but the graph is far sparser if parents are *causes* and children *effects*. Ordering the alarm network as MaryCalls, JohnCalls, Alarm, Burglary, Earthquake gives a network with more edges and harder-to-assess numbers, such as the probability of an earthquake given a burglary and an alarm.

## Conditional independence and d-separation

The graph encodes independence statements you can read off without looking at the numbers. Three patterns are the building blocks; in each, the question is whether $X$ and $Y$ are independent given $Z$:

1. **Chain** $X\to Z\to Y$. $X$ and $Y$ are dependent, but **independent given $Z$**: once you know the alarm went off, whether there was a burglary tells you nothing more about whether John calls.
2. **Fork** $X\leftarrow Z\to Y$. Same pattern: John and Mary's calls are dependent (both reflect the alarm) but independent given the alarm.
3. **Collider** $X\to Z\leftarrow Y$. The opposite: $X$ and $Y$ are **independent**, but become **dependent given $Z$**, or given any descendant of $Z$. Burglary and Earthquake are independent; but if the alarm went off and you learn there was an earthquake, a burglary becomes *less* likely. This is **explaining away**.

A path between $X$ and $Y$ is **blocked** by a set $Z$ if it contains a chain or fork whose middle node is in $Z$, or a collider whose middle node is *not* in $Z$ and has no descendant in $Z$. $X$ and $Y$ are **d-separated** by $Z$ if every path between them is blocked. **Theorem** (Verma and Pearl, Geiger): if $X$ and $Y$ are d-separated by $Z$, then $X\perp Y\mid Z$ in every distribution that factorises over the graph; and if they are not d-separated, they are dependent in almost every such distribution (all but a set of parameter values of measure zero).

:::check In the alarm network, are JohnCalls and Earthquake independent given Alarm? Given nothing?
Given Alarm, yes: the only path, $J\leftarrow A\leftarrow E$, is a chain blocked by $A$. Given nothing, no: the chain is open, so hearing John call raises the probability of an earthquake.
:::

:::pitfall Conditioning on a collider creates dependence
Explaining away is not just a curiosity. Hospital studies have found spurious negative correlations between diseases because admission to hospital is a collider: either disease can put you there (Berkson's paradox). A model trained only on accepted loan applications, or on papers that passed peer review, conditions on a collider and can learn correlations that do not exist in the population. Module 7 returns to this: adjusting for the wrong variable can manufacture an effect from nothing.
:::

**Markov blanket.** A node is independent of every other node given its **Markov blanket**: its parents, its children, and its children's other parents. This is what makes Gibbs sampling (module 3) local: to resample a variable you only need its blanket.

## Checking d-separation by search

d-separation can be checked in time linear in the size of the graph with a **reachability** search (Koller and Friedman's algorithm 3.1, often called Bayes ball). Explore (node, direction) pairs from $X$, where the direction records whether you arrived from a child ("up") or from a parent ("down"):

- Arriving **up** at an unobserved node, you may continue up to its parents or down to its children.
- Arriving **down** at an unobserved node, you may continue down to its children only (going back up would traverse a collider at an unobserved node).
- Arriving **down** at a node that is observed, or has an observed descendant, you may bounce back up to its parents: that is the collider becoming active.
- Arriving up at an observed node, you stop.

$Y$ is d-connected to $X$ if it is reached at an unobserved node. You implement this in the lab and check it against brute-force independence tests on random networks.

## In the lab

You will compute joint probabilities and posteriors by enumeration on the alarm network, produce a topological order, and implement d-separation by reachability. The tests compare your d-separation verdicts with exact numerical independence checks on 40 random networks.
`,
read:[
{min:240,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 12 and sections 13.1–13.2 (quantifying uncertainty; Bayesian networks)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:300,t:"Koller and Friedman, Probabilistic Graphical Models, ch. 3 (the Bayesian network representation), sections 3.1–3.3",u:"https://mitpress.mit.edu/9780262013192/probabilistic-graphical-models/",req:true,note:"The definitive treatment of d-separation, including the reachability algorithm (algorithm 3.1)."},
{min:90,t:"Stanford CS228 course notes: introduction and Bayesian networks",u:"https://ermongroup.github.io/cs228-notes/",req:true},
{min:120,t:"Bishop, Pattern Recognition and Machine Learning, sections 8.1–8.2",u:"https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/",req:false}],
ex:[
{t:"num",q:md`Four binary variables: $A$, $B$ and $C$ have no parents, and $D$ has parents $A$, $B$ and $C$. How many independent parameters does the Bayesian network need?`,a:11,tol:0,why:md`One each for $A$, $B$ and $C$, and $2^3 = 8$ for $D$'s CPT: 11, against $2^4 - 1 = 15$ for the full joint.`},
{t:"mc",q:md`In the collider $X\to Z\leftarrow Y$, with no other edges, what happens to the dependence between $X$ and $Y$ when $Z$ is observed?`,o:["They become dependent, though they were independent","They become independent, though they were dependent","They stay independent","They stay dependent"],a:0,why:md`Explaining away: learning the common effect couples its causes. The same happens if a descendant of $Z$ is observed.`},
{t:"multi",q:md`A network has edges $A\to C$, $B\to C$, $C\to D$ and $A\to E$. Which independence statements hold in every distribution on this graph? Select all that apply.`,o:[md`$A\perp B$`,md`$A\perp B\mid D$`,md`$E\perp B$`,md`$E\perp D\mid A$`,md`$E\perp B\mid C$`],a:[0,2,3],why:md`Observing $D$, a descendant of the collider $C$, opens $A\to C\leftarrow B$. $E\perp B\mid C$ fails because the path $E\leftarrow A\to C\leftarrow B$ has an unobserved fork at $A$ and an observed collider at $C$, so it is open.`},
{t:"num",q:md`In the alarm network, compute $P(b, \neg e, a, j, \neg m)$, using $P(b) = 0.001$, $P(e) = 0.002$, $P(a\mid b, \neg e) = 0.94$, $P(j\mid a) = 0.90$ and $P(m\mid a) = 0.70$. Give it to 3 significant figures.`,a:0.000253292,tol:1e-3,why:md`$0.001\times0.998\times0.94\times0.90\times0.30\approx0.000253$.`},
{t:"mc",q:md`What is the Markov blanket of a node in a Bayesian network?`,o:["Its parents, its children, and its children's other parents","Its parents and its children","All of its ancestors","All the nodes it is d-connected to"],a:0,why:md`Given these, the node is independent of everything else. Children's other parents are included because of explaining away.`},
{t:"proof",q:md`For the chain $X\to Z\to Y$, with $P(x, z, y) = P(x)P(z\mid x)P(y\mid z)$, prove that $X\perp Y\mid Z$.`,sol:md`For any $z$ with $P(z) > 0$,
$$P(x, y\mid z) = \frac{P(x)P(z\mid x)P(y\mid z)}{P(z)} = \frac{P(x, z)}{P(z)}P(y\mid z) = P(x\mid z)P(y\mid z).$$
The conditional joint factorises into the product of the conditional marginals, which is the definition of $X\perp Y\mid Z$. ∎`}
],
lab:{title:"Lab: Bayesian networks and d-separation",pkgs:[],
prompt:md`A network is a dict mapping each variable name to \`(parents, cpt)\`, where \`parents\` is a tuple of names and \`cpt\` maps each tuple of parent values (booleans, in the order of \`parents\`) to $P(\text{variable} = \text{True}\mid\text{parents})$. Root nodes have \`parents = ()\` and \`cpt = {(): p}\`.

1. \`joint_prob(bn, assignment)\`: the probability of a full assignment.
2. \`topo_order(bn)\`: a list of variables with every parent before its children.
3. \`marginal(bn, query, evidence)\`: $P(\text{query} = \text{True}\mid\text{evidence})$ by enumeration.
4. \`d_separated(bn, x, y, given)\`: True if $x$ and $y$ are d-separated by the set \`given\`, using the reachability search from the briefing.`,
starter:md`import itertools

def joint_prob(bn, assignment):
    pass

def topo_order(bn):
    pass

def marginal(bn, query, evidence):
    pass

def d_separated(bn, x, y, given):
    pass
`,
tests:md`import random, itertools
T, F = True, False
alarm = {"B": ((), {(): 0.001}), "E": ((), {(): 0.002}),
         "A": (("B", "E"), {(T, T): 0.95, (T, F): 0.94, (F, T): 0.29, (F, F): 0.001}),
         "J": (("A",), {(T,): 0.90, (F,): 0.05}), "M": (("A",), {(T,): 0.70, (F,): 0.01})}
assert abs(joint_prob(alarm, {"B": F, "E": F, "A": T, "J": T, "M": T}) - 0.000628111) < 1e-9, "AIMA's example joint entry"
order = topo_order(alarm)
assert sorted(order) == sorted(alarm) and all(order.index(p) < order.index(v) for v in alarm for p in alarm[v][0]), "parents must come before children"
assert abs(marginal(alarm, "B", {"J": T, "M": T}) - 0.2841718) < 1e-6, "P(burglary | both neighbours call) is about 0.284"
assert abs(marginal(alarm, "B", {}) - 0.001) < 1e-12
assert d_separated(alarm, "B", "E", set()), "burglary and earthquake are marginally independent"
assert not d_separated(alarm, "B", "E", {"A"}), "observing the alarm couples its causes (explaining away)"
assert not d_separated(alarm, "B", "E", {"J"}), "observing a descendant of the collider also couples them"
assert d_separated(alarm, "J", "M", {"A"}) and not d_separated(alarm, "J", "M", set())
rng = random.Random(1)
def indep_numeric(bn, x, y, Z):
    Z = sorted(Z)
    for zv in itertools.product([F, T], repeat=len(Z)):
        ev = dict(zip(Z, zv))
        vars_ = sorted(bn)
        tot = {}
        for vals in itertools.product([F, T], repeat=len(vars_)):
            a = dict(zip(vars_, vals))
            if any(a[k] != v for k, v in ev.items()): continue
            p = joint_prob(bn, a)
            tot[(a[x], a[y])] = tot.get((a[x], a[y]), 0) + p
        s = sum(tot.values())
        pxy = tot.get((T, T), 0) / s
        px = (tot.get((T, T), 0) + tot.get((T, F), 0)) / s
        py = (tot.get((T, T), 0) + tot.get((F, T), 0)) / s
        if abs(pxy - px * py) > 1e-9: return False
    return True
for trial in range(40):
    n = 6
    names = [f"X{i}" for i in range(n)]
    bn = {}
    for i, v in enumerate(names):
        ps = tuple(p for p in names[:i] if rng.random() < 0.35)
        bn[v] = (ps, {k: rng.uniform(0.05, 0.95) for k in itertools.product([F, T], repeat=len(ps))})
    x, y = rng.sample(names, 2)
    Z = set(rng.sample([v for v in names if v not in (x, y)], rng.randint(0, 2)))
    assert d_separated(bn, x, y, Z) == indep_numeric(bn, x, y, Z), f"d-separation of {x} and {y} given {Z} disagrees with the numbers in {bn}"
print("all good")
`,
solution:md`import itertools

def joint_prob(bn, assignment):
    p = 1.0
    for var, (parents, cpt) in bn.items():
        key = tuple(assignment[q] for q in parents)
        p1 = cpt[key]
        p *= p1 if assignment[var] else 1 - p1
    return p

def topo_order(bn):
    order, seen = [], set()
    def visit(v):
        if v in seen:
            return
        seen.add(v)
        for q in bn[v][0]:
            visit(q)
        order.append(v)
    for v in sorted(bn):
        visit(v)
    return order

def marginal(bn, query, evidence):
    vars_ = sorted(bn)
    num = den = 0.0
    for vals in itertools.product([False, True], repeat=len(vars_)):
        a = dict(zip(vars_, vals))
        if any(a[k] != v for k, v in evidence.items()):
            continue
        p = joint_prob(bn, a)
        den += p
        if a[query]:
            num += p
    return num / den

def d_separated(bn, x, y, given):
    children = {v: [] for v in bn}
    for v, (ps, _) in bn.items():
        for p in ps:
            children[p].append(v)
    anc = set()
    stack = list(given)
    while stack:
        v = stack.pop()
        if v not in anc:
            anc.add(v)
            stack.extend(bn[v][0])
    visited = set()
    stack = [(x, "up")]
    while stack:
        v, d = stack.pop()
        if (v, d) in visited:
            continue
        visited.add((v, d))
        if v == y and v not in given:
            return False
        if d == "up" and v not in given:
            for p in bn[v][0]:
                stack.append((p, "up"))
            for c in children[v]:
                stack.append((c, "down"))
        elif d == "down":
            if v not in given:
                for c in children[v]:
                    stack.append((c, "down"))
            if v in anc:
                for p in bn[v][0]:
                    stack.append((p, "up"))
    return True
`}},
{id:"pgm2",title:"Exact inference: variable elimination and message passing",
brief:md`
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
`,
read:[
{min:120,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., section 13.3 (exact inference)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:360,t:"Koller and Friedman, Probabilistic Graphical Models, ch. 9 (variable elimination) and sections 10.1–10.2 (clique trees)",u:"https://mitpress.mit.edu/9780262013192/probabilistic-graphical-models/",req:true},
{min:90,t:"Stanford CS228 course notes: variable elimination, belief propagation, junction trees",u:"https://ermongroup.github.io/cs228-notes/",req:true},
{min:150,t:"Bishop, Pattern Recognition and Machine Learning, section 8.4 (inference in graphical models, the sum-product and max-sum algorithms)",u:"https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/",req:false}],
ex:[
{t:"num",q:md`What is the treewidth of a chain $X_1\to X_2\to\cdots\to X_n$?`,a:1,tol:0,why:md`Eliminating from one end, each step creates a factor over at most two variables, so the largest factor has size 2 and the treewidth is $2 - 1 = 1$.`},
{t:"mc",q:md`With a good elimination order, how does the cost of variable elimination scale?`,o:["Exponentially in the treewidth and linearly in the number of variables","Exponentially in the number of variables regardless of structure","Polynomially in every network","Linearly in the number of edges, regardless of structure"],a:0,why:md`The largest intermediate factor dominates, and its size is exponential in the induced width of the order. Exact inference is #P-hard in general, so no polynomial algorithm is expected.`},
{t:"num",q:md`A Boolean hub variable has 8 Boolean children and no other edges. If you eliminate the hub first, how many entries does the factor you create have before summing out?`,a:512,tol:0,why:md`Every CPT mentions the hub, so the product is over all 9 variables: $2^9 = 512$ entries.`},
{t:"num",q:md`In the alarm network, compute $P(j\mid b)$, the probability that John calls given a burglary. (4 decimal places)`,a:0.849017,tol:2e-4,why:md`$P(a\mid b) = 0.95\times0.002 + 0.94\times0.998 = 0.94002$. Then $P(j\mid b) = 0.94002\times0.90 + 0.05998\times0.05\approx0.8490$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Belief propagation computes exact marginals on tree-structured graphs","Loopy belief propagation always converges to the exact marginals","Finding an optimal elimination order is NP-hard","Hidden variables that are not ancestors of the query or the evidence can be removed before inference","Variable elimination's cost does not depend on the elimination order"],a:[0,2,3],why:md`Loopy BP may fail to converge and is approximate in general. The order changes the size of intermediate factors, which can be the difference between a few operations and an exponential blow-up.`},
{t:"proof",q:md`Let $L$ be a leaf of a Bayesian network (it has no children) that is neither the query nor an evidence variable. Prove that deleting $L$ and its CPT does not change $P(X\mid\mathbf e)$.`,sol:md`$L$ appears in exactly one factor of the joint, its own CPT $P(L\mid\text{pa}_L)$, because it is nobody's parent. Summing it out first,
$$\sum_lP(x, \mathbf e, \mathbf h, l) = \Big(\prod_{i\ne L}P(x_i\mid\text{pa}_i)\Big)\sum_lP(l\mid\text{pa}_L) = \prod_{i\ne L}P(x_i\mid\text{pa}_i),$$
since a conditional distribution sums to 1 for every parent configuration. The result is the joint of the network with $L$ deleted, so every subsequent sum, and hence $P(X\mid\mathbf e)$, is unchanged. Applying this repeatedly removes every hidden variable that has no query or evidence descendant. ∎`}
],
lab:{title:"Lab: factors and variable elimination",pkgs:[],
prompt:md`A factor is a pair \`(scope, table)\`: \`scope\` is a tuple of variable names, and \`table\` maps each tuple of booleans (in scope order) to a number. Networks use the format of module 1.

1. \`cpt_factor(bn, var)\`: the CPT as a factor with scope \`parents + (var,)\`.
2. \`restrict(f, evidence)\`: drop evidence variables from the scope, keeping only consistent rows.
3. \`multiply(f, g)\`: scope is \`f\`'s scope followed by \`g\`'s variables not already in it.
4. \`sum_out(var, f)\`.
5. \`variable_elimination(bn, query, evidence, order=None)\`: $P(\text{query} = \text{True}\mid\text{evidence})$, eliminating hidden variables in \`order\` (default: sorted).
6. \`elim_width(bn, order)\`: the number of variables in the largest product factor created when eliminating \`order\` from the network's CPT scopes (ignore evidence).`,
starter:md`import itertools

def cpt_factor(bn, var):
    pass

def restrict(f, evidence):
    pass

def multiply(f, g):
    pass

def sum_out(var, f):
    pass

def variable_elimination(bn, query, evidence, order=None):
    pass

def elim_width(bn, order):
    pass
`,
tests:md`import itertools, random
T, F = True, False
alarm = {"B": ((), {(): 0.001}), "E": ((), {(): 0.002}),
         "A": (("B", "E"), {(T, T): 0.95, (T, F): 0.94, (F, T): 0.29, (F, F): 0.001}),
         "J": (("A",), {(T,): 0.90, (F,): 0.05}), "M": (("A",), {(T,): 0.70, (F,): 0.01})}
f = cpt_factor(alarm, "J")
assert f[0] == ("A", "J") and abs(f[1][(T, F)] - 0.1) < 1e-12, "cpt_factor scope is parents then the variable"
g = multiply(cpt_factor(alarm, "B"), cpt_factor(alarm, "A"))
assert set(g[0]) == {"B", "E", "A"} and len(g[1]) == 8
s = sum_out("A", g)
assert set(s[0]) == {"B", "E"} and all(abs(s[1][k] - (0.001 if k[s[0].index("B")] else 0.999)) < 1e-12 for k in s[1]), "summing out A from P(B)P(A|B,E) leaves P(B)"
r = restrict(cpt_factor(alarm, "M"), {"A": T})
assert r[0] == ("M",) and abs(r[1][(T,)] - 0.7) < 1e-12
assert abs(variable_elimination(alarm, "B", {"J": T, "M": T}) - 0.2841718) < 1e-6
assert abs(variable_elimination(alarm, "E", {"J": T, "M": T}) - 0.1760668) < 1e-6
assert abs(variable_elimination(alarm, "A", {"B": T}) - (0.95 * 0.002 + 0.94 * 0.998)) < 1e-9
rng = random.Random(2)
def brute(bn, q, ev):
    vs = sorted(bn); num = den = 0.0
    for vals in itertools.product([F, T], repeat=len(vs)):
        a = dict(zip(vs, vals))
        if any(a[k] != v for k, v in ev.items()): continue
        p = 1.0
        for v, (ps, cpt) in bn.items():
            p1 = cpt[tuple(a[x] for x in ps)]; p *= p1 if a[v] else 1 - p1
        den += p; num += p if a[q] else 0
    return num / den
for _ in range(25):
    names = [f"X{i}" for i in range(7)]; bn = {}
    for i, v in enumerate(names):
        ps = tuple(p for p in names[:i] if rng.random() < 0.3)
        bn[v] = (ps, {k: rng.uniform(0.05, 0.95) for k in itertools.product([F, T], repeat=len(ps))})
    q = rng.choice(names); ev = {v: rng.random() < 0.5 for v in rng.sample([x for x in names if x != q], 2)}
    order = [v for v in names if v != q and v not in ev]; rng.shuffle(order)
    assert abs(variable_elimination(bn, q, ev, order) - brute(bn, q, ev)) < 1e-9, "VE must agree with enumeration, for any elimination order"
n = 40
chain = {"X0": ((), {(): 0.5})}
for i in range(1, n):
    chain[f"X{i}"] = ((f"X{i-1}",), {(T,): 0.9, (F,): 0.2})
p = 1.0
for _ in range(n - 1):
    p = 0.9 * p + 0.2 * (1 - p)
order = [f"X{i}" for i in range(1, n - 1)]
assert abs(variable_elimination(chain, f"X{n-1}", {"X0": T}, order) - p) < 1e-9, "a 40-variable chain: enumeration would need 2^40 terms, VE needs a few hundred operations"
star = {"H": ((), {(): 0.5})}
for i in range(8):
    star[f"L{i}"] = (("H",), {(T,): 0.7, (F,): 0.3})
assert elim_width(star, ["H"] + [f"L{i}" for i in range(8)]) == 9, "eliminating the hub first creates a factor over all 9 variables"
assert elim_width(star, [f"L{i}" for i in range(8)] + ["H"]) == 2, "eliminating the leaves first keeps every factor tiny"
print("all good")
`,
solution:md`import itertools

def cpt_factor(bn, var):
    parents, cpt = bn[var]
    scope = tuple(parents) + (var,)
    table = {}
    for vals in itertools.product([False, True], repeat=len(scope)):
        p1 = cpt[vals[:-1]]
        table[vals] = p1 if vals[-1] else 1 - p1
    return (scope, table)

def restrict(f, evidence):
    scope, table = f
    keep = tuple(v for v in scope if v not in evidence)
    out = {}
    for vals, p in table.items():
        a = dict(zip(scope, vals))
        if all(a[v] == evidence[v] for v in scope if v in evidence):
            out[tuple(a[v] for v in keep)] = p
    return (keep, out)

def multiply(f, g):
    fs, ft = f
    gs, gt = g
    scope = tuple(fs) + tuple(v for v in gs if v not in fs)
    out = {}
    for vals in itertools.product([False, True], repeat=len(scope)):
        a = dict(zip(scope, vals))
        out[vals] = ft[tuple(a[v] for v in fs)] * gt[tuple(a[v] for v in gs)]
    return (scope, out)

def sum_out(var, f):
    scope, table = f
    i = scope.index(var)
    keep = scope[:i] + scope[i + 1:]
    out = {}
    for vals, p in table.items():
        k = vals[:i] + vals[i + 1:]
        out[k] = out.get(k, 0.0) + p
    return (keep, out)

def variable_elimination(bn, query, evidence, order=None):
    factors = [restrict(cpt_factor(bn, v), evidence) for v in bn]
    hidden = [v for v in bn if v != query and v not in evidence]
    if order is None:
        order = sorted(hidden)
    for v in order:
        if v not in hidden:
            continue
        rel = [f for f in factors if v in f[0]]
        if not rel:
            continue
        factors = [f for f in factors if v not in f[0]]
        prod = rel[0]
        for g in rel[1:]:
            prod = multiply(prod, g)
        factors.append(sum_out(v, prod))
    prod = factors[0]
    for g in factors[1:]:
        prod = multiply(prod, g)
    for v in prod[0]:
        if v != query:
            prod = sum_out(v, prod)
    t = prod[1]
    return t[(True,)] / (t[(True,)] + t[(False,)])

def elim_width(bn, order):
    scopes = [set(bn[v][0]) | {v} for v in bn]
    width = 0
    for v in order:
        rel = [s for s in scopes if v in s]
        scopes = [s for s in scopes if v not in s]
        new = set().union(*rel) if rel else set()
        width = max(width, len(new))
        new.discard(v)
        scopes.append(new)
    return width
`}},
{id:"pgm3",title:"Approximate inference: sampling and MCMC",
brief:md`
## Monte Carlo inference

When exact inference is too expensive, estimate the answer by **sampling**. If you can draw samples $x^{(1)}, \ldots, x^{(N)}$ from a distribution $p$, then for any function $f$,
$$\mathbb E_p[f(X)]\approx\frac1N\sum_{i=1}^Nf(x^{(i)}),$$
with standard error $\sigma_f/\sqrt N$ by the central limit theorem, *whatever the dimension*. That dimension-free rate is why Monte Carlo methods dominate high-dimensional integration, from Bayesian statistics to physics to the sampling step of every generative model. The difficulty is getting samples from the right distribution, and in particular from a posterior conditioned on evidence.

## Sampling from a Bayesian network

**Prior (ancestral) sampling** draws each variable in topological order from its CPT, given the values already drawn for its parents. Each run produces an exact sample from the joint distribution. To estimate a *posterior* $P(X\mid\mathbf e)$ there are three classic approaches.

**Rejection sampling.** Draw prior samples and discard those inconsistent with the evidence. The kept samples are exact draws from the posterior, but the fraction kept is $P(\mathbf e)$, which shrinks exponentially with the amount of evidence. With evidence of probability $10^{-6}$, you discard a million samples per useful one.

**Likelihood weighting.** Fix the evidence variables at their observed values instead of sampling them, sample the rest in topological order, and give each sample a **weight** equal to the product of the probabilities of the evidence values given their parents:
$$w = \prod_{i: X_i\in\mathbf E}P(e_i\mid\text{parents}(X_i)).$$
The weighted average of $[X = x]$ is a consistent estimate of $P(x\mid\mathbf e)$. It is an instance of **importance sampling**: samples come from a proposal $q$ (here, the network with evidence clamped), and weights $p/q$ correct for the mismatch.

:::example Likelihood weighting in the sprinkler network
In AIMA's sprinkler network (Cloudy causes Sprinkler and Rain, which both cause WetGrass), estimate $P(\text{Rain}\mid\text{Sprinkler}, \text{WetGrass})$. A sample draws Cloudy, say true, then sets Sprinkler to true and multiplies the weight by $P(s\mid c) = 0.1$, draws Rain, say true, then sets WetGrass to true and multiplies by $P(w\mid s, r) = 0.99$, for a total weight of $0.099$. Averaging many such weighted samples converges to the exact answer, about $0.320$. Rejection sampling on the same query keeps only the 28% of samples where the sprinkler is on and the grass is wet.
:::

:::pitfall Weights can degenerate
Likelihood weighting samples non-evidence variables *before* seeing the evidence that depends on them. If evidence sits at the leaves and is unlikely under most of the samples, a few samples carry almost all the weight and the estimate has enormous variance. The **effective sample size**, $(\sum_iw_i)^2/\sum_iw_i^2$, tells you how many samples you really have. Importance sampling in high dimensions almost always degenerates this way unless the proposal is very close to the target, which is the motivation for Markov chain methods.
:::

## Markov chain Monte Carlo

**Markov chain Monte Carlo** (MCMC) constructs a Markov chain whose **stationary distribution** is the target posterior $\pi$, then runs it. After a **burn-in** period the states are (dependent) samples from $\pi$. The standard sufficient condition is **detailed balance**:
$$\pi(x)T(x\to x') = \pi(x')T(x'\to x)\quad\text{for all }x, x'.$$
Summing both sides over $x$ shows $\sum_x\pi(x)T(x\to x') = \pi(x')$: $\pi$ is stationary. If the chain is also irreducible and aperiodic, it converges to $\pi$ from any starting state (DE 104's Markov chain module).

**Gibbs sampling** resamples one variable at a time from its conditional distribution given all the others. In a Bayesian network that conditional depends only on the variable's **Markov blanket** (module 1):
$$P(x_i\mid\text{everything else})\propto P\big(x_i\mid\text{parents}(X_i)\big)\prod_{Y_j\in\text{children}(X_i)}P\big(y_j\mid\text{parents}(Y_j)\big).$$
Each update is cheap and local, and Gibbs sampling satisfies detailed balance for each update. Evidence variables are simply never resampled.

**Metropolis–Hastings** (Metropolis et al., 1953; Hastings, 1970) needs only the target's density up to a constant. From state $x$, propose $x'\sim q(x'\mid x)$ and accept it with probability
$$A = \min\Big(1, \frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)}\Big),$$
otherwise stay at $x$. The normalising constant cancels in the ratio, which is why MCMC works for posteriors whose normaliser $P(\mathbf e)$ is unknown. For a symmetric proposal such as a Gaussian random walk, $A = \min(1, \pi(x')/\pi(x))$.

:::check A random-walk Metropolis sampler accepts 99% of its proposals. Is that good?
Usually not. A very high acceptance rate means the steps are tiny, so the chain moves slowly and successive samples are highly correlated. A very low rate means it rarely moves at all. For random-walk proposals in many dimensions, theory suggests aiming for about 23% acceptance (Roberts, Gelman and Gilks, 1997); in one dimension, around 44%.
:::

## Diagnosing MCMC

MCMC gives no warning when it hasn't converged. The standard practice is to run **several chains** from dispersed starting points and compare them (the Gelman–Rubin $\hat R$ statistic should be close to 1), to look at trace plots, and to compute the **effective sample size** accounting for autocorrelation. Multimodal targets are the classic failure: a chain can sit in one mode indefinitely while looking perfectly converged.

Modern samplers make better proposals using gradients of $\log\pi$. **Hamiltonian Monte Carlo** simulates a physical system to propose distant states that are still likely to be accepted, and its adaptive version, NUTS (Hoffman and Gelman, 2014), is the default engine of the probabilistic programming languages Stan and PyMC. **Langevin dynamics**, a gradient step plus noise, connects MCMC to the score-based diffusion models of the Abyssal zone, which generate images by running a learned Langevin-like process.

## In the lab

You will implement prior sampling, rejection sampling, likelihood weighting and Gibbs sampling for Bayesian networks, and check all three posterior estimates against the exact answer on the sprinkler network. Then you will write a random-walk Metropolis–Hastings sampler and verify it on a Gaussian target, including how the step size controls the acceptance rate.
`,
read:[
{min:120,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., section 13.4 (approximate inference for Bayesian networks)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:180,t:"Bishop, Pattern Recognition and Machine Learning, ch. 11 (sampling methods)",u:"https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/",req:true},
{min:240,t:"Koller and Friedman, Probabilistic Graphical Models, ch. 12 (particle-based approximate inference)",u:"https://mitpress.mit.edu/9780262013192/probabilistic-graphical-models/",req:false},
{min:90,t:"Betancourt, A Conceptual Introduction to Hamiltonian Monte Carlo (2017)",u:"https://arxiv.org/abs/1701.02434",req:false}],
ex:[
{t:"num",q:md`Evidence has probability $0.002$. On average, how many prior samples must rejection sampling draw to keep 1,000?`,a:500000,tol:0,why:md`Each sample is kept with probability $P(\mathbf e) = 0.002$, so $1000/0.002 = 500{,}000$.`},
{t:"num",q:md`In the sprinkler network, with evidence Sprinkler = true and WetGrass = true, a likelihood-weighting sample draws Cloudy = false and Rain = false. What is its weight, given $P(s\mid\neg c) = 0.5$ and $P(w\mid s, \neg r) = 0.9$?`,a:0.45,tol:1e-9,why:md`The weight is the product of the evidence probabilities given their sampled parents: $0.5\times0.9 = 0.45$.`},
{t:"mc",q:md`A Markov chain's transition kernel $T$ satisfies detailed balance with respect to $\pi$. What follows?`,o:[md`$\pi$ is a stationary distribution of the chain`,md`The chain converges to $\pi$ from every start, whatever else is true`,md`Successive samples are independent`,md`$\pi$ is uniform`],a:0,why:md`Summing $\pi(x)T(x\to x') = \pi(x')T(x'\to x)$ over $x$ gives $\pi T = \pi$. Convergence additionally needs irreducibility and aperiodicity, and MCMC samples are correlated.`},
{t:"num",q:md`Random-walk Metropolis with a symmetric proposal is at a state of (unnormalised) density 0.2 and proposes one of density 0.05. What is the acceptance probability?`,a:0.25,tol:1e-9,why:md`$\min(1, 0.05/0.2) = 0.25$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Gibbs sampling in a Bayesian network needs only each variable's Markov blanket","Metropolis–Hastings needs the target's normalising constant","Likelihood weighting is a form of importance sampling","A high acceptance rate always indicates a well-tuned random-walk sampler","Running several chains from dispersed starting points helps diagnose non-convergence"],a:[0,2,4],why:md`The normaliser cancels in the acceptance ratio. Very high acceptance usually means tiny steps and slow mixing.`},
{t:"proof",q:md`Metropolis–Hastings proposes $x'\sim q(x'\mid x)$ and accepts with probability $A(x\to x') = \min\big(1, \frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)}\big)$. Prove that its transition kernel satisfies detailed balance with respect to $\pi$ for $x\ne x'$.`,sol:md`For $x\ne x'$ the kernel is $T(x\to x') = q(x'\mid x)A(x\to x')$. Then
$$\pi(x)T(x\to x') = \pi(x)q(x'\mid x)\min\Big(1, \frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)}\Big) = \min\big(\pi(x)q(x'\mid x),\ \pi(x')q(x\mid x')\big).$$
This expression is symmetric in $x$ and $x'$, so it also equals $\pi(x')T(x'\to x)$. (The case $x = x'$ is trivial.) Hence detailed balance holds, and $\pi$ is stationary. ∎`}
],
lab:{title:"Lab: rejection sampling, likelihood weighting, Gibbs and Metropolis–Hastings",pkgs:[],
prompt:md`Networks use the format of module 1. Use \`random.Random(seed)\` for all randomness.

1. \`topo_order(bn)\`, \`p_true(bn, var, assignment)\` and \`prior_sample(bn, rng)\`.
2. \`rejection_sampling(bn, q, ev, n, seed)\`: return \`(estimate, kept)\`.
3. \`likelihood_weighting(bn, q, ev, n, seed)\`: return the estimate of $P(q = \text{True}\mid ev)$.
4. \`gibbs(bn, q, ev, n, seed, burn=1000)\`: start from a prior sample with the evidence imposed, sweep over the non-evidence variables in sorted order, resampling each from its Markov-blanket conditional, and average $[q]$ over the \`n\` sweeps after burn-in.
5. \`metropolis_hastings(logp, x0, step, n, seed)\`: Gaussian random-walk proposals with standard deviation \`step\`. Return \`(samples, acceptance_rate)\`.`,
starter:md`import math, random

def topo_order(bn):
    pass

def p_true(bn, var, a):
    pass

def prior_sample(bn, rng):
    pass

def rejection_sampling(bn, q, ev, n, seed=0):
    pass

def likelihood_weighting(bn, q, ev, n, seed=0):
    pass

def gibbs(bn, q, ev, n, seed=0, burn=1000):
    pass

def metropolis_hastings(logp, x0, step, n, seed=0):
    pass
`,
tests:md`import random, math, statistics
T, F = True, False
sprinkler = {"C": ((), {(): 0.5}),
             "S": (("C",), {(T,): 0.1, (F,): 0.5}),
             "R": (("C",), {(T,): 0.8, (F,): 0.2}),
             "W": (("S", "R"), {(T, T): 0.99, (T, F): 0.90, (F, T): 0.90, (F, F): 0.0})}
order = topo_order(sprinkler)
assert order.index("C") < order.index("S") < order.index("W") and order.index("R") < order.index("W")
rng = random.Random(0)
freq = sum(prior_sample(sprinkler, rng)["R"] for _ in range(20000)) / 20000
assert abs(freq - 0.5) < 0.02, "P(Rain) = 0.5 in the sprinkler network"
truth = 0.3204
est, kept = rejection_sampling(sprinkler, "R", {"S": T, "W": T}, 20000, seed=1)
assert abs(est - truth) < 0.03, f"rejection sampling estimate {est:.3f}, truth {truth}"
assert 4500 < kept < 6500, "only about 28% of samples are consistent with the evidence: that is the waste rejection sampling suffers"
lw = likelihood_weighting(sprinkler, "R", {"S": T, "W": T}, 20000, seed=2)
assert abs(lw - truth) < 0.02, f"likelihood weighting estimate {lw:.3f}, truth {truth}"
gb = gibbs(sprinkler, "R", {"S": T, "W": T}, 20000, seed=3)
assert abs(gb - truth) < 0.03, f"Gibbs estimate {gb:.3f}, truth {truth}"
xs, acc = metropolis_hastings(lambda x: -0.5 * x * x, 3.0, 1.0, 40000, seed=4)
xs = xs[2000:]
assert abs(statistics.mean(xs)) < 0.1 and abs(statistics.pvariance(xs) - 1) < 0.1, "MH targeting N(0, 1) should reproduce its mean and variance"
assert 0.5 < acc < 0.85, "a unit step on N(0, 1) should accept about 70% of proposals"
_, acc_big = metropolis_hastings(lambda x: -0.5 * x * x, 0.0, 50.0, 5000, seed=5)
assert acc_big < 0.1, "huge steps are almost always rejected"
print("all good")
`,
solution:md`import math, random

def topo_order(bn):
    order, seen = [], set()
    def visit(v):
        if v not in seen:
            seen.add(v)
            for q in bn[v][0]:
                visit(q)
            order.append(v)
    for v in sorted(bn):
        visit(v)
    return order

def p_true(bn, var, a):
    parents, cpt = bn[var]
    return cpt[tuple(a[q] for q in parents)]

def prior_sample(bn, rng):
    a = {}
    for v in topo_order(bn):
        a[v] = rng.random() < p_true(bn, v, a)
    return a

def rejection_sampling(bn, q, ev, n, seed=0):
    rng = random.Random(seed)
    hit = kept = 0
    for _ in range(n):
        a = prior_sample(bn, rng)
        if all(a[k] == v for k, v in ev.items()):
            kept += 1
            hit += a[q]
    return (hit / kept if kept else float("nan")), kept

def likelihood_weighting(bn, q, ev, n, seed=0):
    rng = random.Random(seed)
    order = topo_order(bn)
    num = den = 0.0
    for _ in range(n):
        a, w = {}, 1.0
        for v in order:
            p = p_true(bn, v, a)
            if v in ev:
                a[v] = ev[v]
                w *= p if ev[v] else 1 - p
            else:
                a[v] = rng.random() < p
        den += w
        if a[q]:
            num += w
    return num / den

def gibbs(bn, q, ev, n, seed=0, burn=1000):
    rng = random.Random(seed)
    children = {v: [c for c in bn if v in bn[c][0]] for v in bn}
    a = prior_sample(bn, rng)
    a.update(ev)
    free = [v for v in sorted(bn) if v not in ev]
    hits = 0
    for t in range(burn + n):
        for v in free:
            w = []
            for val in (True, False):
                a[v] = val
                p = p_true(bn, v, a)
                s = p if val else 1 - p
                for c in children[v]:
                    pc = p_true(bn, c, a)
                    s *= pc if a[c] else 1 - pc
                w.append(s)
            a[v] = rng.random() < w[0] / (w[0] + w[1])
        if t >= burn:
            hits += a[q]
    return hits / n

def metropolis_hastings(logp, x0, step, n, seed=0):
    rng = random.Random(seed)
    x, lx = x0, logp(x0)
    out, acc = [], 0
    for _ in range(n):
        y = x + rng.gauss(0, step)
        ly = logp(y)
        if math.log(rng.random() + 1e-300) < ly - lx:
            x, lx = y, ly
            acc += 1
        out.append(x)
    return out, acc / n
`}},
{id:"pgm4",title:"Temporal models: HMMs, Kalman filters and particle filters",
brief:md`
## Reasoning over time

Many problems have a hidden state that evolves over time and is observed only through noisy measurements: a robot's position, a speaker's phonemes, a patient's condition, a stock's volatility, the topic of a conversation. **Dynamic Bayesian networks** model this with a repeating structure: a hidden state $X_t$ that depends on $X_{t-1}$ (the **transition model**), and an observation $E_t$ that depends on $X_t$ (the **sensor model**). Two assumptions make it tractable: the **Markov assumption** (the state at $t$ depends on the past only through $X_{t-1}$) and **stationarity** (the models don't change with $t$).

Four inference tasks recur:

- **Filtering**: $P(X_t\mid e_{1:t})$, the belief state now, given everything so far. This is what a robot or a tracker needs.
- **Prediction**: $P(X_{t+k}\mid e_{1:t})$ for $k > 0$.
- **Smoothing**: $P(X_k\mid e_{1:t})$ for $k < t$, a better estimate of a past state using later evidence.
- **Most likely explanation**: $\arg\max_{x_{1:t}}P(x_{1:t}\mid e_{1:t})$, the Viterbi path (DE 203).

## Hidden Markov models and the forward algorithm

When the state is a single discrete variable with $S$ values, the model is a **hidden Markov model** with initial distribution $\pi$, transition matrix $A_{ij} = P(X_t = j\mid X_{t-1} = i)$ and emission matrix $B_{jk} = P(E_t = k\mid X_t = j)$. Filtering is a recursion: predict with the transition model, then update with the evidence and renormalise,
$$f_t(j) = P(X_t = j\mid e_{1:t})\propto B_{j,e_t}\sum_if_{t-1}(i)A_{ij}.$$
In matrix form, $f_t\propto(f_{t-1}A)\odot B_{:,e_t}$. Each step costs $O(S^2)$, and the cost per step does not grow with $t$: that is what makes **online** tracking possible.

**Smoothing** adds a backward pass. Define $b_t(i) = P(e_{t+1:T}\mid X_t = i)$, computed from the end: $b_T = 1$ and $b_t(i) = \sum_jA_{ij}B_{j,e_{t+1}}b_{t+1}(j)$. Then $P(X_t\mid e_{1:T})\propto f_t\odot b_t$. This **forward–backward algorithm** is belief propagation on a chain (module 2), and it is the E-step of the Baum–Welch algorithm that trains HMMs (module 5).

:::pitfall Underflow, again
The unnormalised forward quantity $\alpha_t(j) = P(e_{1:t}, X_t = j)$ shrinks geometrically with $t$ and underflows within a few hundred steps. Normalise at every step and keep the normalisers $c_t = P(e_t\mid e_{1:t-1})$: their logarithms sum to the log-likelihood, $\log P(e_{1:T}) = \sum_t\log c_t$. Scale the backward messages by the same $c_t$. The lab's 5,000-step test fails without this.
:::

## Kalman filters

When the state is continuous and the models are **linear with Gaussian noise**, the belief state stays Gaussian forever, and filtering reduces to updating a mean and a covariance. In one dimension, with a random-walk transition $x_t = x_{t-1} + w_t$, $w_t\sim\mathcal N(0, q)$, and observation $z_t = x_t + v_t$, $v_t\sim\mathcal N(0, r)$:

1. **Predict:** $\mu^- = \mu$, $P^- = P + q$. Uncertainty grows.
2. **Update:** with the **Kalman gain** $K = P^-/(P^- + r)$, set $\mu = \mu^- + K(z_t - \mu^-)$ and $P = (1 - K)P^-$. Uncertainty shrinks.

The gain is a precision-weighted compromise: if the prediction is uncertain ($P^-\gg r$), $K\approx1$ and the filter trusts the measurement; if the sensor is noisy ($r\gg P^-$), $K\approx0$ and it trusts the prediction. The update is exactly Bayes' rule for a Gaussian prior and a Gaussian likelihood (DE 104's conjugate update). The variance recursion doesn't depend on the data and converges to a fixed point: the steady-state predicted variance solves $P^2 - qP - qr = 0$.

Kalman's 1960 filter navigated the Apollo spacecraft and is in every GPS receiver, phone and autopilot. Nonlinear systems use the extended or unscented Kalman filter, which linearise around the current estimate.

:::check In the update step, what happens to the posterior variance if $r\to0$? If $r\to\infty$?
As $r\to0$ (a perfect sensor), $K\to1$ and $P\to0$: the state is known exactly. As $r\to\infty$, $K\to0$ and $P = P^-$: the measurement is ignored, and uncertainty grows by $q$ every step.
:::

## Particle filters

For nonlinear, non-Gaussian models, represent the belief by a cloud of $N$ samples, **particles**. Each step:

1. **Propagate** each particle through the transition model (sample its next state).
2. **Weight** each particle by the likelihood of the new observation, $P(e_t\mid x_t^{(i)})$.
3. **Resample** $N$ particles with probability proportional to their weights.

This is likelihood weighting (module 3) made sequential, and resampling is what prevents the weight degeneracy that plagues plain importance sampling over long sequences: particles in unlikely regions die out, and those in likely regions multiply. Particle filters localise robots (Monte Carlo localisation, Thrun, Burgard and Fox's *Probabilistic Robotics*), track objects in video, and estimate hidden states in epidemiology and finance. With linear-Gaussian models, they converge to the Kalman filter's answer as $N$ grows, which is how the lab checks your implementation.

:::example Why resampling matters
Without resampling, after $t$ steps each particle's weight is a product of $t$ likelihoods. These products spread out exponentially, and within a few dozen steps one particle carries nearly all the weight: the effective sample size collapses to 1. Resampling resets the weights to uniform at each step, at the cost of some sample diversity, which is why particle filters for slowly mixing systems add small "jitter" moves after resampling.
:::

## From HMMs to sequence models

HMMs and Kalman filters were the standard sequence models for decades, in speech recognition until about 2012 and in tracking still today. Recurrent neural networks replaced the fixed transition matrix with a learned nonlinear update, and **state-space models** such as S4 and Mamba, current alternatives to transformers for long sequences, are linear dynamical systems at heart: the same recursion as the Kalman filter's predict step, computed in parallel with the scan algorithm.

## In the lab

You will implement the scaled forward–backward algorithm, checked against enumeration over every state path and run on 5,000 steps, a one-dimensional Kalman filter whose variance must reach the analytic fixed point, and a particle filter that must track the Kalman filter's mean.
`,
read:[
{min:240,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 14 (probabilistic reasoning over time)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:150,t:"Bishop, Pattern Recognition and Machine Learning, ch. 13 (sequential data)",u:"https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/",req:true},
{min:60,t:"Kalman, A New Approach to Linear Filtering and Prediction Problems (1960)",u:"https://doi.org/10.1115/1.3662552",req:false},
{min:180,t:"Thrun, Burgard and Fox, Probabilistic Robotics, ch. 2–4 (recursive state estimation, Gaussian and nonparametric filters)",u:"http://www.probabilistic-robotics.org/",req:false}],
ex:[
{t:"num",q:md`AIMA's umbrella world: two states (rain, no rain), transitions $P(\text{rain}_t\mid\text{rain}_{t-1}) = 0.7$ and $P(\text{rain}_t\mid\neg\text{rain}_{t-1}) = 0.3$, sensor $P(\text{umbrella}\mid\text{rain}) = 0.9$ and $P(\text{umbrella}\mid\neg\text{rain}) = 0.2$, prior $(0.5, 0.5)$. The umbrella appears on day 1. What is $P(\text{rain}_1\mid u_1)$? (3 decimal places)`,a:0.818182,tol:1e-3,why:md`The prediction is $(0.5, 0.5)$. Updating gives $(0.45, 0.10)$, which normalises to $0.45/0.55\approx0.818$.`},
{t:"num",q:md`A one-dimensional Kalman filter has predicted variance $P^- = 3$ and measurement noise variance $r = 1$. What is the Kalman gain?`,a:0.75,tol:1e-9,why:md`$K = P^-/(P^- + r) = 3/4$.`},
{t:"num",q:md`With the same numbers, what is the posterior variance after the update?`,a:0.75,tol:1e-9,why:md`$(1 - K)P^- = 0.25\times3 = 0.75$, which equals $P^-r/(P^- + r)$, the harmonic combination of the two variances.`},
{t:"mc",q:md`Why does a particle filter resample at every step?`,o:["To stop a few particles from carrying all the weight after many multiplicative updates","To make the particles independent of the observations","To reduce the number of particles","Because the transition model is nonlinear"],a:0,why:md`Without resampling, the weights become degenerate within a few dozen steps and the effective sample size collapses to about 1.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Filtering in an HMM costs O(S²) per time step, independent of t","The forward–backward algorithm is belief propagation on a chain","The Kalman filter's variance recursion depends on the observed data","For linear-Gaussian models, the filtering distribution stays Gaussian","Smoothing can use evidence that arrives after the time being estimated"],a:[0,1,3,4],why:md`The variance update uses only $q$, $r$ and the previous variance, not the measurements, so it can be precomputed.`},
{t:"proof",q:md`Prior $x\sim\mathcal N(\mu^-, P^-)$ and measurement $z\mid x\sim\mathcal N(x, r)$. Show that the posterior is $\mathcal N(\mu, P)$ with $K = P^-/(P^- + r)$, $\mu = \mu^- + K(z - \mu^-)$ and $P = (1 - K)P^-$.`,sol:md`The log-posterior is, up to a constant,
$$-\frac{(x - \mu^-)^2}{2P^-} - \frac{(z - x)^2}{2r},$$
a quadratic in $x$, so the posterior is Gaussian. Its precision is the coefficient of $-x^2/2$:
$$\frac1P = \frac1{P^-} + \frac1r = \frac{P^- + r}{P^-r},\qquad\text{so } P = \frac{P^-r}{P^- + r} = \Big(1 - \frac{P^-}{P^- + r}\Big)P^- = (1 - K)P^-.$$
The mean is the precision-weighted average, from the coefficient of $x$:
$$\mu = P\Big(\frac{\mu^-}{P^-} + \frac zr\Big) = \frac{r\mu^- + P^-z}{P^- + r} = \mu^- + \frac{P^-}{P^- + r}(z - \mu^-) = \mu^- + K(z - \mu^-).$$ ∎`}
],
lab:{title:"Lab: forward–backward, Kalman and particle filters",pkgs:["numpy"],
prompt:md`1. \`forward_backward(pi, A, B, obs)\`: \`A[i, j]\` $= P(X_t = j\mid X_{t-1} = i)$ and \`B[j, k]\` $= P(E_t = k\mid X_t = j)$. Return \`(posteriors, loglik)\`: a $T\times S$ array of smoothed marginals and $\log P(e_{1:T})$ in nats. Normalise at every step.
2. \`kalman_1d(zs, q, r, x0, p0)\`: the random-walk model from the briefing. Return arrays of posterior means and variances, one per measurement.
3. \`particle_filter(zs, n, q, r, x0, p0, seed)\`: initialise \`n\` particles from $\mathcal N(x_0, p_0)$ using \`np.random.default_rng(seed)\`; at each step propagate, weight (in log space, subtracting the maximum), record the weighted mean, and resample. Return the array of means.`,
starter:md`import numpy as np

def forward_backward(pi, A, B, obs):
    pass

def kalman_1d(zs, q, r, x0, p0):
    pass

def particle_filter(zs, n, q, r, x0, p0, seed=0):
    pass
`,
tests:md`import numpy as np, itertools
rng = np.random.default_rng(4)
pi = np.array([0.5, 0.5]); A = np.array([[0.7, 0.3], [0.3, 0.7]]); B = np.array([[0.9, 0.1], [0.2, 0.8]])
obs = [0, 0, 1, 0, 0]
post, ll = forward_backward(pi, A, B, obs)
assert post.shape == (5, 2) and np.allclose(post.sum(1), 1)
def brute(pi, A, B, obs):
    S = len(pi); T = len(obs); P = np.zeros((T, S)); tot = 0.0
    for path in itertools.product(range(S), repeat=T):
        p = pi[path[0]] * B[path[0], obs[0]]
        for t in range(1, T): p *= A[path[t - 1], path[t]] * B[path[t], obs[t]]
        tot += p
        for t in range(T): P[t, path[t]] += p
    return P / tot, np.log(tot)
bp, bl = brute(pi, A, B, obs)
assert np.allclose(post, bp) and abs(ll - bl) < 1e-10, "smoothed posteriors and log-likelihood must match enumeration"
for _ in range(10):
    S, V, T = 3, 4, 6
    pi2 = rng.dirichlet(np.ones(S)); A2 = rng.dirichlet(np.ones(S), S); B2 = rng.dirichlet(np.ones(V), S)
    o = list(rng.integers(0, V, T))
    p2, l2 = forward_backward(pi2, A2, B2, o); bp2, bl2 = brute(pi2, A2, B2, o)
    assert np.allclose(p2, bp2) and abs(l2 - bl2) < 1e-9
long = list(rng.integers(0, 2, 5000))
pl, lll = forward_backward(pi, A, B, long)
assert np.isfinite(lll) and lll < -1000 and np.allclose(pl.sum(1), 1), "use scaling: 5,000 steps must not underflow"
q, r = 0.1, 1.0
true = np.cumsum(rng.normal(0, np.sqrt(q), 300)); zs = true + rng.normal(0, np.sqrt(r), 300)
m, v = kalman_1d(zs, q, r, 0.0, 1.0)
pinf = (q + np.sqrt(q * q + 4 * q * r)) / 2
assert abs(v[-1] - pinf * r / (pinf + r)) < 1e-6, "the posterior variance converges to the Riccati fixed point"
assert np.mean((m - true) ** 2) < np.mean((zs - true) ** 2) / 2, "filtering should beat the raw measurements by a wide margin"
pm = particle_filter(zs, 2000, q, r, 0.0, 1.0, seed=5)
assert np.mean(np.abs(pm - m)) < 0.1, "with 2,000 particles the particle filter should track the exact Kalman mean"
print("all good")
`,
solution:md`import numpy as np

def forward_backward(pi, A, B, obs):
    pi, A, B = (np.asarray(x, float) for x in (pi, A, B))
    T, S = len(obs), len(pi)
    alpha = np.zeros((T, S)); c = np.zeros(T)
    a = pi * B[:, obs[0]]
    c[0] = a.sum(); alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[:, obs[t]]
        c[t] = a.sum(); alpha[t] = a / c[t]
    beta = np.ones((T, S))
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (B[:, obs[t + 1]] * beta[t + 1])) / c[t + 1]
    post = alpha * beta
    post /= post.sum(axis=1, keepdims=True)
    return post, float(np.log(c).sum())

def kalman_1d(zs, q, r, x0, p0):
    x, p = x0, p0
    ms, vs = [], []
    for z in zs:
        p = p + q
        k = p / (p + r)
        x = x + k * (z - x)
        p = (1 - k) * p
        ms.append(x); vs.append(p)
    return np.array(ms), np.array(vs)

def particle_filter(zs, n, q, r, x0, p0, seed=0):
    rng = np.random.default_rng(seed)
    parts = rng.normal(x0, np.sqrt(p0), n)
    means = []
    for z in zs:
        parts = parts + rng.normal(0, np.sqrt(q), n)
        logw = -0.5 * (z - parts) ** 2 / r
        w = np.exp(logw - logw.max()); w /= w.sum()
        means.append(float(w @ parts))
        parts = parts[rng.choice(n, n, p=w)]
    return np.array(means)
`}},
{id:"pgm5",title:"Learning: parameters, EM and model selection",
brief:md`
## Learning graphical models from data

So far the network's numbers were given. In practice they must be **learned**, and sometimes the structure too. Learning splits along two axes: whether you learn parameters or structure, and whether the data are **complete** (every variable observed in every example) or have **hidden variables** and missing values.

## Parameters from complete data

With complete data, the log-likelihood of a Bayesian network decomposes into a sum over nodes:
$$\log P(\mathcal D\mid\theta) = \sum_{m=1}^M\sum_i\log P\big(x_i^{(m)}\mid\text{pa}_i^{(m)}; \theta_i\big),$$
so each CPT can be estimated separately. For a discrete CPT the maximum-likelihood estimate is just counting:
$$\hat\theta_{x\mid\mathbf u} = \frac{N(x, \mathbf u)}{N(\mathbf u)},$$
the fraction of examples with parent configuration $\mathbf u$ in which $X = x$.

**Bayesian estimation.** Counting fails on rare configurations: with zero observations of some $(x, \mathbf u)$, maximum likelihood assigns probability zero, and any test case containing it gets likelihood zero. Put a **Dirichlet** prior $\text{Dir}(\alpha_1, \ldots, \alpha_K)$ on each distribution. It is **conjugate** to the categorical, so the posterior is $\text{Dir}(\alpha_1 + N_1, \ldots, \alpha_K + N_K)$, with mean
$$\mathbb E[\theta_k\mid\mathcal D] = \frac{N_k + \alpha_k}{N + \sum_j\alpha_j}.$$
With all $\alpha_k = 1$ (a uniform prior) this is **Laplace's add-one smoothing**, and with every $\alpha_k$ equal to a constant $k$ it is the add-$k$ smoothing of DE 204's bigram model. The $\alpha_k$ act as **pseudo-counts**: imaginary prior observations.

:::check A coin lands heads 3 times in 3 flips. What are the maximum-likelihood estimate and the posterior mean under a uniform Beta(1, 1) prior?
Maximum likelihood says $P(\text{heads}) = 1$, which no sensible person believes. The posterior is Beta(4, 1), with mean $4/5 = 0.8$. Laplace's rule of succession gives $(s + 1)/(n + 2)$.
:::

## Hidden variables and the EM algorithm

Often the variables that matter most are never observed: the cluster a data point belongs to, the true disease behind the symptoms, the hidden state of an HMM. The likelihood then involves a sum over the hidden values, $\log\sum_zp(x, z\mid\theta)$, which no longer decomposes and has no closed-form maximum.

The **expectation–maximisation** algorithm (Dempster, Laird and Rubin, 1977) alternates two steps:

- **E-step.** Using the current parameters, compute the posterior over the hidden variables for every example: the **responsibilities** $r_{mk} = P(z_m = k\mid x_m; \theta^{\text{old}})$.
- **M-step.** Re-estimate the parameters as if the data were complete, with each example counted fractionally according to its responsibilities.

**Why it works.** For any distribution $q(z)$, Jensen's inequality gives a lower bound on the log-likelihood, the **evidence lower bound** (ELBO):
$$\log p(x\mid\theta) = \log\sum_zq(z)\frac{p(x, z\mid\theta)}{q(z)}\ge\sum_zq(z)\log\frac{p(x, z\mid\theta)}{q(z)} = \mathcal L(q, \theta).$$
The gap is exactly $D_{\mathrm{KL}}\big(q(z)\,\|\,p(z\mid x, \theta)\big)$ (DE 204). The E-step sets $q$ to the posterior, closing the gap so the bound touches the log-likelihood. The M-step maximises the bound over $\theta$. The log-likelihood therefore **never decreases**. EM converges to a local maximum (or saddle point) and is sensitive to initialisation, so run it from several starts.

:::example EM for a Gaussian mixture
A mixture of $K$ Gaussians has weights $w_k$, means $\mu_k$ and variances $\sigma_k^2$. The E-step computes
$$r_{mk} = \frac{w_k\mathcal N(x_m; \mu_k, \sigma_k^2)}{\sum_jw_j\mathcal N(x_m; \mu_j, \sigma_j^2)}.$$
The M-step sets $N_k = \sum_mr_{mk}$, $w_k = N_k/M$, $\mu_k = \frac1{N_k}\sum_mr_{mk}x_m$, and $\sigma_k^2 = \frac1{N_k}\sum_mr_{mk}(x_m - \mu_k)^2$: weighted versions of the usual estimates. As the variances shrink to zero, responsibilities become hard assignments and EM becomes **$k$-means**.
:::

:::pitfall The likelihood of a Gaussian mixture is unbounded
Put one component's mean exactly on a data point and let its variance go to zero: that point's density goes to infinity, so the likelihood does too. EM can collapse into such a degenerate solution, especially with many components. Floors on the variance, priors on the parameters (giving MAP estimation instead of maximum likelihood), or discarding collapsed components are the standard fixes.
:::

The same structure gives **Baum–Welch** for HMMs (the E-step is forward–backward from module 4), the training of latent topic models, and the **variational autoencoder**, which replaces the exact E-step with an encoder network that predicts $q(z\mid x)$ and maximises the ELBO by gradient descent.

## Choosing model complexity

More mixture components, more edges or more hidden states always increase the training likelihood, so likelihood alone cannot choose the model size. The **Bayesian information criterion**
$$\text{BIC} = -2\log p(\mathcal D\mid\hat\theta) + d\log N,$$
where $d$ is the number of free parameters and $N$ the number of examples, approximates $-2$ times the log of the **marginal likelihood** $p(\mathcal D\mid\text{model})$ for large $N$. Lower is better. The penalty $d\log N$ is the price of each parameter. A $K$-component one-dimensional Gaussian mixture has $d = 3K - 1$: $K$ means, $K$ variances and $K - 1$ free weights.

## Structure learning

Learning the graph itself is harder. **Score-based** methods search over DAGs for the one maximising a score such as BIC or the Bayesian marginal likelihood (BDe); the search space is super-exponential, and finding the optimal structure is NP-hard (Chickering, 1996), so greedy hill-climbing over edge additions, deletions and reversals is standard. **Constraint-based** methods, like the PC algorithm (Spirtes, Glymour and Scheines), run conditional independence tests and assemble a graph consistent with them. Both can identify the structure only up to its **Markov equivalence class**: $X\to Y$ and $X\leftarrow Y$ encode the same independences, so data alone cannot orient that edge without further assumptions, which is the central problem of module 7.

## In the lab

You will implement the Dirichlet posterior mean, the log-likelihood of a Gaussian mixture computed stably with log-sum-exp, EM for a one-dimensional Gaussian mixture (whose log-likelihood the tests check never decreases), and BIC, which must pick the true number of components.
`,
read:[
{min:180,t:"Bishop, Pattern Recognition and Machine Learning, ch. 9 (mixture models and EM)",u:"https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/",req:true},
{min:120,t:"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 20 (learning probabilistic models)",u:"https://aima.cs.berkeley.edu/",req:true},
{min:90,t:"Dempster, Laird and Rubin, Maximum Likelihood from Incomplete Data via the EM Algorithm (1977)",u:"https://doi.org/10.1111/j.2517-6161.1977.tb01600.x",req:false},
{min:240,t:"Koller and Friedman, Probabilistic Graphical Models, ch. 17–19 (parameter estimation, structure learning, partially observed data)",u:"https://mitpress.mit.edu/9780262013192/probabilistic-graphical-models/",req:false}],
ex:[
{t:"num",q:md`A coin lands heads 3 times in 3 flips. What is the posterior mean of $P(\text{heads})$ under a uniform Beta(1, 1) prior?`,a:0.8,tol:1e-9,why:md`The posterior is Beta(4, 1), with mean $4/5$.`},
{t:"num",q:md`How many free parameters does a one-dimensional Gaussian mixture with 4 components have?`,a:11,tol:0,why:md`4 means, 4 variances and 3 free weights (they sum to 1): $3K - 1 = 11$.`},
{t:"num",q:md`A two-component mixture has equal weights, unit variances and means 0 and 2. What is the responsibility of the first component for the point $x = 0.5$? (4 decimal places)`,a:0.731059,tol:2e-4,why:md`$r_1 = \frac{e^{-0.125}}{e^{-0.125} + e^{-1.125}} = \frac1{1 + e^{-1}}\approx0.7311$.`},
{t:"mc",q:md`What does each iteration of EM guarantee?`,o:["The observed-data log-likelihood does not decrease","The global maximum of the likelihood is reached","The parameters converge in one step","The complete-data likelihood is computed exactly"],a:0,why:md`EM maximises a lower bound that touches the log-likelihood at the current parameters, so the likelihood can only go up. It can still get stuck in local maxima.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["With complete data, a Bayesian network's log-likelihood decomposes into one term per CPT","Laplace smoothing is the posterior mean under a uniform Dirichlet prior","The likelihood of a Gaussian mixture is bounded above","BIC's penalty grows with both the number of parameters and the number of examples","Data alone can always determine the direction of every edge in a Bayesian network"],a:[0,1,3],why:md`Shrinking a component onto one data point drives the mixture likelihood to infinity. Markov-equivalent graphs encode the same independences, so some edge directions cannot be identified from data alone.`},
{t:"proof",q:md`For any distribution $q(z)$, define $\mathcal L(q, \theta) = \sum_zq(z)\log\frac{p(x, z\mid\theta)}{q(z)}$. Prove that $\log p(x\mid\theta) - \mathcal L(q, \theta) = D_{\mathrm{KL}}\big(q(z)\,\|\,p(z\mid x, \theta)\big)$, and conclude that EM never decreases the log-likelihood.`,sol:md`Write $p(x, z\mid\theta) = p(z\mid x, \theta)p(x\mid\theta)$. Then
$$\mathcal L(q, \theta) = \sum_zq(z)\log p(x\mid\theta) + \sum_zq(z)\log\frac{p(z\mid x, \theta)}{q(z)} = \log p(x\mid\theta) - D_{\mathrm{KL}}\big(q\,\|\,p(z\mid x, \theta)\big).$$
Rearranging gives the identity.

EM: the E-step sets $q = p(z\mid x, \theta^{\text{old}})$, making the divergence zero, so $\mathcal L(q, \theta^{\text{old}}) = \log p(x\mid\theta^{\text{old}})$. The M-step chooses $\theta^{\text{new}}$ with $\mathcal L(q, \theta^{\text{new}})\ge\mathcal L(q, \theta^{\text{old}})$. Since the divergence is non-negative (Gibbs' inequality),
$$\log p(x\mid\theta^{\text{new}})\ge\mathcal L(q, \theta^{\text{new}})\ge\mathcal L(q, \theta^{\text{old}}) = \log p(x\mid\theta^{\text{old}}).$$ ∎`}
],
lab:{title:"Lab: Dirichlet smoothing, EM for Gaussian mixtures and BIC",pkgs:["numpy"],
prompt:md`1. \`dirichlet_posterior_mean(counts, alpha)\`: the posterior mean under a symmetric Dirichlet prior with parameter \`alpha\`.
2. \`gmm_loglik(x, w, mu, var)\`: the log-likelihood of 1-D data under a mixture, computed with log-sum-exp.
3. \`em_gmm(x, k, iters=200, seed=0)\`: initialise means with \`np.random.default_rng(seed).choice(x, k, replace=False)\`, variances at the data variance and uniform weights. Run \`iters\` EM iterations (floor variances at \`1e-6\`). Return \`(w, mu, var, history)\` where \`history\` holds the log-likelihood before the first iteration and after each one.
4. \`bic(loglik, n_params, n)\`.`,
starter:md`import numpy as np

def dirichlet_posterior_mean(counts, alpha):
    pass

def gmm_loglik(x, w, mu, var):
    pass

def em_gmm(x, k, iters=200, seed=0):
    pass

def bic(loglik, n_params, n):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(6)
assert np.allclose(dirichlet_posterior_mean([0, 0, 3], 1.0), [1/6, 1/6, 4/6]), "add-one (Laplace) smoothing is the posterior mean under a uniform Dirichlet prior"
assert np.allclose(dirichlet_posterior_mean([2, 8], 0.0), [0.2, 0.8]), "alpha = 0 recovers the maximum-likelihood estimate"
x = np.concatenate([rng.normal(-2, 0.5, 600), rng.normal(3, 1.0, 400)])
rng.shuffle(x)
w, mu, var, hist = em_gmm(x, 2, 200, seed=1)
assert all(b >= a - 1e-8 for a, b in zip(hist, hist[1:])), "EM must never decrease the log-likelihood"
o = np.argsort(mu); w, mu, var = w[o], mu[o], var[o]
assert np.allclose(w, [0.6, 0.4], atol=0.04) and np.allclose(mu, [-2, 3], atol=0.15) and np.allclose(var, [0.25, 1.0], atol=0.15), f"EM should recover the mixture: {w}, {mu}, {var}"
assert abs(hist[-1] - gmm_loglik(x, w, mu, var)) < 1e-6
scores = []
for k in range(1, 5):
    best = max((em_gmm(x, k, 150, seed=s)[3][-1] for s in range(3)))
    scores.append(bic(best, 3 * k - 1, len(x)))
assert int(np.argmin(scores)) == 1, f"BIC should choose 2 components, got scores {scores}"
print("all good")
`,
solution:md`import numpy as np

def dirichlet_posterior_mean(counts, alpha):
    c = np.asarray(counts, float) + alpha
    return c / c.sum()

def gmm_loglik(x, w, mu, var):
    x = np.asarray(x, float)[:, None]
    logp = np.log(w) - 0.5 * np.log(2 * np.pi * var) - 0.5 * (x - mu) ** 2 / var
    m = logp.max(axis=1, keepdims=True)
    return float((m.squeeze(1) + np.log(np.exp(logp - m).sum(axis=1))).sum())

def em_gmm(x, k, iters=200, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    w = np.ones(k) / k
    mu = rng.choice(x, k, replace=False)
    var = np.full(k, x.var())
    hist = [gmm_loglik(x, w, mu, var)]
    for _ in range(iters):
        logp = np.log(w) - 0.5 * np.log(2 * np.pi * var) - 0.5 * (x[:, None] - mu) ** 2 / var
        logp -= logp.max(axis=1, keepdims=True)
        R = np.exp(logp); R /= R.sum(axis=1, keepdims=True)
        Nk = R.sum(axis=0)
        w = Nk / len(x)
        mu = (R * x[:, None]).sum(axis=0) / Nk
        var = np.maximum((R * (x[:, None] - mu) ** 2).sum(axis=0) / Nk, 1e-6)
        hist.append(gmm_loglik(x, w, mu, var))
    return w, mu, var, hist

def bic(loglik, n_params, n):
    return -2 * loglik + n_params * np.log(n)
`}},
{id:"pgm6",title:"Markov networks and variational inference",
brief:md`
## Undirected models

Some dependencies have no natural direction. Neighbouring pixels in an image tend to share a label, neighbouring atoms in a magnet tend to align, and adjacent words in a tagging task constrain each other symmetrically. A **Markov network** (Markov random field) uses an undirected graph and defines the joint distribution through non-negative **potential functions** $\phi_c$ on the graph's cliques:
$$p(x) = \frac1Z\prod_c\phi_c(x_c),\qquad Z = \sum_x\prod_c\phi_c(x_c).$$
Writing $\phi_c = e^{\theta_c}$ gives the **Gibbs distribution** $p(x) = \frac1Z\exp\big(\sum_c\theta_c(x_c)\big)$, an exponential family (DE 204) whose log-partition function $\log Z$ is convex in the parameters.

**Independence.** In a Markov network, $X$ and $Y$ are independent given $Z$ whenever every path between them passes through $Z$: plain graph separation, with no colliders. The **Hammersley–Clifford theorem** says that for strictly positive distributions, the factorisation over cliques and these separation properties are equivalent. Directed and undirected models express different families of independences: a collider ($X\to Z\leftarrow Y$) cannot be expressed by any undirected graph on the same variables, and a four-cycle of mutual influences cannot be expressed by any DAG.

:::example The Ising model
Put a spin $s_i\in\{-1, +1\}$ on each node of a grid, and let
$$p(s)\propto\exp\Big(J\sum_{(i,j)\in E}s_is_j + h\sum_is_i\Big).$$
With $J > 0$, neighbouring spins prefer to agree; the field $h$ biases them towards $+1$. Ernst Ising studied this in 1925 as a model of ferromagnetism, and on an infinite two-dimensional grid with $h = 0$ it has a **phase transition**: below a critical coupling the spins are disordered, above it they spontaneously align. The same model is a prior for image denoising and segmentation, and a Boltzmann machine is an Ising model with learned, arbitrary couplings. Even on a 3×3 grid, computing $Z$ by brute force needs $2^9 = 512$ terms; on a 30×30 grid, $2^{900}$.
:::

**Conditional random fields** (Lafferty, McCallum and Pereira, 2001) are Markov networks conditioned on the input, $p(y\mid x)$. Linear-chain CRFs were the state of the art for named-entity recognition and part-of-speech tagging before neural networks, and CRF layers on top of neural encoders remained common for sequence labelling for years afterwards.

## Inference as optimisation

The partition function is the obstacle. Computing $Z$ for a general Markov network is #P-hard, and its log-derivatives give every marginal, so exact inference is as hard. Sampling (module 3) is one escape. **Variational inference** is the other: replace an intractable integral with an optimisation problem.

From module 5, for any distribution $q$,
$$\log Z = \max_q\Big(\mathbb E_q\Big[\sum_c\theta_c(x_c)\Big] + H(q)\Big),$$
with the maximum attained at $q = p$. (The difference between $\log Z$ and the objective for a given $q$ is $D_{\mathrm{KL}}(q\,\|\,p)\ge0$.) Restricting $q$ to a tractable family gives a **lower bound** on $\log Z$ and an approximation to $p$. The bracketed objective is the ELBO again.

**Mean field** takes $q$ fully factorised, $q(x) = \prod_iq_i(x_i)$. Optimising one factor at a time gives coordinate updates in which each variable sees the *average* effect of its neighbours. For the Ising model, with $m_i = \mathbb E_q[s_i]$,
$$m_i\leftarrow\tanh\Big(h + J\sum_{j\in N(i)}m_j\Big),$$
and the bound is
$$\log Z\ge J\sum_{(i,j)\in E}m_im_j + h\sum_im_i + \sum_iH_b\Big(\frac{1 + m_i}2\Big),$$
with $H_b$ the binary entropy in nats. Each coordinate update can only increase this bound.

:::pitfall Mean field is mode-seeking and overconfident
Mean field minimises $D_{\mathrm{KL}}(q\,\|\,p)$, the reverse KL of DE 204. On a strongly coupled Ising model with $h = 0$, the true distribution is symmetric with two modes (all up, all down) and zero average magnetisation, but mean field picks one mode, reporting $m_i\approx\pm1$ depending on where it starts. It also systematically underestimates variances, because a factorised $q$ cannot represent correlations. Variational Bayesian methods in deep learning inherit this overconfidence.
:::

:::check Mean-field updates on an Ising model with $J = 0$: what do they converge to, and is the bound tight?
With no couplings, each update gives $m_i = \tanh(h)$ immediately, which is the exact marginal. The true distribution is already fully factorised, so the family contains $p$, and the bound equals $\log Z = n\log(2\cosh h)$ exactly.
:::

## The variational toolbox

Mean field is the simplest member of a large family. **Loopy belief propagation** (module 2) turns out to be fixed-point iteration on a different approximation, the Bethe free energy (Yedidia, Freeman and Weiss, 2001), which is often more accurate than mean field because it keeps pairwise correlations. **Expectation propagation** matches moments instead of minimising reverse KL. And **stochastic variational inference** scales the ELBO to large datasets by minibatch gradient descent.

The idea that made variational inference central to modern machine learning is **amortisation**: instead of optimising a separate $q$ for each data point, train a neural network to output $q(z\mid x)$ directly. Combined with the **reparameterisation trick** (writing a sample from $q$ as a deterministic function of its parameters and some independent noise, so the ELBO can be differentiated), this gives the variational autoencoder (Kingma and Welling, 2013), and diffusion models are trained with an ELBO too. You will meet both in the Abyssal zone's generative models course.

## In the lab

You will compute the exact partition function and marginals of a 3×3 Ising model by enumeration, implement mean-field updates and the mean-field bound, and check that the bound never exceeds $\log Z$, is nearly tight for weak couplings, and breaks the model's symmetry at strong coupling.
`,
read:[
{min:180,t:"Koller and Friedman, Probabilistic Graphical Models, ch. 4 (undirected graphical models)",u:"https://mitpress.mit.edu/9780262013192/probabilistic-graphical-models/",req:true},
{min:90,t:"Blei, Kucukelbir and McAuliffe, Variational Inference: A Review for Statisticians (2017)",u:"https://arxiv.org/abs/1601.00670",req:true},
{min:120,t:"Bishop, Pattern Recognition and Machine Learning, section 8.3 and ch. 10 (Markov random fields; approximate inference)",u:"https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/",req:true},
{min:180,t:"Wainwright and Jordan, Graphical Models, Exponential Families, and Variational Inference, ch. 4–5",u:"https://people.eecs.berkeley.edu/~wainwrig/Papers/WaiJor08_FTML.pdf",req:false,note:"Belief propagation as the Bethe approximation, and mean field as a nonconvex inner approximation."}],
ex:[
{t:"num",q:md`An Ising model has 9 spins, $J = 0$ and $h = 0$. What is $\log Z$ in nats? (3 decimal places)`,a:6.238325,tol:1e-3,why:md`Every configuration has weight 1, so $Z = 2^9$ and $\log Z = 9\ln2\approx6.238$.`},
{t:"num",q:md`With $J = 0$ and field $h = 0.5$, what is the mean-field (and exact) magnetisation of each spin? (4 decimal places)`,a:0.462117,tol:2e-4,why:md`$\tanh(0.5)\approx0.4621$. Without couplings the model factorises, so mean field is exact.`},
{t:"mc",q:md`What does the Hammersley–Clifford theorem say?`,o:["A strictly positive distribution factorises over the cliques of an undirected graph if and only if it satisfies that graph's separation independences","Every directed graph can be converted to an undirected graph with the same independences","Loopy belief propagation converges on graphs with one cycle","The partition function of a Markov network is always tractable"],a:0,why:md`It links the factorisation and independence views of Markov networks, for positive distributions.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Mean-field variational inference gives a lower bound on log Z","Mean field tends to underestimate posterior variances","A collider X → Z ← Y can be represented exactly by an undirected graph on X, Y, Z","The ELBO equals log Z minus the KL divergence from q to p","Computing the partition function of a general Markov network is easy"],a:[0,1,3],why:md`Any undirected graph that makes $X$ and $Y$ marginally independent cannot also make them dependent given $Z$. Computing $Z$ is #P-hard in general.`},
{t:"num",q:md`How many terms does the brute-force sum for $Z$ have on a $4\times4$ Ising grid?`,a:65536,tol:0,why:md`$2^{16} = 65{,}536$. On a $30\times30$ grid it would be $2^{900}$.`},
{t:"proof",q:md`Let $p(x) = \exp(\theta(x))/Z$. Prove that for every distribution $q$ on the same space, $\log Z\ge\mathbb E_q[\theta(X)] + H(q)$, with equality if and only if $q = p$.`,sol:md`Using $\log p(x) = \theta(x) - \log Z$,
$$D_{\mathrm{KL}}(q\,\|\,p) = \mathbb E_q[\log q(X) - \log p(X)] = -H(q) - \mathbb E_q[\theta(X)] + \log Z.$$
By Gibbs' inequality the left side is non-negative, with equality if and only if $q = p$. Rearranging gives $\log Z\ge\mathbb E_q[\theta(X)] + H(q)$, with equality exactly when $q = p$. ∎`}
],
lab:{title:"Lab: the Ising model, exactly and by mean field",pkgs:["numpy"],
prompt:md`Spins live on an $n\times n$ grid, indexed row by row, with values $\pm1$, and $p(s)\propto\exp\big(J\sum_{(i,j)\in E}s_is_j + h\sum_is_i\big)$.

1. \`grid_edges(n)\`: the list of horizontal and vertical neighbour pairs \`(i, j)\`.
2. \`ising_exact(J, h, n)\`: return \`(logZ, marginals)\` by enumerating all $2^{n^2}$ configurations, where \`marginals[i]\` $= \mathbb E[s_i]$.
3. \`mean_field(J, h, n, iters=500, init=None)\`: sequential updates $m_i\leftarrow\tanh(h + J\sum_{j\in N(i)}m_j)$, starting from 0.1 everywhere unless \`init\` is given.
4. \`mf_elbo(J, h, n, m)\`: the mean-field lower bound on $\log Z$ from the briefing, in nats.`,
starter:md`import itertools
import numpy as np

def grid_edges(n):
    pass

def ising_exact(J, h, n):
    pass

def mean_field(J, h, n, iters=500, init=None):
    pass

def mf_elbo(J, h, n, m):
    pass
`,
tests:md`import numpy as np
assert len(grid_edges(3)) == 12 and len(grid_edges(4)) == 24
logZ0, m0 = ising_exact(0.0, 0.0, 3)
assert abs(logZ0 - 9 * np.log(2)) < 1e-9 and np.allclose(m0, 0), "with no couplings or field, Z = 2^9"
logZh, mh = ising_exact(0.0, 0.5, 3)
assert np.allclose(mh, np.tanh(0.5)), "independent spins in a field h have mean tanh(h)"
for J, h in [(0.1, 0.2), (0.3, 0.1), (0.6, 0.0), (-0.4, 0.3)]:
    logZ, marg = ising_exact(J, h, 3)
    m = mean_field(J, h, 3)
    elbo = mf_elbo(J, h, 3, m)
    assert elbo <= logZ + 1e-9, "the mean-field objective is a lower bound on log Z"
    assert np.all(np.abs(m) <= 1)
    if abs(J) <= 0.1:
        assert np.allclose(m, marg, atol=0.02) and logZ - elbo < 0.1, "weak coupling: mean field is nearly exact"
    m2 = mean_field(J, h, 3, init=np.full(9, -0.9))
    assert mf_elbo(J, h, 3, m2) <= logZ + 1e-9
logZ, marg = ising_exact(0.6, 0.0, 3)
mp = mean_field(0.6, 0.0, 3, init=np.full(9, 0.5))
mn = mean_field(0.6, 0.0, 3, init=np.full(9, -0.5))
assert np.allclose(marg, 0, atol=1e-9), "by symmetry the exact magnetisation is zero at h = 0"
assert mp.mean() > 0.5 and mn.mean() < -0.5, "strong coupling: mean field breaks the symmetry and picks one mode"
assert abs(mf_elbo(0.6, 0.0, 3, mp) - mf_elbo(0.6, 0.0, 3, mn)) < 1e-9
print("all good")
`,
solution:md`import itertools
import numpy as np

def grid_edges(n):
    e = []
    for r in range(n):
        for c in range(n):
            i = r * n + c
            if c + 1 < n:
                e.append((i, i + 1))
            if r + 1 < n:
                e.append((i, i + n))
    return e

def ising_exact(J, h, n):
    edges = grid_edges(n)
    N = n * n
    logws, ss = [], []
    for s in itertools.product([-1, 1], repeat=N):
        s = np.array(s)
        logws.append(J * sum(s[i] * s[j] for i, j in edges) + h * s.sum())
        ss.append(s)
    logws = np.array(logws); ss = np.array(ss)
    m = logws.max()
    w = np.exp(logws - m)
    logZ = m + np.log(w.sum())
    marg = (w[:, None] * ss).sum(0) / w.sum()
    return float(logZ), marg

def mean_field(J, h, n, iters=500, init=None):
    edges = grid_edges(n)
    N = n * n
    nb = [[] for _ in range(N)]
    for i, j in edges:
        nb[i].append(j); nb[j].append(i)
    m = np.full(N, 0.1) if init is None else np.array(init, float)
    for _ in range(iters):
        for i in range(N):
            m[i] = np.tanh(h + J * sum(m[j] for j in nb[i]))
    return m

def mf_elbo(J, h, n, m):
    edges = grid_edges(n)
    energy = J * sum(m[i] * m[j] for i, j in edges) + h * m.sum()
    p = np.clip((1 + m) / 2, 1e-12, 1 - 1e-12)
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p)).sum()
    return float(energy + ent)
`}},
{id:"pgm7",title:"Causal inference: interventions and confounding",
brief:md`
## Seeing versus doing

Every model so far answers questions of the form "given that I observe $X = x$, what should I believe about $Y$?" Many of the questions people actually care about are different: "if I *make* $X = x$, what will happen to $Y$?" Will this drug lower mortality? Will this feature change raise retention? Will this intervention on a model's activations change its output? The first is a question about **conditioning**, $P(Y\mid X = x)$. The second is about **intervention**, written $P(Y\mid do(X = x))$, and in general the two differ.

The difference is **confounding**. In observational data, patients who receive a treatment may be sicker (or healthier) than those who don't, so comparing outcomes mixes the treatment's effect with the effect of whatever led to treatment. Randomised controlled trials break that link by assigning treatment with a coin, which is why they are the gold standard. Causal inference asks when, and how, the same answer can be recovered from observational data.

## Structural causal models

Pearl's framework (*Causality*, 2000; *The Book of Why*, 2018) represents causal knowledge as a **structural causal model**: each variable is a function of its direct causes and an independent noise term, $X_i = f_i(\text{pa}_i, U_i)$. The associated DAG is a **causal graph**, a Bayesian network (module 1) whose edges mean direct causation.

An **intervention** $do(X = x)$ replaces $X$'s equation with the constant $x$, cutting every arrow into $X$ and leaving every other mechanism unchanged. In the resulting **mutilated graph**, the distribution of everything else is $P(\cdot\mid do(X = x))$. The **average treatment effect** of a binary treatment $T$ on an outcome $Y$ is
$$\text{ATE} = \mathbb E[Y\mid do(T = 1)] - \mathbb E[Y\mid do(T = 0)].$$

## The backdoor criterion

A set $Z$ satisfies the **backdoor criterion** relative to $(T, Y)$ if no variable in $Z$ is a descendant of $T$, and $Z$ blocks (in the d-separation sense of module 1) every path from $T$ to $Y$ that starts with an arrow *into* $T$. These "backdoor paths" carry the spurious, non-causal association. If $Z$ satisfies the criterion, then
$$P(y\mid do(t)) = \sum_zP(y\mid t, z)P(z).$$
This is the **adjustment formula**: estimate the effect within each stratum of $Z$, then average the strata according to their prevalence in the whole population, not among the treated. An equivalent estimator is **inverse propensity weighting**: with propensity score $e(z) = P(T = 1\mid z)$,
$$\text{ATE} = \mathbb E\Big[\frac{TY}{e(Z)}\Big] - \mathbb E\Big[\frac{(1 - T)Y}{1 - e(Z)}\Big].$$
Reweighting makes the treated and untreated groups look like the whole population with respect to $Z$.

:::example Simpson's paradox: kidney stones
A 1986 study compared two treatments for kidney stones. Overall, treatment B succeeded more often (289 of 350, 83%, against 273 of 350, 78%, for A). But for small stones A did better (93% against 87%), and for large stones A also did better (73% against 69%). How can A win in both groups and lose overall? Doctors gave the more invasive treatment A mostly to the harder, large-stone cases. Stone size is a confounder: it affects both the treatment choice and the outcome. Adjusting for it, A's success rate is about 5 percentage points higher. The data alone cannot tell you whether to aggregate or stratify. The causal graph can: stone size causes treatment, so it lies on a backdoor path and must be adjusted for.
:::

:::pitfall Adjusting for everything is not safe
"Control for as many variables as possible" is wrong. Adjusting for a **mediator** (a variable on the causal path from $T$ to $Y$) removes part of the effect you want to measure. Adjusting for a **collider** (a common effect of $T$ and $Y$, or of their causes) opens a path that was blocked and creates a spurious association: module 1's explaining away. The lab demonstrates this: with a treatment that has no effect at all, stratifying on a collider produces a large "effect". Choose adjustment sets from the graph, not from a list of available columns.
:::

:::check In the graph $T\to M\to Y$, $T\leftarrow Z\to Y$, which of $\{\}$, $\{Z\}$, $\{M\}$ and $\{Z, M\}$ satisfy the backdoor criterion?
Only $\{Z\}$. The empty set leaves the backdoor path $T\leftarrow Z\to Y$ open. Any set containing $M$ includes a descendant of $T$, which the criterion forbids, because conditioning on the mediator blocks part of the causal effect.
:::

## Beyond adjustment

When no adjustment set is observed, other strategies can still identify the effect. The **front-door criterion** uses a mediator that is fully observed and unconfounded. **Instrumental variables** use a variable that affects the treatment but affects the outcome only through it (a lottery for school places, or a genetic variant in Mendelian randomisation). **Regression discontinuity** and **difference-in-differences** exploit the structure of policies over thresholds and time. Pearl's **do-calculus** gives three rules that decide, for any causal graph, whether an interventional distribution is identifiable from observational data, and the algorithm of Shpitser and Pearl (2006) finds the formula when it is.

The **potential outcomes** framework (Neyman, Rubin) formalises the same ideas with counterfactual variables $Y(1)$ and $Y(0)$, the outcomes a unit *would* have under each treatment. Its key assumption, **ignorability** ($Y(t)\perp T\mid Z$), is the backdoor criterion in different notation, and the two frameworks are now largely unified.

## Causality in machine learning

Machine learning models learn associations, which is why they fail when the world changes: a pneumonia-risk model once learned that asthma *lowers* risk, because asthmatic patients were sent straight to intensive care (Caruana et al., 2015). Causal ideas appear throughout modern AI: in invariant risk minimisation and other attempts at out-of-distribution generalisation, in uplift modelling and A/B-test analysis, in off-policy evaluation for reinforcement learning (the Hadal zone), and in **mechanistic interpretability**, whose central method, **activation patching**, is literally a $do$-intervention on a network's internal variables to measure their causal effect on the output.

## In the lab

You will implement the naive difference in means, the backdoor adjustment formula and inverse propensity weighting for discrete adjustment variables. The tests reproduce Simpson's paradox on the kidney stone data, recover a known causal effect from confounded simulated data, and show that adjusting for a collider manufactures an effect that does not exist.
`,
read:[
{min:300,t:"Hernán and Robins, Causal Inference: What If, ch. 1–7 (free)",u:"https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/",req:true,note:"Potential outcomes, randomisation, standardisation and inverse probability weighting, and causal diagrams."},
{min:180,t:"Pearl, Glymour and Jewell, Causal Inference in Statistics: A Primer, ch. 1–3",u:"https://bayes.cs.ucla.edu/PRIMER/",req:true,note:"The do-operator, the backdoor criterion and the adjustment formula, briefly and clearly."},
{min:240,t:"Pearl, Causality, 2nd ed., ch. 3 (causal diagrams and the identification of causal effects)",u:"https://bayes.cs.ucla.edu/BOOK-2K/",req:false},
{min:45,t:"Caruana et al., Intelligible Models for HealthCare: Predicting Pneumonia Risk and Hospital 30-day Readmission (2015)",u:"https://doi.org/10.1145/2783258.2788613",req:false,note:"The asthma example: a correlation a model learned that would have been dangerous to act on."}],
ex:[
{t:"num",q:md`On the kidney stone data in the briefing, what is the backdoor-adjusted causal effect of treatment A over B on the success rate? (3 decimal places, as a proportion)`,a:0.053671,tol:1e-3,why:md`Weight each stratum by its share of all 700 patients: $\frac{357}{700}(0.931 - 0.867) + \frac{343}{700}(0.730 - 0.688)\approx0.054$, although the naive comparison favours B by about 0.046.`},
{t:"mc",q:md`In the graph $T\to M\to Y$, $T\leftarrow Z\to Y$, which set should you adjust for to estimate the effect of $T$ on $Y$?`,o:[md`$\{Z\}$`,md`$\{M\}$`,md`$\{Z, M\}$`,"No adjustment is needed"],a:0,why:md`$Z$ blocks the only backdoor path. $M$ is a mediator, a descendant of $T$, and adjusting for it would remove part of the effect.`},
{t:"num",q:md`In inverse propensity weighting, a treated unit has propensity score $e(z) = 0.8$. What weight does it receive?`,a:1.25,tol:1e-9,why:md`$1/e(z) = 1.25$. Units that were unlikely to be treated but were get large weights, because each stands in for many similar untreated units.`},
{t:"mc",q:md`$T$ has no effect on $Y$, and $C$ is caused by both. What happens if you estimate the effect of $T$ on $Y$ by stratifying on $C$?`,o:["You can find a spurious effect, because conditioning on a collider opens a path between T and Y","You get the correct answer, zero","You remove confounding","The estimate becomes undefined"],a:0,why:md`Conditioning on a common effect creates dependence between its causes, Berkson's paradox.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`$P(y\mid do(t))$ equals $P(y\mid t)$ when there is no confounding path between $T$ and $Y$`,"Randomised assignment of treatment removes every backdoor path into T","Adjusting for more covariates always reduces bias","Instrumental variables can identify effects when confounders are unobserved","Activation patching in interpretability is a do-intervention on a model's internal variables"],a:[0,1,3,4],why:md`Adjusting for mediators or colliders can introduce bias.`},
{t:"proof",q:md`In the causal graph $Z\to T$, $Z\to Y$, $T\to Y$, the joint factorises as $P(z)P(t\mid z)P(y\mid t, z)$, and $do(T = t)$ replaces $P(t\mid z)$ with a point mass at $t$. Prove the adjustment formula $P(y\mid do(t)) = \sum_zP(y\mid t, z)P(z)$, and show that it differs from $P(y\mid t) = \sum_zP(y\mid t, z)P(z\mid t)$ unless $P(z\mid t) = P(z)$.`,sol:md`Under the intervention the joint over $(Z, Y)$ with $T$ fixed at $t$ is the truncated factorisation $P(z)P(y\mid t, z)$. Marginalising over $z$,
$$P(y\mid do(t)) = \sum_zP(z)P(y\mid t, z).$$
For ordinary conditioning, the law of total probability gives
$$P(y\mid t) = \sum_zP(y\mid t, z)P(z\mid t).$$
The two sums use different weights on the strata: $P(z)$ for the intervention, $P(z\mid t)$ for observation. They agree for every $y$ when $P(z\mid t) = P(z)$, that is, when $T$ is independent of $Z$, as under randomisation. When the treatment choice depends on $Z$ and the stratum-specific outcomes differ, they generally disagree, which is confounding. ∎`}
],
lab:{title:"Lab: Simpson's paradox, backdoor adjustment and colliders",pkgs:["numpy"],
prompt:md`All inputs are 1-D arrays of equal length: binary treatment \`t\`, binary outcome \`y\`, and a discrete variable \`z\` taking any number of values.

1. \`naive_effect(t, y)\`: $\mathbb E[Y\mid T = 1] - \mathbb E[Y\mid T = 0]$.
2. \`backdoor_effect(t, y, z)\`: $\sum_zP(z)\big(\mathbb E[Y\mid T = 1, z] - \mathbb E[Y\mid T = 0, z]\big)$.
3. \`ipw_effect(t, y, z)\`: inverse propensity weighting, with $e(z)$ estimated as the fraction treated within each stratum of $z$.`,
starter:md`import numpy as np

def naive_effect(t, y):
    pass

def backdoor_effect(t, y, z):
    pass

def ipw_effect(t, y, z):
    pass
`,
tests:md`import numpy as np
def expand(groups):
    t, y, z = [], [], []
    for tt, zz, succ, tot in groups:
        t += [tt] * tot; z += [zz] * tot; y += [1] * succ + [0] * (tot - succ)
    return np.array(t), np.array(y), np.array(z)
# Charig et al. (1986) kidney stones: treatment A (t=1) vs B (t=0), small (z=0) and large (z=1) stones
t, y, z = expand([(1, 0, 81, 87), (1, 1, 192, 263), (0, 0, 234, 270), (0, 1, 55, 80)])
assert naive_effect(t, y) < 0, "overall, treatment B looks better"
assert backdoor_effect(t, y, z) > 0.05, "adjusting for stone size, treatment A is better: Simpson's paradox"
assert abs(ipw_effect(t, y, z) - backdoor_effect(t, y, z)) < 1e-9, "with stratum propensities, IPW equals the backdoor adjustment"
rng = np.random.default_rng(7)
n = 200000
zz = rng.integers(0, 3, n)
tt = (rng.random(n) < np.array([0.2, 0.5, 0.9])[zz]).astype(int)
yy = (rng.random(n) < 0.1 + 0.1 * tt + 0.25 * zz).astype(int)
assert naive_effect(tt, yy) > 0.25, "confounding by z inflates the naive estimate"
assert abs(backdoor_effect(tt, yy, zz) - 0.1) < 0.01, "the backdoor adjustment recovers the true causal effect of 0.1"
assert abs(ipw_effect(tt, yy, zz) - 0.1) < 0.01
t2 = rng.integers(0, 2, n)
y2 = rng.integers(0, 2, n)
c = ((t2 + y2 + (rng.random(n) < 0.1)) >= 2).astype(int)
assert abs(naive_effect(t2, y2)) < 0.01, "T has no effect on Y here"
assert abs(backdoor_effect(t2, y2, c)) > 0.1, "adjusting for a collider manufactures an effect that is not there"
print("all good")
`,
solution:md`import numpy as np

def naive_effect(t, y):
    t, y = np.asarray(t), np.asarray(y, float)
    return float(y[t == 1].mean() - y[t == 0].mean())

def backdoor_effect(t, y, z):
    t, y, z = np.asarray(t), np.asarray(y, float), np.asarray(z)
    eff = 0.0
    for v in np.unique(z):
        s = z == v
        eff += s.mean() * (y[s & (t == 1)].mean() - y[s & (t == 0)].mean())
    return float(eff)

def ipw_effect(t, y, z):
    t, y, z = np.asarray(t), np.asarray(y, float), np.asarray(z)
    e = np.zeros(len(t))
    for v in np.unique(z):
        s = z == v
        e[s] = t[s].mean()
    return float(np.mean(t * y / e) - np.mean((1 - t) * y / (1 - e)))
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`How many independent parameters does the CPT of a Boolean variable with three Boolean parents have?`,a:8,tol:0,why:md`One probability for each of the $2^3$ parent configurations.`},
{t:"num",q:md`In the alarm network, $P(e\mid j, m)$ is about what? (3 decimal places)`,a:0.176067,tol:1e-3,why:md`Variable elimination, or enumeration, gives about 0.176: an earthquake is a less likely explanation than a burglary because the alarm is less sensitive to earthquakes.`},
{t:"mc",q:md`$X\to Z\leftarrow Y$ and $Z\to W$. Which statement is true?`,o:[md`$X$ and $Y$ are independent, but dependent given $W$`,md`$X$ and $Y$ are dependent, but independent given $W$`,md`$X$ and $Y$ are independent given $W$`,md`$W$ blocks the path between $X$ and $Y$`],a:0,why:md`Observing a descendant of a collider opens the path through it.`},
{t:"num",q:md`Continue the umbrella world: after $P(\text{rain}_1\mid u_1)\approx0.818$, the umbrella appears again on day 2. What is $P(\text{rain}_2\mid u_1, u_2)$? (3 decimal places)`,a:0.883,tol:2e-3,why:md`Predict: $0.818\times0.7 + 0.182\times0.3\approx0.627$. Update: $0.627\times0.9 = 0.564$ against $0.373\times0.2 = 0.075$, giving about $0.883$.`},
{t:"num",q:md`What is BIC's penalty term for a model with 5 parameters fitted to 1,000 examples? (2 decimal places)`,a:34.538776,tol:0.01,why:md`$d\ln N = 5\ln1000\approx34.54$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Exact inference in general Bayesian networks is #P-hard","Likelihood weighting samples the evidence variables from their CPTs","Gibbs sampling resamples each variable from its conditional given its Markov blanket","The Kalman filter is exact for linear-Gaussian models","Mean-field variational inference minimises the forward KL divergence from p to q"],a:[0,2,3],why:md`Likelihood weighting clamps the evidence and weights by its probability. Mean field minimises the reverse divergence from $q$ to $p$.`},
{t:"num",q:md`$P(z = 1) = 0.3$. Within $z = 0$, outcomes average 0.6 treated and 0.5 untreated; within $z = 1$, 0.9 treated and 0.6 untreated. If $z$ is the only confounder, what is the average treatment effect?`,a:0.16,tol:1e-9,why:md`$0.7\times0.1 + 0.3\times0.3 = 0.16$.`},
{t:"proof",q:md`$X$ and $Y$ are independent fair bits, and $Z = X\oplus Y$ (exclusive or). Show that $X$ and $Z$ are independent, but $X$ and $Y$ are dependent given $Z$. Which pattern of module 1 does this illustrate?`,sol:md`$P(Z = 1\mid X = x) = P(Y = 1 - x) = \tfrac12$ for both values of $x$, so $Z$ is a fair bit independent of $X$.

Given $Z = z$, $Y = X\oplus z$ is determined by $X$. So $P(Y = 1\mid X = 1, Z = 0) = 1$, while $P(Y = 1\mid Z = 0) = \tfrac12$. Hence $X$ and $Y$ are dependent given $Z$, although they are marginally independent.

This is a collider, $X\to Z\leftarrow Y$, in its most extreme form: observing the common effect couples the causes completely. (It also shows that pairwise independence does not imply mutual independence: $X$, $Y$ and $Z$ are pairwise independent but not jointly independent.) ∎`}
]},
project:{hours:14,title:"A part-of-speech tagger from hidden Markov models",
brief:md`Build, train and evaluate a hidden Markov model tagger, then see how far unsupervised learning gets without labels.

**Data.** The English Web Treebank from Universal Dependencies (free), using its standard train, development and test splits and the universal part-of-speech tags.

**Requirements**

1. **Supervised HMM.** Estimate transition and emission probabilities by counting, with Dirichlet smoothing whose strength you choose on the development set. Handle unknown words with suffix and capitalisation features, or a special unknown-word class.
2. **Decoding.** Implement Viterbi (DE 203) and posterior decoding with forward–backward (module 4), in log space or with scaling. Report token accuracy and accuracy on unknown words for both, with bootstrap confidence intervals (DE 201).
3. **Baselines.** Compare with the most-frequent-tag baseline and with a logistic-regression or CRF tagger using context features (you may use a library for this one).
4. **Unsupervised learning.** Train an HMM with Baum–Welch (EM, module 5) on the training text **without tags**, from several random initialisations. Map induced states to tags by many-to-one matching, and report accuracy and the log-likelihood curve for each run. Discuss why maximum likelihood does not recover the linguists' tags.
5. **Analysis.** Show a confusion matrix, and five sentences where the model fails, with an explanation of each failure in terms of the model's independence assumptions.

**Write-up (three pages):** the model, smoothing choices, a results table with uncertainty, the unsupervised experiments, and the error analysis.`,
rubric:["Supervised HMM with tuned Dirichlet smoothing and unknown-word handling","Viterbi and posterior decoding, numerically stable, both evaluated","Baselines and confidence intervals reported","Baum–Welch from several starts, with log-likelihood curves","Error analysis linked to the HMM's independence assumptions","Clear, honest write-up"]}
});
