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
