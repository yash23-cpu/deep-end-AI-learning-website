## The axioms

A probability space has three parts: a sample space $S$ of all possible outcomes, a collection of events (subsets of $S$), and a function $P$ satisfying **Kolmogorov's axioms**: $P(S) = 1$, $P(A) \ge 0$, and **countable additivity**, meaning that for disjoint $A_1, A_2, \ldots$,
$$P\Big(\bigcup_iA_i\Big) = \sum_iP(A_i).$$
Everything else is a theorem. $A$ and $A^c$ are disjoint with union $S$, so $P(A^c) = 1 - P(A)$. Writing $A \cup B$ as the disjoint union of $A$ and $B \setminus A$ gives $P(A\cup B) = P(A) + P(B) - P(A\cap B)$. Repeating the argument gives **inclusion–exclusion**:
$$P\Big(\bigcup_{i=1}^n A_i\Big) = \sum_i P(A_i) - \sum_{i<j}P(A_i\cap A_j) + \sum_{i<j<k}P(A_i\cap A_j\cap A_k) - \cdots$$
Dropping all terms after the first gives the **union bound**, $P(\bigcup A_i) \le \sum P(A_i)$. It's crude, but it holds without any independence assumptions, and it is the workhorse of learning theory: if each of $k$ hypotheses fails with probability at most $\delta/k$, then all of them succeed simultaneously with probability at least $1 - \delta$.

## Counting

When all outcomes are equally likely, $P(A) = |A|/|S|$ and probability becomes **counting**. Four tools handle most problems:

| Choose $k$ of $n$ | Order matters | Order doesn't matter |
|---|---|---|
| without replacement | $n(n-1)\cdots(n-k+1)$ | $\binom nk = \frac{n!}{k!(n-k)!}$ |
| with replacement | $n^k$ | $\binom{n+k-1}{k}$ |

The habit worth acquiring from Harvard's Stat 110 is to tell a *story* that explains why a count is what it is, rather than pattern-matching formulas. **Vandermonde's identity**, $\binom{m+n}{k} = \sum_j\binom mj\binom n{k-j}$, has a one-line story: choose a committee of $k$ from $m$ men and $n$ women by first deciding how many men, $j$, it contains.

:::example The birthday problem, done properly
What is the chance that among $k$ people, at least two share a birthday (365 equally likely days)? Count the complement: the number of ways for all birthdays to differ is $365\cdot364\cdots(365-k+1)$, out of $365^k$ total. So
$$P(\text{match}) = 1 - \prod_{j=0}^{k-1}\Big(1 - \frac{j}{365}\Big) \approx 1 - e^{-k(k-1)/730},$$
using $1 - x \approx e^{-x}$. The approximation crosses $\tfrac12$ near $k \approx 1.18\sqrt{365} \approx 22.5$. The intuition is that the number of *pairs* grows like $k^2/2$. The same $\sqrt N$ scaling tells you when hash collisions become likely, and why near-duplicate examples become unavoidable in web-scale datasets.
:::

## Conditional probability

$$P(A \mid B) = \frac{P(A\cap B)}{P(B)}, \qquad P(B) > 0.$$
Conditioning on $B$ means restricting the world to $B$ and renormalising. It's the soul of the subject, because it is how beliefs are updated in the light of evidence. Two consequences follow straight from the definition. The first is the **law of total probability**: for a partition $B_1, \ldots, B_n$ of $S$,
$$P(A) = \sum_iP(A\mid B_i)P(B_i).$$
The second is **Bayes' rule**:
$$P(B\mid A) = \frac{P(A\mid B)P(B)}{P(A)}.$$
In machine-learning language, the posterior is proportional to the likelihood times the prior, and the denominator is a normalising constant that is often the hard part to compute.

Conditioning on more evidence is just more of the same. $P(\cdot\mid C)$ is itself a probability measure, so every theorem holds conditionally. For example, Bayes' rule given background information $C$ is $P(B\mid A, C) = P(A\mid B, C)P(B\mid C)/P(A\mid C)$.

## Base rates

:::example A screening test
A condition affects 1 in 500 people. A test has 95% sensitivity, $P(+\mid D) = 0.95$, and 95% specificity, $P(-\mid D^c) = 0.95$. If you test positive,
$$P(D\mid +) = \frac{0.95 \times 0.002}{0.95\times0.002 + 0.05\times0.998} = \frac{0.0019}{0.0518} \approx 3.7\%.$$
Picture 100,000 people. About 200 have the condition and 190 of them test positive. Of the 99,800 without it, about 4,990 test positive. Fewer than 4% of positives are real. The test is good, but the base rate is overwhelming.
:::

**Base-rate neglect** is one of the most robust human reasoning errors (Kahneman and Tversky). It is the same failure behind a "99% accurate" fraud detector that flags mostly innocent transactions, and behind any classifier evaluated by accuracy on imbalanced classes. The odds form of Bayes' rule makes the structure transparent:
$$\frac{P(D\mid+)}{P(D^c\mid+)} = \underbrace{\frac{P(+\mid D)}{P(+\mid D^c)}}_{\text{likelihood ratio}} \times \underbrace{\frac{P(D)}{P(D^c)}}_{\text{prior odds}}.$$
Here the likelihood ratio is $0.95/0.05 = 19$ and the prior odds are $1:499$, so the posterior odds are $19:499$. Evidence *multiplies* odds, and a second independent positive test would multiply them by 19 again.

:::check A second, independent test of the same quality also comes back positive. What is the posterior probability now?
The odds are $19 \times 19 : 499 = 361:499$, so the probability is $361/860 \approx 42\%$. Independent evidence compounds multiplicatively in odds, which is why sequential testing works.
:::

## Independence

$A$ and $B$ are **independent** if $P(A\cap B) = P(A)P(B)$, or equivalently, when $P(B) > 0$, $P(A\mid B) = P(A)$: learning $B$ tells you nothing about $A$. Three warnings:

- **Independence is not disjointness.** Disjoint events with positive probabilities are maximally *dependent*, since knowing one occurred rules out the other.
- **Pairwise is not mutual.** Flip two fair coins. Let $A$ be "first is heads", $B$ be "second is heads" and $C$ be "they match". Each pair is independent, but $P(A\cap B\cap C) = \tfrac14 \ne \tfrac18$.
- **Conditional independence** given $C$, meaning $P(A\cap B\mid C) = P(A\mid C)P(B\mid C)$, neither implies nor is implied by independence. Two independent causes of a common effect become *dependent* once you condition on the effect ("explaining away"). This distinction is the foundation of graphical models, and it's the "naive" in Naive Bayes.

## Famous traps, worth getting right once

- **Monty Hall.** The host's choice of door is *not* random, because he never reveals the car, so it carries information. Condition on what he did, not just on what you see.
- **Prosecutor's fallacy.** This is confusing $P(\text{evidence}\mid\text{innocent})$ with $P(\text{innocent}\mid\text{evidence})$. A one-in-a-million DNA match in a city of 10 million suggests about 10 matching people.
- **Simpson's paradox.** A treatment can be better in every subgroup yet worse overall, when the subgroups have different sizes and baseline rates. Aggregation is not neutral, and causal questions need causal assumptions.

:::check Why does inclusion–exclusion for three events have a $+P(A\cap B\cap C)$ term?
An outcome in all three events is counted 3 times by $\sum P(A_i)$ and subtracted 3 times by the pairwise terms, so it would otherwise be counted 0 times. Adding the triple intersection back counts it exactly once.
:::
