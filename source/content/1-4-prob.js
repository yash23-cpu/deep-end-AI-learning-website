DE.course({
id:"prob",code:"DE 104",zone:1,order:4,title:"Probability",
tagline:"Uncertainty as mathematics: conditioning, random variables, the Gaussian, limit theorems, Bayesian updating and Markov chains.",
modeled:[["Harvard Stat 110: Probability (Joe Blitzstein)","https://stat110.hsites.harvard.edu/"],["MIT 6.041 Probabilistic Systems Analysis and Applied Probability (Tsitsiklis)","https://ocw.mit.edu/courses/6-041sc-probabilistic-systems-analysis-and-applied-probability-fall-2013/"]],
texts:[["Blitzstein and Hwang, Introduction to Probability, 2nd ed. (free online)","https://probabilitybook.net/"],["Bertsekas and Tsitsiklis, Introduction to Probability, 2nd ed. (Athena Scientific)","http://www.athenasc.com/probbook.html"],["Roman Vershynin, High-Dimensional Probability (free)","https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html"]],
prereq:["py"],
intro:md`A classifier outputs a distribution, a language model is a probability distribution over strings, training minimises a negative log-likelihood, and every claim that a model "generalises" is a probabilistic statement about unseen data. This course follows Harvard's Stat 110: probability as a way of thinking, with an emphasis on stories, symmetry and conditioning rather than on memorised formulas. You will learn to reason correctly under uncertainty, which most people, including most experts, do badly by instinct.

The machine learning thread runs throughout: Bayes' rule as learning from data, expectation and variance as the ingredients of the bias–variance trade-off, the Gaussian as the default model of noise, concentration inequalities as the engine of generalisation bounds, conjugate priors as the simplest Bayesian learner, and Markov chains as the basis of MCMC and of autoregressive generation.

**Format.** Six modules with simulation labs that check your analytic answers by Monte Carlo. Calculus (DE 103) helps from module 3.`,
modules:[
{id:"prob1",title:"Probability spaces, conditioning and Bayes' rule",
brief:md`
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
`,
read:[
{min:420,t:"Blitzstein and Hwang, Introduction to Probability, 2nd ed., ch. 1–2",u:"https://probabilitybook.net/",req:true,note:"Probability and counting; conditional probability. Do at least ten end-of-chapter exercises from each, including some marked as harder."},
{min:300,t:"Stat 110 lectures 1–6 (Blitzstein, video)",u:"https://stat110.hsites.harvard.edu/",req:true,note:"Lecture 6 is the Monty Hall and Simpson's paradox lecture."},
{min:60,t:"Tversky and Kahneman, Judgment under Uncertainty: Heuristics and Biases, Science 185 (1974)",u:"https://www.science.org/doi/10.1126/science.185.4157.1124",req:false,note:"The classic paper on how humans misjudge probabilities, including base-rate neglect."},
{min:45,t:"Seeing Theory (Brown University), chapters 1–3",u:"https://seeing-theory.brown.edu/",req:false,note:"Interactive visualisations of basic probability and Bayes' rule."}],
ex:[
{t:"num",q:md`A disease has prevalence 1/1000. A test has sensitivity 0.99 and specificity 0.99. Compute $P(\text{disease}\mid\text{positive})$ to 3 decimal places.`,a:0.00099/(0.00099+0.00999),tol:1e-3,why:md`$\frac{0.99\cdot0.001}{0.99\cdot0.001 + 0.01\cdot0.999} = \frac{0.00099}{0.01098} \approx 0.090$.`},
{t:"num",q:md`Compute the probability that among 23 people (365 equally likely birthdays, ignore leap years) at least two share a birthday. Give 3 decimal places.`,a:0.5072972343239854,tol:1e-3,why:md`$1 - \prod_{k=0}^{22}\frac{365-k}{365} \approx 0.507$.`},
{t:"num",q:md`How many 5-card hands can be dealt from a standard 52-card deck?`,a:2598960,tol:0,why:md`$\binom{52}{5} = \frac{52\cdot51\cdot50\cdot49\cdot48}{5!} = 2{,}598{,}960$.`},
{t:"mc",q:md`In the Monty Hall problem (the host always opens a losing door you didn't pick, choosing at random when he can), what is the probability of winning if you switch?`,o:["2/3","1/2","1/3","It depends on which door the host opens"],a:0,why:md`Switching wins exactly when your first pick was wrong, which happens with probability 2/3. Conditioning on the specific door opened gives the same answer by symmetry.`},
{t:"multi",q:md`$A$ and $B$ are events with $P(A) = 0.3$, $P(B) = 0.4$ and $A \cap B = \varnothing$. Which statements are true? Select all that apply.`,o:["$A$ and $B$ are dependent",md`$P(A\cup B) = 0.7$`,md`$P(A\mid B) = 0.3$`,md`$P(A^c\cap B^c) = 0.3$`],a:[0,1,3],why:md`$P(A\mid B) = 0 \ne P(A)$, so they're dependent. $P(A^c\cap B^c) = 1 - P(A\cup B) = 0.3$.`},
{t:"proof",q:md`Starting from the definition $P(A\mid B) = P(A\cap B)/P(B)$, prove Bayes' rule in the form
$$P(B_j\mid A) = \frac{P(A\mid B_j)P(B_j)}{\sum_iP(A\mid B_i)P(B_i)}$$
for a partition $B_1, \ldots, B_n$ of $S$ with each $P(B_i) > 0$ and $P(A) > 0$.`,sol:md`By definition, $P(A\cap B_j) = P(A\mid B_j)P(B_j)$ and also $P(A\cap B_j) = P(B_j\mid A)P(A)$. Equating, $P(B_j\mid A) = P(A\mid B_j)P(B_j)/P(A)$.

For the denominator: the events $A\cap B_i$ are disjoint (because the $B_i$ are) and their union is $A$ (because the $B_i$ cover $S$). By additivity, $P(A) = \sum_iP(A\cap B_i) = \sum_iP(A\mid B_i)P(B_i)$. Substituting gives the result. ∎`}
],
lab:{title:"Lab: simulate to check your reasoning",pkgs:["numpy"],
prompt:md`Simulation is how probabilists check their algebra. Implement:

1. \`posterior_positive(prev, sens, spec)\`: the exact $P(\text{disease}\mid +)$.
2. \`simulate_test(prev, sens, spec, n, rng)\`: simulate \`n\` people (disease status, then test result) and return the fraction of positives who actually have the disease.
3. \`birthday_exact(k, days=365)\` and \`birthday_sim(k, trials, rng, days=365)\`.
4. \`monty_hall(trials, switch, rng)\`: return the win rate.

Use vectorised NumPy for the simulations.`,
starter:md`import numpy as np

def posterior_positive(prev, sens, spec):
    pass

def simulate_test(prev, sens, spec, n, rng):
    pass

def birthday_exact(k, days=365):
    pass

def birthday_sim(k, trials, rng, days=365):
    pass

def monty_hall(trials, switch, rng):
    pass
`,
tests:md`import numpy as np
p = posterior_positive(0.001, 0.99, 0.99)
assert p is not None and abs(p - 0.0901639) < 1e-5, f"exact posterior {p}"
s = simulate_test(0.001, 0.99, 0.99, 2_000_000, np.random.default_rng(0))
assert abs(s - p) < 0.012, f"simulation {s} far from exact {p}"
assert abs(birthday_exact(23) - 0.5072972) < 1e-6
assert abs(birthday_exact(1)) < 1e-12 and birthday_exact(366) == 1.0
bs = birthday_sim(23, 100_000, np.random.default_rng(1))
assert abs(bs - 0.5073) < 0.01, f"birthday simulation {bs}"
rng = np.random.default_rng(2)
w_switch, w_stay = monty_hall(200_000, True, rng), monty_hall(200_000, False, rng)
assert abs(w_switch - 2 / 3) < 0.01 and abs(w_stay - 1 / 3) < 0.01, f"switch {w_switch}, stay {w_stay}"
print("all good")
`,
solution:md`import numpy as np

def posterior_positive(prev, sens, spec):
    tp = sens * prev
    fp = (1 - spec) * (1 - prev)
    return tp / (tp + fp)

def simulate_test(prev, sens, spec, n, rng):
    sick = rng.random(n) < prev
    pos = np.where(sick, rng.random(n) < sens, rng.random(n) < 1 - spec)
    return sick[pos].mean()

def birthday_exact(k, days=365):
    if k > days:
        return 1.0
    p = 1.0
    for i in range(k):
        p *= (days - i) / days
    return 1 - p

def birthday_sim(k, trials, rng, days=365):
    b = np.sort(rng.integers(0, days, size=(trials, k)), axis=1)
    return (np.diff(b, axis=1) == 0).any(axis=1).mean()

def monty_hall(trials, switch, rng):
    car = rng.integers(0, 3, trials)
    pick = rng.integers(0, 3, trials)
    return ((pick != car) if switch else (pick == car)).mean()
`}},
{id:"prob2",title:"Random variables, expectation and variance",
brief:md`
## Random variables and distributions

A random variable is a function $X: S\to\mathbb R$ that turns outcomes into numbers. Its distribution is described by a PMF $p(x) = P(X = x)$ in the discrete case, or a PDF in the continuous case (module 3), and in every case by the CDF $F(x) = P(X\le x)$, which is nondecreasing and right-continuous, with limits 0 and 1. The core discrete families each come with a story:

| Distribution | Story | Mean | Variance |
|---|---|---|---|
| Bernoulli($p$) | one trial, success with probability $p$ | $p$ | $p(1-p)$ |
| Binomial($n,p$) | number of successes in $n$ independent trials | $np$ | $np(1-p)$ |
| Geometric($p$) | trials until the first success, counting it | $1/p$ | $(1-p)/p^2$ |
| Poisson($\lambda$) | count of rare events; limit of Bin($n, \lambda/n$) | $\lambda$ | $\lambda$ |
| Hypergeometric | successes when drawing without replacement | $nK/N$ | smaller than binomial |

:::example Poisson as a limit
Take Bin($n, \lambda/n$) with $k$ fixed:
$$\binom nk\Big(\frac\lambda n\Big)^k\Big(1 - \frac\lambda n\Big)^{n-k} = \underbrace{\frac{n(n-1)\cdots(n-k+1)}{n^k}}_{\to 1}\cdot\frac{\lambda^k}{k!}\cdot\underbrace{\Big(1-\frac\lambda n\Big)^{n}}_{\to e^{-\lambda}}\cdot\underbrace{\Big(1-\frac\lambda n\Big)^{-k}}_{\to1} \to \frac{e^{-\lambda}\lambda^k}{k!}.$$
That's why the Poisson models counts of many rare, independent events: typos per page, requests per second, mutations per genome. It's also why its mean equals its variance, which gives a quick diagnostic. Count data with variance much larger than the mean is "overdispersed", and a Poisson model will be overconfident about it.
:::

## Expectation and its linearity

$\mathbb E[X] = \sum_x x\,p(x)$ is the probability-weighted average, the centre of mass of the distribution. The most useful fact in all of probability is **linearity of expectation**:
$$\mathbb E[aX + bY] = a\,\mathbb E[X] + b\,\mathbb E[Y],$$
**whether or not $X$ and $Y$ are independent**. The proof is one line: write the expectation as a sum over outcomes, $\mathbb E[X+Y] = \sum_s (X(s) + Y(s))P(\{s\})$, and split the sum. Combined with **indicator random variables** ($I_A = 1$ if $A$ occurs and 0 otherwise, so $\mathbb E[I_A] = P(A)$), it solves problems that look impossible.

The recipe: write the quantity you want as a sum of indicators, take expectations term by term, and never worry about dependence between the terms.

:::example Two classics
**Expected number of runs.** Flip a fair coin $n$ times. A new run starts at position 1, and at each position $i \ge 2$ where flip $i$ differs from flip $i-1$, which happens with probability $\tfrac12$. So $\mathbb E[\text{runs}] = 1 + (n-1)/2$. The indicators are dependent, and it doesn't matter.

**Coupon collector.** To collect all $n$ coupon types, split the wait into phases. Once you have $k$ distinct types, the wait for a new one is Geometric with $p = (n-k)/n$, so its expectation is $n/(n-k)$. Summing over $k = 0, \ldots, n-1$ gives
$$\mathbb E[T] = n\Big(\frac1n + \frac1{n-1} + \cdots + 1\Big) = nH_n \approx n\ln n.$$
Collecting 100 types takes about 519 draws on average. Seeing every class in a dataset, or every arm in a bandit problem, costs a $\log$ factor more than you might expect.
:::

**LOTUS** (the "law of the unconscious statistician"): $\mathbb E[g(X)] = \sum_x g(x)\,p(x)$. You don't need the distribution of $g(X)$. But $\mathbb E[g(X)] \ne g(\mathbb E X)$ in general. **Jensen's inequality** says that for convex $g$, $\mathbb E[g(X)] \ge g(\mathbb E X)$, and it will be the key step in deriving the ELBO, the EM algorithm and the non-negativity of KL divergence.

## Variance and covariance

$$\operatorname{Var}(X) = \mathbb E[(X - \mathbb EX)^2] = \mathbb E[X^2] - (\mathbb EX)^2, \qquad \operatorname{Cov}(X, Y) = \mathbb E[XY] - \mathbb EX\,\mathbb EY.$$
Variance is **not** linear: $\operatorname{Var}(aX + b) = a^2\operatorname{Var}(X)$, and more generally
$$\operatorname{Var}\Big(\sum_i X_i\Big) = \sum_i\operatorname{Var}(X_i) + 2\sum_{i<j}\operatorname{Cov}(X_i, X_j).$$
For independent (or merely uncorrelated) variables the covariance terms vanish, so the variance of the mean of $n$ i.i.d. variables is $\sigma^2/n$, and its standard deviation is $\sigma/\sqrt n$.

That $\sqrt n$ is one of the most consequential facts in empirical machine learning. Doubling a dataset doesn't halve your error. Minibatch gradient noise scales as $1/\sqrt B$. And a model evaluated on 100 test examples has an accuracy estimate with a standard error of about $\sqrt{0.8\cdot0.2/100} = 4$ percentage points. When two models differ by 2 points on such a benchmark, you've learned almost nothing.

:::check The runs indicators above aren't independent. Does that affect the *variance* of the number of runs?
Yes. Linearity of expectation ignores dependence, but variance needs the covariances. Here, though, adjacent "change" indicators turn out to be independent (each depends on a different fresh flip relative to the previous one), so $\operatorname{Var} = (n-1)/4$. In general you must check.
:::

:::pitfall Correlated samples
Evaluating on 10,000 examples drawn from 50 documents is not 10,000 independent samples. Positive correlation inflates $\operatorname{Var}(\bar X)$ far above $\sigma^2/n$. The effective sample size can be closer to 50. Cluster-aware error bars, and splitting train and test *by document* or *by user*, are how this is handled in practice.
:::

## The bias–variance decomposition

For an estimator $\hat\theta$ of a fixed $\theta$, add and subtract $\mathbb E\hat\theta$ inside the square:
$$\mathbb E[(\hat\theta - \theta)^2] = \mathbb E\big[(\hat\theta - \mathbb E\hat\theta)^2\big] + (\mathbb E\hat\theta - \theta)^2 + 2(\mathbb E\hat\theta - \theta)\underbrace{\mathbb E[\hat\theta - \mathbb E\hat\theta]}_{=0},$$
so
$$\text{MSE} = \underbrace{(\mathbb E\hat\theta - \theta)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}(\hat\theta)}_{\text{variance}}.$$
A biased estimator can beat an unbiased one. Shrinking the sample mean towards 0, as in $\hat\theta = c\bar X$ with $c < 1$, adds bias but cuts variance by the factor $c^2$, and for small samples or small $\theta$ that is a net win. The same algebra, applied to a learned predictor, gives the bias–variance trade-off: simple models are biased, flexible models have high variance, and regularisation trades one for the other. The double-descent curves of modern overparameterised models complicate this picture without repealing it.
`,
read:[
{min:360,t:"Blitzstein and Hwang, ch. 3–4 (random variables, expectation; indicator r.v.s and LOTUS)",u:"https://probabilitybook.net/",req:true},
{min:450,t:"Stat 110 lectures 7–15",u:"https://stat110.hsites.harvard.edu/",req:true},
{min:180,t:"Bertsekas and Tsitsiklis, Introduction to Probability, ch. 2 (discrete random variables)",u:"http://www.athenasc.com/probbook.html",req:false},
{min:120,t:"Geman, Bienenstock and Doursat, Neural Networks and the Bias/Variance Dilemma, Neural Computation 4 (1992)",u:"https://direct.mit.edu/neco/article/4/1/1/5624/Neural-Networks-and-the-Bias-Variance-Dilemma",req:false,note:"The paper that introduced the bias–variance framing to machine learning."}],
ex:[
{t:"num",q:md`What is the expected number of fixed points of a uniformly random permutation of 10 items?`,a:1,tol:1e-9,why:md`By linearity with indicators: $10 \times \frac{1}{10} = 1$.`},
{t:"num",q:md`$X\sim\text{Binomial}(10, 0.3)$. Compute $\operatorname{Var}(X)$.`,a:2.1,tol:1e-9,why:md`$np(1-p) = 10\cdot0.3\cdot0.7 = 2.1$.`},
{t:"num",q:md`Coupon collector with $n = 4$ equally likely coupon types. What is the expected number of draws to collect all four? (4 decimal places)`,a:25/3,tol:1e-4,why:md`$4\left(1 + \tfrac12 + \tfrac13 + \tfrac14\right) = 4\cdot\tfrac{25}{12} = \tfrac{25}{3} \approx 8.3333$.`},
{t:"mc",q:md`You roll a die 100 times. Let $X$ be the number of times a six is immediately followed by another six (overlapping pairs count). Which statement is correct?`,o:[md`$\mathbb E[X] = 99/36$ by linearity, even though the indicators are dependent`,"Linearity doesn't apply because consecutive pairs share a roll",md`$\mathbb E[X] = 100/36$`,md`$\mathbb E[X]$ can't be computed without the full distribution`],a:0,why:md`There are 99 adjacent pairs, each a double six with probability $1/36$. Linearity holds regardless of dependence.`},
{t:"num",q:md`A model is evaluated on $n = 400$ independent test examples and gets accuracy around 0.8. What is the standard error of the accuracy estimate? (Use $\sqrt{p(1-p)/n}$.)`,a:0.02,tol:1e-6,why:md`$\sqrt{0.8\cdot0.2/400} = \sqrt{0.0004} = 0.02$. A 2-standard-error interval is $\pm4$ points, so many leaderboard "improvements" are noise.`},
{t:"proof",q:md`Prove that $\operatorname{Var}(X) = \mathbb E[X^2] - (\mathbb EX)^2$, and that $\operatorname{Var}(aX + b) = a^2\operatorname{Var}(X)$ for constants $a, b$.`,sol:md`Let $\mu = \mathbb EX$. Expanding and using linearity (with $\mu$ a constant):
$$\mathbb E[(X - \mu)^2] = \mathbb E[X^2] - 2\mu\mathbb E[X] + \mu^2 = \mathbb E[X^2] - \mu^2.$$
For the second, $\mathbb E[aX + b] = a\mu + b$, so $aX + b - \mathbb E[aX+b] = a(X - \mu)$ and $\operatorname{Var}(aX+b) = \mathbb E[a^2(X-\mu)^2] = a^2\operatorname{Var}(X)$. ∎`}
],
lab:{title:"Lab: indicators and linearity, verified",pkgs:["numpy"],
prompt:md`1. \`binom_pmf(n, k, p)\` computed exactly (use \`math.comb\`).
2. \`expected_coupons(n)\` exactly, and \`simulate_coupons(n, trials, rng)\` returning the mean number of draws over \`trials\` runs.
3. \`fixed_points_sim(n, trials, rng)\`: the mean number of fixed points of random permutations (use \`rng.permutation\`).
4. \`var_of_mean(sigma, n)\`: the standard deviation of the mean of \`n\` i.i.d. variables with standard deviation \`sigma\`.`,
starter:md`import math
import numpy as np

def binom_pmf(n, k, p):
    pass

def expected_coupons(n):
    pass

def simulate_coupons(n, trials, rng):
    pass

def fixed_points_sim(n, trials, rng):
    pass

def var_of_mean(sigma, n):
    pass
`,
tests:md`import math, numpy as np
assert abs(sum(binom_pmf(10, k, 0.3) for k in range(11)) - 1) < 1e-12, "pmf must sum to 1"
assert abs(binom_pmf(10, 3, 0.3) - 0.266827932) < 1e-8
assert abs(sum(k * binom_pmf(10, k, 0.3) for k in range(11)) - 3.0) < 1e-12
assert abs(expected_coupons(4) - 25 / 3) < 1e-12
assert abs(expected_coupons(50) - 50 * sum(1 / k for k in range(1, 51))) < 1e-9
sc = simulate_coupons(10, 20000, np.random.default_rng(0))
assert abs(sc - expected_coupons(10)) < 0.3, f"coupon simulation {sc}"
fp = fixed_points_sim(25, 40000, np.random.default_rng(1))
assert abs(fp - 1) < 0.03, f"fixed points simulation {fp}"
assert abs(var_of_mean(3.0, 9) - 1.0) < 1e-12
print("all good")
`,
solution:md`import math
import numpy as np

def binom_pmf(n, k, p):
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)

def expected_coupons(n):
    return n * sum(1 / k for k in range(1, n + 1))

def simulate_coupons(n, trials, rng):
    total = 0
    for _ in range(trials):
        seen, draws = set(), 0
        while len(seen) < n:
            seen.add(int(rng.integers(n)))
            draws += 1
        total += draws
    return total / trials

def fixed_points_sim(n, trials, rng):
    idx = np.arange(n)
    return np.mean([(rng.permutation(n) == idx).sum() for _ in range(trials)])

def var_of_mean(sigma, n):
    return sigma / math.sqrt(n)
`}},
{id:"prob3",title:"Continuous distributions, the Gaussian and joint distributions",
brief:md`
## Densities

A continuous random variable has a probability density function (PDF) $f \ge 0$ with $\int f = 1$ and
$$P(a \le X \le b) = \int_a^bf(x)\,dx.$$
A density is not a probability. $f(x)$ can exceed 1 (Uniform$(0, 0.1)$ has density 10), and $P(X = x) = 0$ for every single point. The right reading is $P(X \in [x, x + dx]) \approx f(x)\,dx$: probability per unit length. The CDF and the PDF are linked by $F' = f$.

| Distribution | Density | Mean | Variance |
|---|---|---|---|
| Uniform($a,b$) | $\frac{1}{b-a}$ on $[a,b]$ | $\frac{a+b}2$ | $\frac{(b-a)^2}{12}$ |
| Exponential($\lambda$) | $\lambda e^{-\lambda x}$, $x\ge0$ | $1/\lambda$ | $1/\lambda^2$ |
| Normal($\mu,\sigma^2$) | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/2\sigma^2}$ | $\mu$ | $\sigma^2$ |
| Beta($a, b$) | $\propto x^{a-1}(1-x)^{b-1}$ on $[0,1]$ | $\frac{a}{a+b}$ | $\frac{ab}{(a+b)^2(a+b+1)}$ |
| Gamma($a, \lambda$) | $\propto x^{a-1}e^{-\lambda x}$, $x \ge 0$ | $a/\lambda$ | $a/\lambda^2$ |

The exponential distribution is the unique continuous **memoryless** distribution:
$$P(X > s + t\mid X > s) = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(X > t).$$
A component with exponential lifetime that has survived 10 years is as good as new. That's realistic for radioactive atoms and unrealistic for hard drives, which wear out, and choosing a distribution is a modelling claim of exactly this kind.

## Universality of the uniform

**Theorem.** Let $F$ be a continuous, strictly increasing CDF and $U\sim\text{Unif}(0,1)$. Then $X = F^{-1}(U)$ has CDF $F$. Conversely, if $X$ has CDF $F$, then $F(X)\sim\text{Unif}(0,1)$.

The first half is this module's proof problem, and it is two lines. It's how random number generators turn uniform bits into any distribution with an invertible CDF (**inverse-transform sampling**). The second half is the **probability integral transform**, and it underlies calibration checks: if a model's predictive CDFs are correct, then the values $F(y_{\text{observed}})$ should look uniform, and a histogram of them that isn't flat diagnoses over- or under-confidence.

The **reparameterisation trick** of variational autoencoders is the same idea. Write a random variable as a *deterministic, differentiable* function of parameter-free noise, $z = \mu + \sigma\varepsilon$ with $\varepsilon\sim\mathcal N(0,1)$, so gradients can flow through $\mu$ and $\sigma$.

## The Gaussian, and why it is everywhere

Three independent reasons explain the Gaussian's ubiquity.

1. **Sums.** Sums of many small independent effects are approximately Gaussian, by the central limit theorem (module 4).
2. **Closure.** Affine maps of Gaussians are Gaussian, and so are marginals and conditionals of joint Gaussians. The algebra never leaves the family.
3. **Maximum entropy.** Among all distributions on $\mathbb R$ with a given mean and variance, the Gaussian has the largest entropy. It's the least committal choice consistent with two moments.

If $Z\sim\mathcal N(0,1)$ then $\mu + \sigma Z\sim\mathcal N(\mu,\sigma^2)$, so every Gaussian question reduces to the standard normal CDF $\Phi$. Keep these numbers in your head: $P(|Z| \le 1) \approx 0.683$, $P(|Z| \le 1.96) \approx 0.95$, $P(|Z| \le 3) \approx 0.997$. The tails decay like $e^{-z^2/2}$, extremely fast. A 6-sigma event under a Gaussian model has probability about $2\times10^{-9}$. When "6-sigma" events keep happening, as they do in financial returns, your model has the wrong tails.

### Box–Muller

$\Phi^{-1}$ has no closed form, so inverse-transform sampling is awkward for the Gaussian. Box and Muller found a way around it. Take two independent standard normals $(Z_1, Z_2)$ and write them in polar coordinates $(R, \Theta)$. The joint density $\frac1{2\pi}e^{-(z_1^2+z_2^2)/2}$ depends only on $r$, so $\Theta$ is uniform on $[0, 2\pi)$. The change of variables gives $R^2/2 \sim \text{Exponential}(1)$. Both of those are easy to sample from uniforms, which gives the lab's method:
$$Z_1 = \sqrt{-2\ln U_1}\cos(2\pi U_2),\qquad Z_2 = \sqrt{-2\ln U_1}\sin(2\pi U_2).$$

## Joint distributions

A pair $(X, Y)$ has a joint density $f(x,y)$. The **marginal** is $f_X(x) = \int f(x, y)\,dy$ (integrate out what you don't care about), and the **conditional** is $f_{Y\mid X}(y\mid x) = f(x,y)/f_X(x)$ (slice at $X = x$ and renormalise). Independence means $f(x,y) = f_X(x)f_Y(y)$ for all $x, y$.

Covariance measures *linear* association. The correlation $\rho = \operatorname{Cov}(X,Y)/(\sigma_X\sigma_Y)$ is its scale-free version, and $\rho \in [-1, 1]$ by Cauchy–Schwarz applied to the centred variables. Zero correlation does **not** imply independence. If $X\sim\mathcal N(0,1)$ and $Y = X^2$, then $\operatorname{Cov}(X, Y) = \mathbb E[X^3] = 0$, yet $Y$ is a deterministic function of $X$.

:::check $X$ and $Y$ are independent Uniform$(0, 1)$ variables. What is $P(X + Y \le 1.5)$?
The region $x + y > 1.5$ in the unit square is a triangle with legs $0.5$, so it has area $0.125$. The answer is $0.875$. With a joint uniform density, probabilities are areas, and drawing the picture is faster than integrating.
:::

## The multivariate Gaussian

$X\sim\mathcal N(\mu,\Sigma)$ in $\mathbb R^d$, with $\Sigma \succ 0$, has density
$$f(x) = \frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\Big(-\tfrac12(x-\mu)^\top\Sigma^{-1}(x-\mu)\Big).$$
The exponent is a quadratic form, so the level sets are ellipsoids with axes along the eigenvectors of $\Sigma$ and semi-axes proportional to $\sqrt{\lambda_i}$ (DE 102 module 5). The quantity $(x - \mu)^\top\Sigma^{-1}(x-\mu)$ is the squared **Mahalanobis distance**: distance measured in units of the data's own spread.

**Affine maps preserve it:** $AX + b\sim\mathcal N(A\mu + b,\ A\Sigma A^\top)$. Marginals are Gaussian (drop coordinates), and so are conditionals. Partition $x = (x_1, x_2)$, with blocks of $\mu$ and $\Sigma$ to match. Then
$$x_1\mid x_2 \sim \mathcal N\big(\mu_1 + \Sigma_{12}\Sigma_{22}^{-1}(x_2 - \mu_2),\ \ \Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}\big).$$
Two features deserve attention. The conditional mean is *linear* in the observation: Gaussian conditioning is linear regression. And the conditional covariance (a **Schur complement**) does *not* depend on the observed value $x_2$: you know in advance how much an observation will reduce your uncertainty. This one formula is the core of Gaussian process regression, the Kalman filter and linear-Gaussian latent variable models such as factor analysis and probabilistic PCA.

:::example Conditioning in two dimensions
For a standard bivariate normal with correlation $\rho$, the formula reduces to $X_1\mid X_2 = x \sim\mathcal N(\rho x,\ 1 - \rho^2)$. With $\rho = 0.8$, observing $X_2$ cuts the variance of $X_1$ from 1 to $0.36$, whatever value you observe. Galton's "regression to the mean" is the fact that $|\rho x| < |x|$: children of very tall parents are, on average, tall but less extreme.
:::

## Transformations

If $Y = g(X)$ with $g$ differentiable and strictly monotone, then
$$f_Y(y) = f_X(x)\left|\frac{dx}{dy}\right|,\qquad x = g^{-1}(y).$$
Mass is conserved, so density thins out where $g$ stretches. In several dimensions the factor becomes $|\det J_{g^{-1}}(y)|$, the change-of-variables formula from DE 103, now applied to densities. For a non-monotone $g$, sum over every preimage. For example, $Y = X^2$ with $X\sim\mathcal N(0,1)$ gives $f_Y(y) = \frac{1}{\sqrt{y}}\varphi(\sqrt y)$ for $y > 0$, the $\chi^2_1$ density.
`,
read:[
{min:420,t:"Blitzstein and Hwang, ch. 5 (continuous r.v.s) and ch. 7 (joint distributions)",u:"https://probabilitybook.net/",req:true,note:"Section 5.3 is universality of the uniform; section 7.5 is the multivariate normal."},
{min:90,t:"Blitzstein and Hwang, ch. 8 (transformations), sections 8.1–8.2",u:"https://probabilitybook.net/",req:true},
{min:180,t:"Bishop, Pattern Recognition and Machine Learning, section 2.3 (the Gaussian distribution)",u:"https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/",req:false,note:"Free PDF from Microsoft Research. Derives conditional and marginal Gaussians by completing the square."},
{min:350,t:"Stat 110 lectures 16–22",u:"https://stat110.hsites.harvard.edu/",req:false}],
ex:[
{t:"num",q:md`$X\sim\text{Exponential}(\lambda = 2)$. Compute $P(X > 1)$ to 4 decimal places.`,a:Math.exp(-2),tol:1e-4,why:md`$P(X > 1) = e^{-\lambda\cdot1} = e^{-2} \approx 0.1353$.`},
{t:"num",q:md`$X \sim\mathcal N(1, 4)$ (variance 4) and $Y = 3X + 2$. What is $\operatorname{Var}(Y)$?`,a:36,tol:1e-9,why:md`$3^2\cdot4 = 36$; the shift doesn't matter.`},
{t:"num",q:md`$X, Y$ are independent with variance 1 each. Compute the correlation between $X$ and $X + Y$ to 4 decimal places.`,a:Math.SQRT1_2,tol:1e-4,why:md`$\operatorname{Cov}(X, X+Y) = 1$ and $\operatorname{sd}(X + Y) = \sqrt2$, so $\rho = 1/\sqrt2 \approx 0.7071$.`},
{t:"mc",q:md`$X \sim\mathcal N(0,1)$ and $Y = X^2$. Which statement is true?`,o:["$X$ and $Y$ are uncorrelated but dependent","$X$ and $Y$ are independent","$X$ and $Y$ are positively correlated",md`$\operatorname{Cov}(X, Y) = 1$`],a:0,why:md`$\operatorname{Cov}(X, X^2) = \mathbb E[X^3] - \mathbb E[X]\mathbb E[X^2] = 0$ by symmetry, yet $Y$ is determined by $X$.`},
{t:"num",q:md`$(X_1, X_2)$ is bivariate normal with means 0, variances 1 and correlation $\rho = 0.6$. What is $\mathbb E[X_1\mid X_2 = 2]$?`,a:1.2,tol:1e-9,why:md`$\mu_1 + \Sigma_{12}\Sigma_{22}^{-1}(x_2 - \mu_2) = 0.6\cdot2 = 1.2$. The conditional variance is $1 - 0.36 = 0.64$, whatever value $X_2$ takes.`},
{t:"proof",q:md`Let $F$ be a continuous, strictly increasing CDF and $U\sim\text{Unif}(0,1)$. Prove that $X = F^{-1}(U)$ has CDF $F$. Then use this to give a formula that turns $U$ into an Exponential($\lambda$) sample.`,sol:md`For any $x$, since $F$ is strictly increasing, $F^{-1}(U) \le x \iff U \le F(x)$. Hence
$$P(X\le x) = P(U \le F(x)) = F(x),$$
because $P(U\le u) = u$ for $u\in[0,1]$. ∎

For the exponential, $F(x) = 1 - e^{-\lambda x}$, so $F^{-1}(u) = -\ln(1 - u)/\lambda$. (Since $1 - U$ is also uniform, $-\ln(U)/\lambda$ works too.)`}
],
lab:{title:"Lab: making randomness from uniform noise",pkgs:["numpy"],
prompt:md`Using only \`rng.random\` (uniform samples) as your source of randomness:

1. \`sample_exponential(lam, n, rng)\` by inverse transform.
2. \`box_muller(n, rng)\`: \`n\` standard normal samples via the Box–Muller transform $Z = \sqrt{-2\ln U_1}\cos(2\pi U_2)$ (use the sine for a second sample if you like).
3. \`ks_statistic(samples, cdf)\`: the Kolmogorov–Smirnov statistic $\sup_x|F_n(x) - F(x)|$, where $F_n$ is the empirical CDF. Check both sides of each jump.
4. \`conditional_gaussian(mu, Sigma, x2)\`: for a 2-D Gaussian, return the mean and variance of $X_1\mid X_2 = x_2$.`,
starter:md`import numpy as np
from math import erf, sqrt

def sample_exponential(lam, n, rng):
    pass

def box_muller(n, rng):
    pass

def ks_statistic(samples, cdf):
    pass

def conditional_gaussian(mu, Sigma, x2):
    pass
`,
tests:md`import numpy as np
from math import erf, sqrt
rng = np.random.default_rng(0)
calls = {"n": 0}
class Spy:
    def __init__(self, r): self.r = r
    def random(self, *a, **k):
        calls["n"] += 1; return self.r.random(*a, **k)
    def __getattr__(self, name):
        raise AssertionError(f"use only rng.random, not rng.{name}")
x = sample_exponential(2.0, 200000, Spy(rng))
assert calls["n"] > 0 and abs(x.mean() - 0.5) < 0.01 and abs(x.var() - 0.25) < 0.01
expcdf = np.vectorize(lambda t: 1 - np.exp(-2 * t))
assert ks_statistic(x, expcdf) < 0.005, "exponential samples fail the KS test"
z = box_muller(200000, Spy(rng))
assert len(z) == 200000 and abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01
ncdf = np.vectorize(lambda t: 0.5 * (1 + erf(t / sqrt(2))))
assert ks_statistic(z, ncdf) < 0.005, "normal samples fail the KS test"
assert ks_statistic(np.array([0.5]), lambda t: t) == 0.5
u = rng.random(1000) * 0.5
assert ks_statistic(u, lambda t: np.clip(t, 0, 1)) > 0.45, "KS should detect a bad fit"
m, v = conditional_gaussian(np.array([0.0, 0.0]), np.array([[1.0, 0.6], [0.6, 1.0]]), 2.0)
assert abs(m - 1.2) < 1e-12 and abs(v - 0.64) < 1e-12
m, v = conditional_gaussian(np.array([1.0, -1.0]), np.array([[4.0, 1.0], [1.0, 2.0]]), 0.0)
assert abs(m - 1.5) < 1e-12 and abs(v - 3.5) < 1e-12
print("all good")
`,
solution:md`import numpy as np
from math import erf, sqrt

def sample_exponential(lam, n, rng):
    return -np.log(1 - rng.random(n)) / lam

def box_muller(n, rng):
    m = (n + 1) // 2
    u1, u2 = 1 - rng.random(m), rng.random(m)
    r = np.sqrt(-2 * np.log(u1))
    z = np.concatenate([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)])
    return z[:n]

def ks_statistic(samples, cdf):
    x = np.sort(np.asarray(samples))
    n = len(x)
    F = np.asarray(cdf(x), dtype=float)
    above = np.arange(1, n + 1) / n - F
    below = F - np.arange(0, n) / n
    return float(max(above.max(), below.max()))

def conditional_gaussian(mu, Sigma, x2):
    m = mu[0] + Sigma[0, 1] / Sigma[1, 1] * (x2 - mu[1])
    v = Sigma[0, 0] - Sigma[0, 1] ** 2 / Sigma[1, 1]
    return m, v
`}},
{id:"prob4",title:"Inequalities, limit theorems and concentration",
brief:md`
## Tail inequalities

**Markov's inequality.** For a nonnegative random variable $X$ and $a > 0$,
$$P(X\ge a)\le\frac{\mathbb E[X]}{a}.$$
*Proof.* $X \ge a\,\mathbb 1[X\ge a]$ pointwise, because when $X \ge a$ the right side is $a \le X$, and otherwise it's $0 \le X$. Take expectations. $\blacksquare$

The proof is one line, and it is the template for everything that follows. Apply Markov to a cleverly chosen nonnegative function of $X$, and the bound gets better. With $(X - \mu)^2$ you get **Chebyshev's inequality**, $P(|X - \mu|\ge k\sigma)\le 1/k^2$, which is this module's proof problem. With $e^{tX}$ you get the Chernoff bounds below.

These bounds are crude but assume almost nothing. Chebyshev says that *any* distribution with finite variance puts at most $1/9 \approx 11\%$ of its mass beyond 3 standard deviations. The Gaussian puts $0.27\%$ there. Distribution-free guarantees cost you sharpness. They are the first examples of the key idea of this module: a random quantity is unlikely to be far from what you'd expect, and you can say *how* unlikely.

:::check Markov's bound is tight for some distribution. Which one, for $P(X \ge a)$ with $\mathbb E X = \mu < a$?
$X = a$ with probability $\mu/a$ and $X = 0$ otherwise. Then $\mathbb EX = \mu$ and $P(X\ge a) = \mu/a$ exactly. All the mass sits either at 0 or right at the threshold, wasting none above it.
:::

## Modes of convergence

"$X_n \to X$" can mean several things. $X_n \to X$ **in probability** if $P(|X_n - X| > \varepsilon) \to 0$ for every $\varepsilon > 0$. It converges **almost surely** if $P(X_n \to X) = 1$, which is stronger. It converges **in distribution** if the CDFs converge at every continuity point, which is weaker and says nothing about the $X_n$ being close to $X$, only that their histograms look alike. The law of large numbers is a statement of the first two kinds. The central limit theorem is a statement of the third.

## The law of large numbers

For i.i.d. $X_1, X_2,\ldots$ with mean $\mu$, the sample mean $\bar X_n = \frac1n\sum_iX_i$ converges to $\mu$. The weak law, in probability, follows from Chebyshev in one line when $\sigma^2 < \infty$. The strong law, almost surely, needs only $\mathbb E|X| < \infty$, but its proof is harder.

The LLN is why **empirical risk**, the average loss on the training set, approximates **true risk**, the expected loss on the data distribution, for a **fixed** model chosen independently of the data. The moment you choose the model *using* the data, the training points are no longer an independent sample relative to it, and the LLN no longer applies directly. Closing that gap is the job of the last section.

## The central limit theorem

The LLN says $\bar X_n\to\mu$. The CLT says *how* it fluctuates on the way. If $\sigma^2 < \infty$,
$$\frac{\sqrt n(\bar X_n - \mu)}{\sigma}\xrightarrow{d}\mathcal N(0, 1).$$
So $\bar X_n\approx\mathcal N(\mu,\sigma^2/n)$ for large $n$, *whatever the shape* of the original distribution.

*Why, in one paragraph.* Standardise so that $\mu = 0$ and $\sigma = 1$, and let $\varphi(t) = \mathbb E[e^{itX}]$ be the characteristic function. Then the characteristic function of $S_n = \sqrt n\,\bar X_n$ is $\varphi(t/\sqrt n)^n$. Taylor-expanding, $\varphi(s) = 1 - s^2/2 + o(s^2)$, because the mean is 0 and the variance is 1. So
$$\varphi(t/\sqrt n)^n = \Big(1 - \frac{t^2}{2n} + o(1/n)\Big)^n \to e^{-t^2/2},$$
which is the characteristic function of $\mathcal N(0,1)$, and Lévy's continuity theorem finishes the argument. Only the first two moments survive the limit. That's why the Gaussian is universal.

The CLT justifies the confidence interval $\bar X_n\pm1.96\,\hat\sigma/\sqrt n$, and with it the error bars on every experiment you will ever report. Two caveats matter. Convergence can be **slow** for skewed distributions: the Berry–Esseen theorem bounds the CDF error by $C\rho/(\sigma^3\sqrt n)$ with $\rho = \mathbb E|X - \mu|^3$, so a rare-event indicator with $p = 0.001$ needs a huge $n$. And the CLT **fails** outright without finite variance. The sample mean of $n$ standard Cauchy variables is again standard Cauchy, so averaging doesn't help at all.

:::example An error bar you will use
A model gets 870 of 1,000 test questions right. The estimate is $\hat p = 0.87$, with standard error $\sqrt{0.87\cdot0.13/1000} \approx 0.0106$. The 95% interval is $0.87 \pm 0.021$, or $[0.849, 0.891]$. A competitor at $0.88$ on the same 1,000 questions is not distinguishable from this one by this test alone. (A paired comparison on the same questions can do better. That's DE 201.)
:::

## Concentration: Chernoff and Hoeffding

For any $t > 0$, Markov applied to $e^{tS}$ gives $P(S \ge a) \le e^{-ta}\,\mathbb E[e^{tS}]$. For a sum of independent variables, the expectation factorises into a product, and you then optimise over $t$. This is the **Chernoff method**, and it produces exponentially small tails. The key ingredient for bounded variables is **Hoeffding's lemma**: if $X \in [a, b]$ and $\mathbb EX = 0$, then $\mathbb E[e^{tX}] \le e^{t^2(b-a)^2/8}$. Plugging it in and choosing the best $t$ gives

**Hoeffding's inequality.** For independent $X_i\in[a,b]$,
$$P\big(|\bar X_n - \mu|\ge\varepsilon\big)\le2\exp\Big(-\frac{2n\varepsilon^2}{(b-a)^2}\Big).$$

Unlike the CLT, this is **non-asymptotic**: it holds for every $n$, with no "approximately". And it decays **exponentially** in $n$, far faster than Chebyshev's $1/n$. Invert it: to estimate a probability to within $\pm\varepsilon$ with confidence $1 - \delta$, you need
$$n\ge\frac{\ln(2/\delta)}{2\varepsilon^2}$$
samples. The dependence on $\delta$ is only logarithmic: going from 95% to 99.99% confidence costs about 3 times the samples, not 500 times.

:::check Hoeffding with $\varepsilon = 0.01$ and $\delta = 0.05$: how many samples? How does that compare with the CLT answer?
$n \ge \ln(40)/(2\cdot 10^{-4}) \approx 18{,}445$. The CLT, using the worst-case $\sigma = 0.5$, says $1.96^2\cdot0.25/10^{-4} \approx 9{,}604$. Hoeffding pays about a factor of 2 for being a guarantee rather than an approximation.
:::

## Why this is the foundation of learning theory

Hoeffding controls the gap between training and test error for **one** fixed hypothesis $h$. A learning algorithm chooses among many. Take a union bound over a finite class $\mathcal H$:
$$P\big(\exists h\in\mathcal H: |\widehat{\text{err}}(h) - \text{err}(h)|\ge\varepsilon\big)\le\sum_{h\in\mathcal H}P\big(|\widehat{\text{err}}(h) - \text{err}(h)|\ge\varepsilon\big) \le 2|\mathcal H|e^{-2n\varepsilon^2}.$$
Set the right side equal to $\delta$. With
$$n \ \ge\ \frac{\ln|\mathcal H| + \ln(2/\delta)}{2\varepsilon^2}$$
examples, *every* hypothesis's training error is within $\varepsilon$ of its true error at the same time. So whichever $h$ the algorithm picks, its training error is trustworthy. The price of choosing from a richer class grows only **logarithmically** in its size: a class of $2^{1000}$ hypotheses costs about 693 "extra" units of $\ln|\mathcal H|$, not $2^{1000}$.

This is the PAC learning argument in its simplest form. Replacing $\ln|\mathcal H|$ with the VC dimension or the Rademacher complexity, for infinite classes such as linear classifiers or neural networks, is the subject of the learning theory course. Why huge networks generalise *despite* such bounds being vacuous for them is one of the open questions you will meet there.
`,
read:[
{min:180,t:"Blitzstein and Hwang, ch. 10 (inequalities and limit theorems)",u:"https://probabilitybook.net/",req:true},
{min:120,t:"Vershynin, High-Dimensional Probability, ch. 2 (concentration of sums of independent random variables), sections 2.1–2.2",u:"https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html",req:true,note:"Hoeffding's inequality proved with the moment generating function method. The book's exercises are excellent."},
{min:300,t:"Shalev-Shwartz and Ben-David, Understanding Machine Learning, ch. 2–4 (free)",u:"https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/",req:false,note:"PAC learning of finite classes via exactly this union-bound argument. Preview of DE 507."},
{min:100,t:"Stat 110 lectures 29–30 (LLN, CLT)",u:"https://stat110.hsites.harvard.edu/",req:false}],
ex:[
{t:"num",q:md`$X\ge0$ with $\mathbb E[X] = 2$. What is the best upper bound Markov's inequality gives for $P(X\ge10)$?`,a:0.2,tol:1e-9,why:md`$2/10 = 0.2$.`},
{t:"num",q:md`By Chebyshev, what is the upper bound on $P(|X - \mu|\ge3\sigma)$? (4 decimal places)`,a:1/9,tol:1e-4,why:md`$1/3^2 \approx 0.1111$. For a Gaussian the true value is about 0.0027, so Chebyshev is very loose there.`},
{t:"num",q:md`You average $n = 100$ i.i.d. measurements with standard deviation 10. What is the standard error of the mean?`,a:1,tol:1e-9,why:md`$10/\sqrt{100} = 1$.`},
{t:"num",q:md`Using Hoeffding's inequality for $[0,1]$-valued samples, what is the smallest integer $n$ guaranteeing $P(|\bar X_n - \mu|\ge0.05)\le0.05$?`,a:738,tol:0,why:md`$n\ge\ln(2/0.05)/(2\cdot0.05^2) = \ln 40/0.005 \approx 737.8$, so $n = 738$.`},
{t:"mc",q:md`The sample mean of $n$ i.i.d. standard Cauchy variables:`,o:["Has the same standard Cauchy distribution as a single observation, for every $n$","Converges to 0 by the law of large numbers","Is approximately normal for large $n$ by the CLT","Has variance $1/n$"],a:0,why:md`The Cauchy distribution has no mean, so neither the LLN nor the CLT applies. It is stable: averaging doesn't concentrate it at all.`},
{t:"proof",q:md`Prove Chebyshev's inequality $P(|X - \mu|\ge c)\le\sigma^2/c^2$ from Markov's inequality. Then prove the weak law of large numbers for i.i.d. variables with finite variance.`,sol:md`Apply Markov to the non-negative variable $(X - \mu)^2$ with threshold $c^2$:
$$P(|X - \mu|\ge c) = P\bigl((X-\mu)^2\ge c^2\bigr)\le\frac{\mathbb E[(X-\mu)^2]}{c^2} = \frac{\sigma^2}{c^2}.$$
For the WLLN, $\mathbb E[\bar X_n] = \mu$ and, by independence, $\operatorname{Var}(\bar X_n) = \sigma^2/n$. Chebyshev gives $P(|\bar X_n - \mu|\ge\varepsilon)\le\frac{\sigma^2}{n\varepsilon^2}\to0$ as $n\to\infty$, for every $\varepsilon > 0$. ∎`}
],
lab:{title:"Lab: watching the CLT and Hoeffding at work",pkgs:["numpy"],
prompt:md`1. \`sample_means(sampler, n, reps, rng)\`: \`sampler(size, rng)\` returns i.i.d. draws; return an array of \`reps\` sample means, each over \`n\` draws (vectorise: draw a \`(reps, n)\` array).
2. \`skewness(x)\`: the sample skewness $\frac{\frac1N\sum(x - \bar x)^3}{\left(\frac1N\sum(x-\bar x)^2\right)^{3/2}}$.
3. \`hoeffding_bound(n, eps, a=0.0, b=1.0)\` and \`hoeffding_n(eps, delta)\` (the smallest integer $n$ for $[0,1]$ variables).
4. \`empirical_tail(sampler, mu, n, eps, reps, rng)\`: the fraction of \`reps\` experiments in which $|\bar X_n - \mu|\ge\varepsilon$.

For Exponential(1) draws, the skewness of the sample mean should fall like $2/\sqrt n$. Check that the tests' tail frequencies sit below the Hoeffding bound.`,
starter:md`import numpy as np
import math

def sample_means(sampler, n, reps, rng):
    pass

def skewness(x):
    pass

def hoeffding_bound(n, eps, a=0.0, b=1.0):
    pass

def hoeffding_n(eps, delta):
    pass

def empirical_tail(sampler, mu, n, eps, reps, rng):
    pass
`,
tests:md`import numpy as np, math
rng = np.random.default_rng(0)
expo = lambda size, r: r.exponential(1.0, size)
m = sample_means(expo, 50, 40000, rng)
assert m is not None and m.shape == (40000,), "sample_means shape"
assert abs(m.mean() - 1) < 0.01 and abs(m.std() - 1 / math.sqrt(50)) < 0.005
s1 = skewness(sample_means(expo, 4, 100000, rng)); s2 = skewness(sample_means(expo, 64, 100000, rng))
assert abs(s1 - 1.0) < 0.1 and abs(s2 - 0.25) < 0.06, f"skewness {s1:.3f}, {s2:.3f} should be about 2/sqrt(n)"
assert abs(skewness(np.array([1.0, 2.0, 3.0]))) < 1e-12
assert abs(hoeffding_bound(100, 0.1) - 2 * math.exp(-2)) < 1e-12
assert abs(hoeffding_bound(100, 0.1, 0, 2) - 2 * math.exp(-0.5)) < 1e-12
assert hoeffding_n(0.05, 0.05) == 738
coin = lambda size, r: (r.random(size) < 0.5).astype(float)
t = empirical_tail(coin, 0.5, 200, 0.08, 20000, rng)
assert 0 < t < hoeffding_bound(200, 0.08), f"empirical tail {t} should be below the bound {hoeffding_bound(200, 0.08):.4f}"
print("all good")
`,
solution:md`import numpy as np
import math

def sample_means(sampler, n, reps, rng):
    return sampler((reps, n), rng).mean(axis=1)

def skewness(x):
    x = np.asarray(x, float)
    d = x - x.mean()
    return float((d ** 3).mean() / (d ** 2).mean() ** 1.5)

def hoeffding_bound(n, eps, a=0.0, b=1.0):
    return 2 * math.exp(-2 * n * eps ** 2 / (b - a) ** 2)

def hoeffding_n(eps, delta):
    return math.ceil(math.log(2 / delta) / (2 * eps ** 2))

def empirical_tail(sampler, mu, n, eps, reps, rng):
    m = sample_means(sampler, n, reps, rng)
    return float((np.abs(m - mu) >= eps).mean())
`}},
{id:"prob5",title:"Conditional expectation and Bayesian inference",
brief:md`
## Conditional expectation as a random variable

$\mathbb E[Y\mid X = x]$ is a number for each value $x$: the mean of $Y$ in the slice where $X = x$. Call that function $g(x)$. Then $\mathbb E[Y\mid X]$ means $g(X)$, which is a **random variable**: you don't know its value until you know $X$. Two laws make it powerful.

- **Adam's law** (the law of total expectation): $\mathbb E\big[\mathbb E[Y\mid X]\big] = \mathbb E[Y]$. Average the slice means, weighted by how likely each slice is, and you get the overall mean.
- **Eve's law** (the law of total variance):
$$\operatorname{Var}(Y) = \underbrace{\mathbb E[\operatorname{Var}(Y\mid X)]}_{\text{within groups}} + \underbrace{\operatorname{Var}(\mathbb E[Y\mid X])}_{\text{between groups}}.$$

:::example A random sum
A shop sees $N\sim\text{Poisson}(\lambda)$ customers a day, and customer $i$ spends $X_i$, i.i.d. with mean $\mu$ and variance $\sigma^2$, independent of $N$. The total is $T = \sum_{i=1}^NX_i$. Conditioning on $N$: $\mathbb E[T\mid N] = N\mu$ and $\operatorname{Var}(T\mid N) = N\sigma^2$. Adam's law gives $\mathbb ET = \lambda\mu$. Eve's law gives $\operatorname{Var}T = \mathbb E[N]\sigma^2 + \operatorname{Var}(N)\mu^2 = \lambda(\sigma^2 + \mu^2)$. Notice that the uncertainty in *how many* customers come contributes $\lambda\mu^2$, often the larger term.
:::

### The best predictor

**Theorem.** For any function $h$, $\mathbb E[(Y - h(X))^2]\ \ge\ \mathbb E[(Y - \mathbb E[Y\mid X])^2]$.

*Proof.* Write $g(X) = \mathbb E[Y\mid X]$ and expand
$$\mathbb E[(Y - h)^2] = \mathbb E[(Y - g)^2] + \mathbb E[(g - h)^2] + 2\,\mathbb E[(Y - g)(g - h)].$$
Condition the cross term on $X$. Given $X$, the factor $g - h$ is a constant, and $\mathbb E[Y - g\mid X] = 0$. So the cross term is 0 by Adam's law, and the middle term is $\ge 0$. $\blacksquare$

Geometrically, $\mathbb E[Y\mid X]$ is the **orthogonal projection** of $Y$ onto the space of all functions of $X$, and the residual $Y - \mathbb E[Y\mid X]$ is uncorrelated with every function of $X$. This is DE 102's least squares in an infinite-dimensional space. Every regression model trained with squared loss is therefore estimating a conditional expectation. A classifier trained with cross-entropy estimates the whole conditional distribution $P(Y\mid X)$. Knowing *what* your loss function makes the model estimate is the first step to knowing what its outputs mean.

:::check Under absolute loss $\mathbb E|Y - h(X)|$, what is the best predictor?
The conditional **median** of $Y$ given $X$. Different losses target different functionals of the conditional distribution. Pinball (quantile) loss targets conditional quantiles, which is how prediction intervals are trained directly.
:::

## Bayesian inference

Treat the unknown parameter $\theta$ as random, with a **prior** $p(\theta)$ encoding what you believe before seeing data. After observing data $D$,
$$p(\theta\mid D) = \frac{p(D\mid\theta)\,p(\theta)}{p(D)}\ \propto\ \text{likelihood}\times\text{prior}.$$
The denominator $p(D) = \int p(D\mid\theta)p(\theta)\,d\theta$, called the **evidence** or marginal likelihood, is usually the hard part. Much of probabilistic machine learning, including MCMC (module 6) and variational inference, exists to avoid computing it. The posterior then feeds every downstream question: a **predictive distribution** $p(x_{\text{new}}\mid D) = \int p(x_{\text{new}}\mid\theta)\,p(\theta\mid D)\,d\theta$ averages over parameter uncertainty instead of plugging in a single best guess.

Bayesian updating is **sequential**: today's posterior is tomorrow's prior, and processing the data one point at a time gives the same answer as processing it all at once.

## Conjugacy: the Beta–Binomial model

Let $\theta\sim\text{Beta}(a, b)$, with density $\propto\theta^{a-1}(1-\theta)^{b-1}$ and mean $\frac{a}{a+b}$, and observe $k$ successes in $n$ trials. Then the posterior is
$$\theta\mid D\sim\text{Beta}(a + k,\ b + n - k).$$
The proof is this module's proof problem. The Beta family is **conjugate** to the Binomial: the posterior stays in the prior's family, so updating is just arithmetic on two numbers. The prior acts like $a$ pseudo-successes and $b$ pseudo-failures. The posterior mean,
$$\frac{a + k}{a + b + n} = \underbrace{\frac{a+b}{a+b+n}}_{\text{weight on prior}}\cdot\frac{a}{a+b} + \underbrace{\frac{n}{a+b+n}}_{\text{weight on data}}\cdot\frac kn,$$
is a weighted average of the prior mean and the sample proportion, and the data's weight approaches 1 as $n$ grows. With a uniform prior ($a = b = 1$) this gives **Laplace's rule of succession**, $\frac{k+1}{n+2}$, which is add-one smoothing.

Other conjugate pairs follow the same pattern: Gamma–Poisson, Normal–Normal (with known variance), and Dirichlet–Multinomial, which is the multi-category Beta–Binomial behind topic models and smoothed n-gram counts.

:::pitfall The posterior is not a confidence interval
A 95% Bayesian **credible interval** says "given the prior and the data, $\theta$ lies here with probability 0.95". A 95% frequentist **confidence interval** says "this procedure captures the fixed true $\theta$ in 95% of repeated experiments" (DE 201). They often agree numerically in large samples, but they answer different questions. With a strong prior and little data they can differ a great deal.
:::

## Point estimates

- **MLE**: $\arg\max_\theta p(D\mid\theta)$. For the coin, $k/n$, which is 0 after 3 tails in 3 flips.
- **MAP**: $\arg\max_\theta p(\theta\mid D)$, the posterior mode. With a Beta($a,b$) prior it is $\frac{a + k - 1}{a + b + n - 2}$. For regression weights, a Gaussian prior makes MAP exactly L2-regularised maximum likelihood: the log-prior $-\|w\|^2/2\tau^2$ is a weight-decay penalty. A Laplace prior gives L1 (the lasso).
- **Posterior mean**: minimises expected squared error under the posterior, and it is the natural point summary when you must report one number.

Regularisation is a prior in disguise. Writing it out makes explicit what you are assuming.

## Decisions under uncertainty: Thompson sampling

In a **multi-armed bandit** you repeatedly choose among options with unknown success rates, and you want to maximise total reward. Pure exploitation (always play the current best estimate) can lock onto a bad arm forever after an unlucky start. Pure exploration wastes trials. **Thompson sampling** resolves the dilemma with posteriors. Keep a Beta posterior for each arm, draw one sample $\tilde\theta_i$ from each, play the arm with the largest sample, observe the reward, and update that arm's posterior.

An arm is played with exactly the posterior probability that it is the best arm. Uncertain arms get explored because their samples are spread widely. Clearly bad arms are almost never chosen. Its regret grows only logarithmically in time, which matches the theoretical lower bound. This is your first example of Bayesian reasoning *driving action*, which is where reinforcement learning begins.

:::check Arm A has posterior Beta(2, 1) and arm B has Beta(30, 20). Which has the higher mean, and which will Thompson sampling play more often next round?
The means are $2/3 \approx 0.667$ and $0.6$. A is ahead, but its posterior is very wide while B's is narrow. A's sample beats B's in roughly 64% of draws (you can check this by simulation), so A is favoured, but B is still played often. As data accumulate, the arm that is truly better takes over.
:::
`,
read:[
{min:240,t:"Blitzstein and Hwang, ch. 9 (conditional expectation) and section 8.3 (Beta), 8.5 (Beta–Binomial conjugacy)",u:"https://probabilitybook.net/",req:true},
{min:90,t:"Russo, Van Roy, Kazerouni, Osband and Wen, A Tutorial on Thompson Sampling (2018)",u:"https://arxiv.org/abs/1707.02038",req:true,note:"Read sections 1–3: the Beta–Bernoulli bandit, greedy versus Thompson sampling."},
{min:240,t:"Gelman et al., Bayesian Data Analysis, 3rd ed., ch. 1–2 (free PDF from the authors)",u:"https://sites.stat.columbia.edu/gelman/book/",req:false,note:"The standard reference for applied Bayesian statistics."},
{min:90,t:"Murphy, Probabilistic Machine Learning: An Introduction, ch. 4.6 (Bayesian statistics)",u:"https://probml.github.io/pml-book/book1.html",req:false}],
ex:[
{t:"num",q:md`Prior Beta(2, 2). You observe 7 heads and 3 tails. What is the posterior mean of $\theta$? (4 decimal places)`,a:9/14,tol:1e-4,why:md`Posterior Beta(9, 5), mean $9/14\approx0.6429$. The MLE would be 0.7; the prior pulls it towards 0.5.`},
{t:"num",q:md`Same prior and data. What is the MAP estimate?`,a:8/12,tol:1e-4,why:md`Mode of Beta(9, 5) is $\frac{9-1}{9+5-2} = \frac{8}{12}\approx0.6667$.`},
{t:"num",q:md`The number of customers $N$ in a day is Poisson with mean 10; each spends an amount with mean \$5, independently of $N$ and of each other. What is the expected total spend (in dollars)?`,a:50,tol:1e-9,why:md`Adam's law: $\mathbb E[\mathbb E[\text{total}\mid N]] = \mathbb E[5N] = 50$.`},
{t:"num",q:md`$X\sim\text{Bernoulli}(0.5)$; given $X = 0$, $Y\sim\mathcal N(0, 1)$; given $X = 1$, $Y\sim\mathcal N(4, 1)$. Compute $\operatorname{Var}(Y)$.`,a:5,tol:1e-9,why:md`Eve's law: $\mathbb E[\operatorname{Var}(Y\mid X)] = 1$ and $\operatorname{Var}(\mathbb E[Y\mid X]) = \operatorname{Var}(4X) = 16\cdot0.25 = 4$, total 5.`},
{t:"mc",q:md`Maximum a posteriori estimation of linear regression weights with a zero-mean isotropic Gaussian prior is equivalent to:`,o:["Least squares with an L2 (ridge) penalty","Least squares with an L1 (lasso) penalty","Ordinary least squares with no penalty","Maximising the evidence $p(D)$"],a:0,why:md`$-\log p(w) = \frac{1}{2\tau^2}\|w\|^2 + \text{const}$, which adds a ridge penalty to the negative log-likelihood.`},
{t:"proof",q:md`Let $\theta\sim\text{Beta}(a, b)$ and, given $\theta$, $K\sim\text{Binomial}(n,\theta)$. Prove that $\theta\mid K = k\sim\text{Beta}(a + k, b + n - k)$.`,sol:md`By Bayes' rule, as a function of $\theta$,
$$p(\theta\mid k)\propto P(K = k\mid\theta)\,p(\theta) = \binom nk\theta^k(1-\theta)^{n-k}\cdot\frac{\theta^{a-1}(1-\theta)^{b-1}}{B(a,b)}\propto\theta^{a+k-1}(1-\theta)^{b+n-k-1}.$$
This is the unnormalised Beta($a + k$, $b + n - k$) density on $[0,1]$. Since a density is determined by its shape up to the normalising constant, the posterior is exactly that Beta distribution. ∎`}
],
lab:{title:"Lab: Thompson sampling versus greedy",pkgs:["numpy"],
prompt:md`Simulate a Bernoulli bandit with true success rates \`probs\`.

1. \`beta_update(a, b, reward)\` returns the updated \`(a, b)\`.
2. \`run_bandit(probs, T, policy, rng)\` plays \`T\` rounds and returns the **cumulative regret** array of length \`T\`, where the regret of a round is \`max(probs) - probs[arm]\`. Policies are strings:
   - \`"thompson"\`: Beta(1, 1) priors, sample from each posterior, play the argmax.
   - \`"greedy"\`: play each arm once, then always the arm with the highest empirical mean (ties to the lowest index).
   - \`"random"\`: uniform at random.

Use \`rng.beta\`, \`rng.random\` and \`rng.integers\`.`,
starter:md`import numpy as np

def beta_update(a, b, reward):
    pass

def run_bandit(probs, T, policy, rng):
    pass
`,
tests:md`import numpy as np
assert beta_update(1, 1, 1) == (2, 1) and beta_update(3, 4, 0) == (3, 5)
probs = np.array([0.3, 0.5, 0.55])
res = {}
for pol in ["thompson", "greedy", "random"]:
    finals = [run_bandit(probs, 2000, pol, np.random.default_rng(s))[-1] for s in range(30)]
    res[pol] = np.mean(finals)
r = run_bandit(probs, 100, "thompson", np.random.default_rng(0))
assert r.shape == (100,) and (np.diff(r) >= -1e-12).all(), "cumulative regret must be non-decreasing"
assert abs(res["random"] - 2000 * (0.55 - np.mean(probs))) < 15, f"random regret {res['random']:.1f}"
assert res["thompson"] < res["greedy"] and res["thompson"] < 0.3 * res["random"], f"regrets: {res}"
print({k: round(v, 1) for k, v in res.items()})
print("all good")
`,
solution:md`import numpy as np

def beta_update(a, b, reward):
    return (a + 1, b) if reward else (a, b + 1)

def run_bandit(probs, T, policy, rng):
    probs = np.asarray(probs)
    K = len(probs)
    a, b = np.ones(K), np.ones(K)
    pulls, wins = np.zeros(K), np.zeros(K)
    best = probs.max()
    regret = np.zeros(T)
    total = 0.0
    for t in range(T):
        if policy == "thompson":
            arm = int(np.argmax(rng.beta(a, b)))
        elif policy == "greedy":
            arm = t if t < K else int(np.argmax(wins / pulls))
        else:
            arm = int(rng.integers(K))
        r = rng.random() < probs[arm]
        a[arm], b[arm] = beta_update(a[arm], b[arm], r)
        pulls[arm] += 1; wins[arm] += r
        total += best - probs[arm]
        regret[t] = total
    return regret
`}},
{id:"prob6",title:"Markov chains and Markov chain Monte Carlo",
brief:md`
## Markov chains

A sequence $X_0, X_1, \ldots$ on a finite state space is a **Markov chain** if the future depends on the past only through the present:
$$P(X_{n+1} = j\mid X_n = i, X_{n-1},\ldots, X_0) = q_{ij}.$$
Collect the transition probabilities in a **row-stochastic** matrix $Q$, whose rows sum to 1. If $s_n$ is the distribution of $X_n$ as a row vector, the law of total probability gives $s_{n+1} = s_nQ$, so $s_n = s_0Q^n$. Multi-step transition probabilities are matrix powers: $(Q^n)_{ij} = P(X_n = j\mid X_0 = i)$.

A **stationary distribution** satisfies $sQ = s$. It is a left eigenvector of $Q$ with eigenvalue 1: the PageRank story from DE 102, transposed, because here rows rather than columns sum to 1. A chain started at $s$ stays at $s$ forever, in distribution, even though the state itself keeps moving.

:::example A two-state chain by hand
Let $q_{01} = \alpha$ and $q_{10} = \beta$. Stationarity requires flow out of state 0 to equal flow in: $s_0\alpha = s_1\beta$. With $s_0 + s_1 = 1$, this gives $s = \big(\tfrac{\beta}{\alpha+\beta},\ \tfrac{\alpha}{\alpha+\beta}\big)$. The eigenvalues of $Q$ are $1$ and $1 - \alpha - \beta$, so $s_n$ approaches $s$ geometrically at rate $|1 - \alpha - \beta|$. When $\alpha$ and $\beta$ are both tiny, the chain is "sticky" and mixes slowly. When $\alpha = \beta = 1$, the second eigenvalue is $-1$: the chain flips deterministically and never converges.
:::

### When does the chain forget its start?

For a finite chain, two conditions together guarantee a unique stationary distribution $s$ with $s_0Q^n\to s$ from *any* start:

- **Irreducible:** every state can reach every other.
- **Aperiodic:** returns to a state aren't locked to multiples of some $d > 1$. A self-loop anywhere in an irreducible chain is enough.

The example with $\alpha = \beta = 1$ is irreducible but periodic, which is why it fails. A chain with two disconnected components is aperiodic but reducible, so it has many stationary distributions. The **ergodic theorem** adds the fact that matters most for computation: long-run **time averages** along a single trajectory converge to averages under $s$, that is, $\frac1n\sum_{t<n}f(X_t)\to\sum_i s_if(i)$. One long run can replace many independent samples.

## Reversibility

A distribution $s$ satisfies **detailed balance** with $Q$ if
$$s_i\,q_{ij} = s_j\,q_{ji}\quad\text{for all } i, j:$$
in equilibrium, the probability flow from $i$ to $j$ equals the flow back. Detailed balance implies stationarity, and proving that is this module's proof problem. The converse is false: a chain that cycles $1\to2\to3\to1$ has uniform stationary distribution but no detailed balance.

Detailed balance is *local*: it constrains pairs of states, not the whole matrix. That makes it easy to check, and, more importantly, easy to **design** for. A random walk on an undirected graph (move to a uniformly random neighbour) is reversible with stationary probability proportional to each vertex's **degree**. Check: $s_iq_{ij} = \frac{d_i}{2|E|}\cdot\frac1{d_i} = \frac{1}{2|E|}$, which is symmetric in $i$ and $j$.

## MCMC: sampling by designing a chain

Often we can evaluate a target density only up to a constant, $\pi(x) = \tilde\pi(x)/Z$. A Bayesian posterior with an intractable evidence $Z = p(D)$ is the standard case. **Markov chain Monte Carlo** turns the problem around. Instead of finding the stationary distribution of a given chain, construct a chain whose stationary distribution is the given $\pi$. Run it, discard the early states, and use the visited states as (correlated) samples.

**Metropolis–Hastings.** From the current state $x$, propose $x'\sim q(x'\mid x)$, and accept with probability
$$\alpha(x, x') = \min\left(1,\ \frac{\tilde\pi(x')\,q(x\mid x')}{\tilde\pi(x)\,q(x'\mid x)}\right).$$
Otherwise, stay at $x$, and count $x$ again. The unknown $Z$ cancels in the ratio. That's the whole trick. For a symmetric proposal such as a Gaussian random walk, the $q$ terms cancel as well, which gives the original **Metropolis** algorithm of 1953, one of the first scientific programs ever run on an electronic computer.

*Why it works.* For $x \ne x'$, the transition probability is $T(x\to x') = q(x'\mid x)\,\alpha(x, x')$. Say the ratio inside the min is at most 1. Then
$$\pi(x)\,T(x\to x') = \pi(x)q(x'\mid x)\frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)} = \pi(x')q(x\mid x') = \pi(x')\,T(x'\to x),$$
because the reverse move is accepted with probability 1. The other case is symmetric. So detailed balance holds, and $\pi$ is stationary. The acceptance rule is the *least* rejection that enforces detailed balance.

### Practicalities

- **Burn-in.** Discard the early states, which still remember the arbitrary start.
- **Step size.** Small steps are almost always accepted but crawl. Large steps are almost always rejected. For random-walk Metropolis in high dimensions, an acceptance rate around 23% is optimal under idealised conditions. A sampler accepting 99% of its proposals is probably barely moving.
- **Autocorrelation.** Successive samples are dependent, so the **effective sample size** $n/(1 + 2\sum_k\rho_k)$ can be far smaller than the number of iterations. Report it.
- **Multimodality.** A chain can stay in one mode for longer than you'll ever run it. Run several chains from dispersed starts and compare them (the $\hat R$ diagnostic). Agreement doesn't prove convergence, but disagreement proves its absence.

:::check You run Metropolis on a 2-D Gaussian with correlation 0.99, using an isotropic proposal. Why is it slow, and what would fix it?
The target is a long, thin ellipse. Steps large enough to travel along it are almost always rejected, because they step off the narrow axis. Steps small enough to be accepted crawl. It's the ill-conditioning problem from gradient descent again. Fix it with a proposal shaped like the target (preconditioning), or with gradient-based samplers.
:::

Gradient-based samplers use $\nabla\log\pi$, which also doesn't depend on $Z$, to move efficiently. **Langevin dynamics** takes steps $x \leftarrow x + \tfrac\eta2\nabla\log\pi(x) + \sqrt\eta\,\xi$, which is gradient ascent on the log-density plus calibrated noise. **Hamiltonian Monte Carlo** adds momentum and travels long distances per proposal. It powers Stan and NumPyro. Langevin dynamics driven by a *learned* score $\nabla\log\pi$ is exactly how score-based diffusion models generate images.

## Autoregressive generation is a Markov story too

A bigram model is a Markov chain on characters. A transformer language model is not Markov in its last token, but it *is* a Markov chain on the whole **context**: the next state is the current context plus one sampled token. Temperature, top-$k$ and nucleus sampling all reshape the transition distribution of that chain, trading diversity against fidelity. And "reasoning" models that sample long chains of thought are, mathematically, running a very large Markov chain and hoping its trajectory passes through a correct answer.
`,
read:[
{min:300,t:"Blitzstein and Hwang, ch. 11 (Markov chains) and ch. 12 (Markov chain Monte Carlo)",u:"https://probabilitybook.net/",req:true},
{min:120,t:"Christophe Andrieu, Nando de Freitas, Arnaud Doucet and Michael Jordan, An Introduction to MCMC for Machine Learning, Machine Learning 50 (2003)",u:"https://link.springer.com/article/10.1023/A:1020281327116",req:true,note:"Sections 1–3. The canonical ML-oriented introduction to MCMC."},
{min:60,t:"Metropolis, Rosenbluth, Rosenbluth, Teller and Teller, Equation of State Calculations by Fast Computing Machines (1953)",u:"https://pubs.aip.org/aip/jcp/article/21/6/1087/202680/Equation-of-State-Calculations-by-Fast-Computing",req:false,note:"The original paper. Historically remarkable: one of the first scientific uses of an electronic computer."},
{min:180,t:"Michael Betancourt, A Conceptual Introduction to Hamiltonian Monte Carlo (2017)",u:"https://arxiv.org/abs/1701.02434",req:false}],
ex:[
{t:"num",q:md`A two-state chain moves $0\to1$ with probability 0.3 and $1\to0$ with probability 0.1. What is the stationary probability of state 1?`,a:0.75,tol:1e-9,why:md`Balance flows: $s_0\cdot0.3 = s_1\cdot0.1$, so $s_1 = 3s_0$ and $s_1 = 0.75$.`},
{t:"num",q:md`A random walk on a connected undirected graph whose four vertices have degrees 1, 2, 3, 2. What is the stationary probability of the degree-3 vertex?`,a:0.375,tol:1e-9,why:md`Stationary probability is proportional to degree: $3/(1+2+3+2) = 3/8$.`},
{t:"mc",q:md`In Metropolis–Hastings with a symmetric proposal, why can the target density be known only up to a normalising constant?`,o:[md`The acceptance ratio uses $\tilde\pi(x')/\tilde\pi(x)$, in which the constant cancels`,"The constant is estimated from the burn-in samples","The proposal distribution absorbs the constant","Because MCMC samples are independent"],a:0,why:md`That is the whole reason MCMC is useful for Bayesian posteriors, whose evidence is intractable.`},
{t:"multi",q:md`For a finite-state Markov chain, which conditions together guarantee a unique stationary distribution that $s_0Q^n$ converges to from any start? Select all that are needed.`,o:["Irreducibility","Aperiodicity","Reversibility","Symmetric transition matrix"],a:[0,1],why:md`Irreducible plus aperiodic suffices for finite chains. Reversibility and symmetry are convenient but not required.`},
{t:"mc",q:md`A random-walk Metropolis sampler accepts 99% of proposals. The most likely problem is:`,o:["The step size is too small, so the chain moves slowly and samples are highly autocorrelated","The step size is too large","The target is multimodal","The chain has converged perfectly"],a:0,why:md`Tiny steps are almost always accepted but barely explore. Very large steps cause the opposite: most proposals are rejected.`},
{t:"proof",q:md`Prove that if a distribution $s$ satisfies detailed balance, $s_iq_{ij} = s_jq_{ji}$ for all $i, j$, then $s$ is stationary for $Q$.`,sol:md`For each $j$,
$$(sQ)_j = \sum_is_iq_{ij} = \sum_is_jq_{ji} = s_j\sum_iq_{ji} = s_j,$$
using detailed balance and the fact that each row of $Q$ sums to 1. So $sQ = s$. ∎`}
],
lab:{title:"Lab: Metropolis on a bimodal target",pkgs:["numpy"],
prompt:md`1. \`stationary(Q)\`: the stationary distribution of a row-stochastic matrix, by repeatedly applying $s \leftarrow sQ$ from the uniform distribution (at most 10,000 steps, stopping when the change is below $10^{-13}$).
2. \`metropolis(log_target, x0, n, step, rng)\`: random-walk Metropolis in 1-D with Gaussian proposals of standard deviation \`step\`. Return \`(samples, acceptance_rate)\`, where \`samples\` has length \`n\` and includes repeated values when proposals are rejected. Work with log densities to avoid underflow, accepting when \`log(u) < log_target(x') - log_target(x)\`.

The target in the tests is the mixture $\tfrac13\mathcal N(-2, 0.5^2) + \tfrac23\mathcal N(3, 1)$, given unnormalised.`,
starter:md`import numpy as np

def stationary(Q):
    pass

def metropolis(log_target, x0, n, step, rng):
    pass
`,
tests:md`import numpy as np
Q = np.array([[0.7, 0.3], [0.1, 0.9]])
s = stationary(Q)
assert s is not None and np.allclose(s, [0.25, 0.75], atol=1e-9) and np.allclose(s @ Q, s)
A = np.array([[0, 1, 0, 0], [1, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0]], float)
P = A / A.sum(1, keepdims=True)
P = 0.5 * np.eye(4) + 0.5 * P
assert np.allclose(stationary(P), A.sum(1) / A.sum()), "random walk: stationary prob proportional to degree"
def log_target(x):
    return np.logaddexp(np.log(1 / 3) - 0.5 * ((x + 2) / 0.5) ** 2 - np.log(0.5),
                        np.log(2 / 3) - 0.5 * (x - 3) ** 2)
x, acc = metropolis(log_target, 0.0, 200000, 2.5, np.random.default_rng(0))
x = np.asarray(x)
assert x.shape == (200000,) and 0.15 < acc < 0.7, f"acceptance rate {acc:.2f}"
burn = x[5000:]
true_mean = (1 / 3) * -2 + (2 / 3) * 3
true_var = (1 / 3) * (0.25 + 4) + (2 / 3) * (1 + 9) - true_mean ** 2
assert abs(burn.mean() - true_mean) < 0.1, f"mean {burn.mean():.3f} vs {true_mean:.3f}"
assert abs(burn.var() - true_var) < 0.3, f"variance {burn.var():.3f} vs {true_var:.3f}"
assert abs((burn < 0.5).mean() - 1 / 3) < 0.03, "mass in the left mode should be about 1/3"
print("all good")
`,
solution:md`import numpy as np

def stationary(Q):
    Q = np.asarray(Q, float)
    s = np.full(Q.shape[0], 1.0 / Q.shape[0])
    for _ in range(10000):
        t = s @ Q
        if np.abs(t - s).max() < 1e-13:
            return t
        s = t
    return s

def metropolis(log_target, x0, n, step, rng):
    x, lp = x0, log_target(x0)
    out = np.empty(n)
    acc = 0
    for i in range(n):
        y = x + step * rng.standard_normal()
        ly = log_target(y)
        if np.log(rng.random()) < ly - lp:
            x, lp = y, ly
            acc += 1
        out[i] = x
    return out, acc / n
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`Two fair dice are rolled. Given that the sum is 8, what is the probability that both dice show 4?`,a:0.2,tol:1e-9,why:md`Sum 8 has 5 equally likely outcomes: (2,6), (3,5), (4,4), (5,3), (6,2). One of them is (4,4).`},
{t:"num",q:md`A fair coin is flipped until the first head. What is the expected number of flips?`,a:2,tol:1e-9,why:md`Geometric with $p = 1/2$: mean $1/p = 2$.`},
{t:"num",q:md`$X\sim\text{Uniform}(0, 1)$. Compute $\mathbb E[X^2]$ to 4 decimal places.`,a:1/3,tol:1e-4,why:md`LOTUS: $\int_0^1x^2\,dx = 1/3$.`},
{t:"mc",q:md`A classifier's test accuracy is 0.91 on 1,000 independent examples. A rival scores 0.92 on the same examples. Which conclusion is most defensible?`,o:["The difference is within about one standard error, so it is not convincing evidence on its own","The rival is clearly better","The rival is better with 99% confidence","Accuracy can't be compared across models"],a:0,why:md`Each accuracy has standard error about $\sqrt{0.09\cdot0.91/1000}\approx0.009$. A paired test (McNemar's) on the disagreements would be the right next step.`},
{t:"num",q:md`$X_1,\dots,X_{100}$ are i.i.d. with mean 5 and variance 4. By the CLT, approximately what is $P(\bar X > 5.4)$? (Use $P(Z > 2)\approx0.0228$.)`,a:0.0228,tol:1e-4,why:md`$\bar X\approx\mathcal N(5, 0.04)$, standard error 0.2, so $5.4$ is 2 standard errors above the mean.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Linearity of expectation requires independence",md`$\mathbb E[Y\mid X]$ minimises mean squared error among predictors of $Y$ from $X$`,"Uncorrelated jointly Gaussian random variables are independent","A Beta prior is conjugate to a Binomial likelihood"],a:[1,2,3],why:md`Linearity never requires independence. Uncorrelated implies independent only in special cases such as jointly Gaussian variables.`},
{t:"num",q:md`Prior Beta(1, 1). You observe 0 successes in 10 trials. What is the posterior mean? (4 decimal places)`,a:1/12,tol:1e-4,why:md`Beta(1, 11), mean $1/12\approx0.0833$. The MLE would be exactly 0, a dangerous estimate (the same zero-probability problem as an unsmoothed n-gram model).`},
{t:"proof",q:md`Let $X_1,\ldots,X_n$ be i.i.d. with mean $\mu$ and variance $\sigma^2$, and let $S^2 = \frac{1}{n-1}\sum_i(X_i - \bar X)^2$. Prove that $\mathbb E[S^2] = \sigma^2$.`,sol:md`Write $\sum_i(X_i - \bar X)^2 = \sum_i(X_i - \mu)^2 - n(\bar X - \mu)^2$ (expand $X_i - \bar X = (X_i - \mu) - (\bar X - \mu)$ and use $\sum_i(X_i - \mu) = n(\bar X - \mu)$). Taking expectations,
$$\mathbb E\Bigl[\sum_i(X_i - \bar X)^2\Bigr] = n\sigma^2 - n\operatorname{Var}(\bar X) = n\sigma^2 - n\cdot\frac{\sigma^2}{n} = (n-1)\sigma^2.$$
Dividing by $n - 1$ gives $\mathbb E[S^2] = \sigma^2$. ∎ (This is Bessel's correction: one degree of freedom is used up estimating the mean.)`}
]},
project:{hours:12,title:"Bayesian A/B testing, three ways",
brief:md`You will analyse a real or realistic A/B test (two versions of a web page, each with visitors and conversions) using three methods, and show that they agree where they should and explain where they differ.

**Data.** Use a public A/B testing dataset (Kaggle hosts several, for example the "Udacity A/B testing" or "Cookie Cats" datasets), or simulate one with known true conversion rates so you can check your answers.

**Requirements**

1. **Frequentist.** A two-proportion z-test and a 95% confidence interval for the difference in conversion rates, computed from formulas you derive from the CLT.
2. **Conjugate Bayesian.** Beta(1, 1) priors, closed-form Beta posteriors for each arm, and $P(p_B > p_A\mid\text{data})$ estimated by Monte Carlo from the posteriors. Report a 95% credible interval for $p_B - p_A$.
3. **MCMC.** Fit the same model with your own Metropolis sampler on the joint $(p_A, p_B)$ (sample in logit space for an unconstrained target; remember the Jacobian of the transformation). Verify that its posterior agrees with the conjugate answer, and report the acceptance rate and an effective sample size estimate.
4. **Sequential decisions.** Re-run the experiment as a Thompson-sampling bandit using your lab code, and compare the number of users sent to the worse variant against a fixed 50/50 split.
5. **Calibration check.** Simulate 1,000 experiments with known rates and check that your 95% intervals contain the truth about 95% of the time, for both the confidence and credible intervals.

**Write-up (two pages).** When do the frequentist and Bayesian answers diverge? What does "peeking" at a running frequentist test do to its error rate, and why is the Bayesian posterior less affected by it?`,
rubric:["z-test and confidence interval derived and computed correctly","Conjugate posteriors and P(B better than A) reported with a credible interval","Own Metropolis sampler matches the conjugate posterior, with logit-space Jacobian handled","Thompson-sampling comparison quantifies users sent to the worse arm","Coverage simulation checks both interval types","Write-up discusses divergence between methods and the peeking problem"]}
});
