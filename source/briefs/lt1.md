## The puzzle

Statistical learning theory answers one question: when does low error on the training set imply low error on new data? The classical answer bounds the **generalisation gap**, the difference between true risk $L(h)$ and empirical risk $\hat L(h)$, uniformly over a hypothesis class $\mathcal H$: if the bound holds for every $h$ at once, it holds for whatever the learner picks. DE 303 derived such bounds from VC dimension. This module rebuilds them from two sharper tools, concentration of measure and Rademacher complexity, and then confronts them with the fact that deep networks break them.

## Concentration

A sample mean of bounded independent variables concentrates around its expectation exponentially fast. **Hoeffding's inequality** says that for variables in $[a, b]$,
$$P(\bar X - \mu\ge t)\le\exp\Big(-\frac{2nt^2}{(b - a)^2}\Big).$$
**McDiarmid's inequality** generalises it to any function $g(X_1, \ldots, X_n)$ of independent variables whose value changes by at most $c_i$ when the $i$-th argument changes: $P(g - Eg\ge t)\le\exp(-2t^2/\sum_ic_i^2)$. The sample mean has $c_i = 1/n$, recovering Hoeffding. The power of McDiarmid is that the function can be complicated, for instance the worst-case gap $\sup_h(L(h) - \hat L(h))$, which changes by at most $1/n$ when one example is replaced. So the supremum concentrates around its expectation, and the whole problem reduces to bounding that expectation.

The phenomenon has a geometric face that Vershynin's book develops: in high dimensions, Lipschitz functions of many independent variables are nearly constant. Physicists know it as the reason thermodynamics works; a gas of $10^{23}$ molecules has a sharply defined pressure.

## Rademacher complexity

**Symmetrisation** replaces the unknown true risk with a second, "ghost" sample and then introduces random signs $\sigma_i\in\{\pm1\}$, giving
$$E\Big[\sup_h\big(L(h) - \hat L(h)\big)\Big]\le2\,\mathfrak R_n(\mathcal H),\qquad\hat{\mathfrak R}(\mathcal H) = E_\sigma\Big[\sup_h\frac1n\sum_i\sigma_ih(x_i)\Big].$$
The **empirical Rademacher complexity** measures how well the class can correlate with pure noise on the actual sample. It is data-dependent, which is its advantage over VC dimension, and it has clean structural rules: it is unchanged by taking convex hulls, and Talagrand's contraction lemma lets a Lipschitz loss be peeled off. Combining symmetrisation with McDiarmid gives, with probability at least $1 - \delta$, for every $h$:
$$L(h)\le\hat L(h) + 2\mathfrak R_n(\mathcal H) + \sqrt{\frac{\ln(1/\delta)}{2n}}.$$

Two cases have closed forms that the lab verifies. For linear predictors with $\lVert w\rVert\le B$ the supremum is $B\lVert\sum_i\sigma_ix_i\rVert/n$, and Jensen's inequality bounds its expectation by $B\sqrt{\sum_i\lVert x_i\rVert^2}/n$, the proof in this module. The bound depends on the weight norm and not on the dimension, which is the founding idea of **norm-based capacity**. For a finite class, **Massart's lemma** gives $\max_a\lVert a\rVert\sqrt{2\ln|A|}/n$; combined with Sauer's lemma, it recovers VC bounds.

:::example Margins
For a classifier with margin $\gamma$ on normalised data, the ramp loss is $1/\gamma$-Lipschitz, so contraction turns a Rademacher bound on linear functions into $\hat L_\gamma + 2BR/(\gamma\sqrt n) + \ldots$ for the 0-1 error. Large margins buy generalisation regardless of dimension, which is the theory behind support vector machines. Bartlett, Foster and Telgarsky extended the argument to networks, with capacity measured by products of spectral norms across layers divided by the margin.
:::

## Rethinking generalisation

Zhang et al. (2017) ran a simple experiment. Standard convolutional networks, trained on CIFAR-10 with every label replaced by a random one, reached zero training error, barely more slowly than on the true labels. On the true labels the same networks generalise well. The consequence is stark: the empirical Rademacher complexity of the class these networks realise, on this very data, is close to its maximum. Any bound of the form training error plus a capacity term that depends only on the class must be vacuous. Whatever explains generalisation must involve the data and the algorithm, not just the architecture.

Margin bounds escape this in principle, because the networks fitted to random labels have much smaller normalised margins. In practice their numerical values are still far above 1 for real networks, and Jiang et al. found that many such measures correlate poorly, even negatively, with actual generalisation across hyperparameter changes. Nagarajan and Kolter went further and constructed settings in which any two-sided uniform convergence bound is provably vacuous even though the learner generalises.

:::pitfall Vacuous is not wrong
A bound of 340% error is a true statement. The problem is not correctness but explanatory power: a vacuous bound cannot distinguish a network that generalises from one that memorises. The rest of the course looks for statements that can.
:::

## The lab

You will implement Hoeffding's and McDiarmid's bounds and compare them with simulation, estimate Rademacher complexities by Monte Carlo for linear and finite classes, check them against the closed-form and Massart bounds, and assemble the full generalisation bound.
