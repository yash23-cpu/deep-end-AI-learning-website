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
