## What a confidence interval promises

A $1-\alpha$ **confidence interval** is a *random* interval $C_n = [a(X), b(X)]$ such that
$$P_\theta(\theta\in C_n)\ge1-\alpha\quad\text{for every }\theta.$$
The probability refers to the *procedure*, over repeated experiments, not to the particular interval you computed. Once you have $[2.1, 3.4]$, the fixed true $\theta$ is either in it or not. "There is a 95% probability that $\theta$ lies in $[2.1, 3.4]$" is a Bayesian credible-interval statement, which requires a prior. The frequentist reading: if you ran this experiment and procedure many times, 95% of the intervals you produced would contain $\theta$.

The property to check in practice is **coverage**: does the procedure actually achieve its nominal rate across plausible values of $\theta$? An interval that claims 95% and delivers 88% is a bug, however principled its derivation.

### Pivots

The general recipe for an interval is a **pivot**: a function of the data and the parameter whose distribution is known and doesn't depend on $\theta$. For a normal mean with known $\sigma$, $\frac{\bar X - \mu}{\sigma/\sqrt n}\sim\mathcal N(0,1)$, so
$$P\Big(-1.96 \le \frac{\bar X - \mu}{\sigma/\sqrt n} \le 1.96\Big) = 0.95 \iff P\big(\bar X - 1.96\tfrac{\sigma}{\sqrt n} \le \mu \le \bar X + 1.96\tfrac{\sigma}{\sqrt n}\big) = 0.95.$$
Rearranging the inequality *inside* the probability is the whole trick. When $\sigma$ is estimated by the sample standard deviation $S$, the pivot $\frac{\bar X - \mu}{S/\sqrt n}$ has a **Student-$t$** distribution with $n-1$ degrees of freedom. Its heavier tails pay for the uncertainty in $S$: with $n = 5$ the 97.5% quantile is $2.78$, not $1.96$.

:::check Why does a 99% interval come out *wider* than a 95% one from the same data?
To capture $\theta$ more often across repetitions, the procedure must cast a wider net: $z_{0.005} = 2.576$ versus $z_{0.025} = 1.96$. Confidence and precision trade against each other at fixed $n$. Only more data buys both.
:::

## The bootstrap

What if the estimator is complicated (a median, a correlation, a classifier's AUC, the accuracy gap between two models) and there is no formula for its standard error? Efron's **bootstrap** (1979) gives a general answer. The empirical distribution $\hat F_n$, which puts mass $1/n$ on each observation, is your best estimate of the population $F$. So simulate the sampling process from $\hat F_n$ in place of $F$:

1. Draw $B$ **bootstrap samples**, each of size $n$, by sampling the observations **with replacement**.
2. Compute the statistic $T^\ast_b$ on each one.
3. Use the spread of $T^\ast_1,\ldots,T^\ast_B$ to estimate the sampling variability of $T$. The **bootstrap standard error** is their standard deviation. The **percentile interval** takes their $\alpha/2$ and $1-\alpha/2$ quantiles.

The **plug-in principle** behind it: whatever relationship holds between $T$ and $F$, approximate it by the same relationship between $T^\ast$ and $\hat F_n$. Two layers of approximation are involved. The first, $\hat F_n \approx F$, is a statistical error that shrinks only with more data. The second, finite $B$, is Monte Carlo error that you can shrink cheaply. $B = 1{,}000$ to $10{,}000$ is typical for intervals.

Each bootstrap sample contains, on average, about 63.2% of the distinct original points, because a given point is missed by all $n$ draws with probability $(1 - 1/n)^n\to e^{-1}\approx0.368$. Random forests exploit this: the left-out "out-of-bag" points give a free validation set for each tree.

:::example A paired bootstrap for model comparison
Models A and B are evaluated on the same 500 test questions, with accuracies 0.81 and 0.78. Resampling questions with replacement 10,000 times, and recomputing *both* accuracies on each resample, gives 10,000 differences. If the middle 95% of those runs from $-0.004$ to $0.064$, the interval includes 0, and the data don't establish that A is better. Pairing is essential. Because both models face the same hard and easy questions, the difference varies much less than either accuracy alone, and bootstrapping the two models independently would throw that information away and give a needlessly wide interval.
:::

## When the bootstrap works and when it fails

The bootstrap works for smooth functionals of the data: means, regression coefficients, correlations, AUCs and most quantities you'll meet. Its theoretical justification is a CLT-like argument for how the statistic depends on $\hat F_n$. It can fail in four situations.

- **Extreme-value statistics.** For the sample maximum of a Uniform$(0,\theta)$ sample, each bootstrap maximum equals the observed maximum with probability $1 - (1-1/n)^n \to 1 - e^{-1}\approx 0.632$. The bootstrap distribution is mostly a point mass, nothing like the true continuous sampling distribution.
- **Heavy tails** without finite variance.
- **Dependent data** such as time series, users with many sessions, or documents split into many examples. Resampling individual points destroys the dependence and gives intervals that are *too narrow*. Resample whole blocks or clusters instead.
- **Small samples**, where percentile intervals undercover. The **BCa** (bias-corrected and accelerated) interval fixes much of this, and the **studentised** bootstrap is more accurate still when a standard error can be computed for each resample.

:::pitfall Bootstrapping the wrong unit
The unit you resample must be the unit that was sampled independently. If an evaluation set has 50 prompts with 20 sampled completions each, the independent units are the 50 prompts. Resampling the 1,000 completions as if independent can shrink the interval by a factor of $\sqrt{20}$ when completions from the same prompt are highly correlated. This mistake is endemic in LLM evaluation.
:::

> **In ML practice.** Reporting a test accuracy without an interval is reporting half a result. A bootstrap over test examples gives the interval in five lines of code, and a *paired* bootstrap gives an interval for the difference between two models, which is the quantity you actually care about.
