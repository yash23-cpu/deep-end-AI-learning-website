DE.course({
id:"stat",code:"DE 201",zone:2,order:1,title:"Statistical Inference",
tagline:"From data to defensible claims: estimation, likelihood, uncertainty, testing, regression and honest evaluation.",
modeled:[["CMU 36-705 Intermediate Statistics (Larry Wasserman)","https://www.stat.cmu.edu/~larry/=stat705/"],["Stanford STATS 200 Introduction to Statistical Inference","https://explorecourses.stanford.edu/search?q=STATS+200"]],
texts:[["Larry Wasserman, All of Statistics (Springer, 2004)","https://link.springer.com/book/10.1007/978-0-387-21736-9"],["Efron and Hastie, Computer Age Statistical Inference (free PDF)","https://hastie.su.domains/CASI/"],["James, Witten, Hastie and Tibshirani, An Introduction to Statistical Learning, 2nd ed. (free PDF)","https://www.statlearning.com/"]],
prereq:["prob"],
intro:md`Probability runs forward: given the model, what data will we see? Statistics runs backward: given the data, what can we say about the model, and how sure should we be? Machine learning is a branch of statistics that grew its own vocabulary, and the field's recurring embarrassments (benchmark overfitting, leakage, results that vanish on a fresh test set, "significant" improvements that are noise) are statistical failures.

This course follows Wasserman's *All of Statistics*, the book written precisely for computer scientists who need statistics fast and rigorously. You will learn likelihood theory, the bootstrap, hypothesis testing and multiple comparisons, the statistics of linear regression, and the methodology of honest model evaluation.

**Format.** Five modules. Labs are simulation studies: you will repeatedly check whether a method's advertised guarantees (95% coverage, 5% false positives) actually hold.`,
modules:[
{id:"stat1",title:"Estimation and maximum likelihood",
brief:md`
## Estimators and their quality

Probability runs forward: given the model, what will the data look like? Statistics runs backward: given the data, what was the model? A **statistical model** is a family of distributions $\{p_\theta : \theta\in\Theta\}$, and an **estimator** $\hat\theta_n$ is any function of the data $X_1,\ldots,X_n$. Because the data are random, so is $\hat\theta_n$, and we judge it by its **sampling distribution**, the distribution it would have across many repetitions of the experiment:

- **bias** $\mathbb E_\theta[\hat\theta] - \theta$, **variance** $\operatorname{Var}_\theta(\hat\theta)$, and **mean squared error**, $\text{MSE} = \text{bias}^2 + \text{variance}$ (DE 104);
- **consistency**: $\hat\theta_n\to\theta$ in probability as $n\to\infty$;
- the **standard error** $\operatorname{se} = \sqrt{\operatorname{Var}(\hat\theta)}$, the typical size of the estimation error, which usually has to be estimated from the same data.

Unbiasedness is overrated. The **James–Stein** phenomenon makes the point. When estimating three or more normal means at once, the obvious estimator (each sample mean on its own) is *inadmissible*: shrinking all of them toward a common point has strictly lower total MSE for *every* true value of the means. Ridge regression, weight decay and empirical Bayes all exploit the same trade: accept a little bias to buy a large cut in variance.

## Maximum likelihood

The **likelihood** is the probability of the observed data, viewed as a function of the parameter:
$$\mathcal L(\theta) = \prod_ip_\theta(x_i),\qquad \ell(\theta) = \sum_i\log p_\theta(x_i).$$
The maximum-likelihood estimator (MLE) maximises it: it picks the parameter under which the data you actually saw were most probable. Logs turn products into sums, prevent underflow, and don't move the maximiser.

:::example Two MLEs from scratch
**Exponential rate.** $\ell(\lambda) = n\log\lambda - \lambda\sum x_i$. Setting $\ell'(\lambda) = n/\lambda - \sum x_i = 0$ gives $\hat\lambda = 1/\bar x$, and $\ell''(\lambda) = -n/\lambda^2 < 0$ confirms a maximum.

**Uniform$(0,\theta)$.** $\mathcal L(\theta) = \theta^{-n}$ if $\theta \ge \max_i x_i$, and 0 otherwise. This decreases in $\theta$, so $\hat\theta = \max_ix_i$. Calculus would never find it: the maximum sits at a boundary where the likelihood jumps. The MLE is biased downward, since the maximum can never exceed $\theta$, and the regularity conditions below fail, because the support depends on $\theta$. Keep this example in mind as the standard counterexample.
:::

**Training a neural network by minimising cross-entropy *is* maximum likelihood.** The network defines a conditional model $p_\theta(y\mid x)$, and the average negative log-likelihood on the training set is exactly the loss. Squared-error regression is maximum likelihood under Gaussian noise with fixed variance. Every "loss function" is a likelihood you have committed to, whether you meant to or not.

## Why the MLE is the default

Under regularity conditions (a smooth likelihood, a support that doesn't depend on $\theta$, and a true $\theta$ in the interior of $\Theta$), the MLE is:

1. **consistent**;
2. **equivariant**: the MLE of $g(\theta)$ is $g(\hat\theta)$, so the MLE of $\sigma$ is the square root of the MLE of $\sigma^2$;
3. **asymptotically normal**: $(\hat\theta - \theta)/\widehat{\operatorname{se}}\rightsquigarrow\mathcal N(0,1)$, with $\operatorname{se}\approx\sqrt{1/(nI(\theta))}$;
4. **asymptotically efficient**: no well-behaved estimator has a smaller asymptotic variance.

The key quantity is the **Fisher information**
$$I(\theta) = \mathbb E_\theta\left[\Big(\frac{\partial}{\partial\theta}\log p_\theta(X)\Big)^2\right] = -\mathbb E_\theta\left[\frac{\partial^2}{\partial\theta^2}\log p_\theta(X)\right],$$
the variance of the **score** $s(\theta) = \partial_\theta\log p_\theta(X)$. Equivalently, it is the expected curvature of the log-likelihood. The score has mean zero at the true parameter: $\mathbb E[s] = \int \partial_\theta p_\theta = \partial_\theta\int p_\theta = 0$. Differentiating that identity once more gives the equality between the two forms.

*Why asymptotic normality holds, in one line of Taylor.* Expand the total score around the truth: $0 = \ell'(\hat\theta) \approx \ell'(\theta) + (\hat\theta - \theta)\ell''(\theta)$. The term $\ell'(\theta)$ is a sum of $n$ i.i.d. mean-zero terms with variance $I(\theta)$, so by the CLT it is about $\mathcal N(0, nI)$. Meanwhile $-\ell''(\theta) \approx nI$ by the law of large numbers. So $\hat\theta - \theta \approx \ell'(\theta)/(nI) \sim \mathcal N(0, 1/(nI))$.

Sharp curvature means the data pin $\theta$ down tightly. For a Bernoulli observation, $I(p) = \frac{1}{p(1-p)}$, which recovers the familiar $\operatorname{se}(\hat p) = \sqrt{p(1-p)/n}$. The **Cramér–Rao bound** says that any unbiased estimator has variance at least $1/(nI(\theta))$, so the MLE is asymptotically as good as it gets.

:::check Compute the Fisher information of one Poisson($\lambda$) observation, and the asymptotic standard error of $\hat\lambda = \bar x$.
$\log p = x\log\lambda - \lambda - \log x!$, so $\partial^2_\lambda\log p = -x/\lambda^2$ and $I(\lambda) = \mathbb E[X]/\lambda^2 = 1/\lambda$. The standard error is $\sqrt{\lambda/n}$, which matches $\operatorname{Var}(\bar X) = \lambda/n$ exactly.
:::

The Fisher information *matrix* reappears throughout machine learning. It is the metric behind **natural gradient** descent and K-FAC. It is the curvature that **elastic weight consolidation** uses to protect important weights against catastrophic forgetting. And it sets the width of **Laplace approximations** to Bayesian posteriors.

## The Wald interval, and where asymptotics fail

Asymptotic normality immediately suggests the **Wald interval** $\hat\theta\pm z_{\alpha/2}\,\widehat{\operatorname{se}}$, which is $\hat p \pm 1.96\sqrt{\hat p(1-\hat p)/n}$ for a proportion. It is the interval most people use, and for proportions it is often bad.

:::pitfall The Wald interval for a proportion
With $\hat p = 0$, for example a model that made no errors on a small test set, the estimated standard error is 0 and the interval collapses to $\{0\}$, whatever $n$ is. More generally, its actual coverage oscillates erratically with $n$ and $p$, and it falls well below 95% near the boundaries even for $n$ in the hundreds (Brown, Cai and DasGupta, 2001). The **Wilson interval** inverts the score test instead of plugging in $\hat p$, and it behaves far better. The lab measures the difference by simulation.
:::

The "rule of three" is the right reflex for zero observed events: if 0 of $n$ trials fail, an approximate 95% upper bound on the failure rate is $3/n$, because $(1-p)^n \ge 0.05$ requires $p \lesssim 3/n$. A system with no failures in 300 tests can still fail as often as 1% of the time.
`,
read:[
{min:300,t:"Wasserman, All of Statistics, ch. 6 (models and inference) and ch. 9 (parametric inference: MLE, Fisher information, delta method)",u:"https://link.springer.com/book/10.1007/978-0-387-21736-9",req:true,note:"Chapter 9 is the core of this module. Work its exercises 1–3 and 7."},
{min:120,t:"Wasserman, CMU 36-705 lecture notes on maximum likelihood and asymptotic theory",u:"https://www.stat.cmu.edu/~larry/=stat705/",req:true},
{min:90,t:"Brown, Cai and DasGupta, Interval Estimation for a Binomial Proportion, Statistical Science 16(2), 2001",u:"https://projecteuclid.org/journals/statistical-science/volume-16/issue-2/Interval-Estimation-for-a-Binomial-Proportion/10.1214/ss/1009213286.full",req:false,note:"A famous demonstration of how erratic the Wald interval's coverage is."},
{min:90,t:"Efron and Hastie, Computer Age Statistical Inference, ch. 4 (Fisherian inference and maximum likelihood)",u:"https://hastie.su.domains/CASI/",req:false}],
ex:[
{t:"num",q:md`Observations from an Exponential($\lambda$) distribution have sample mean 4. What is the MLE of $\lambda$?`,a:0.25,tol:1e-9,why:md`$\ell(\lambda) = n\log\lambda - \lambda\sum x_i$; setting $\ell'(\lambda) = n/\lambda - \sum x_i = 0$ gives $\hat\lambda = 1/\bar x = 0.25$.`},
{t:"num",q:md`What is the Fisher information of a single Bernoulli($p$) observation at $p = 0.2$?`,a:6.25,tol:1e-9,why:md`$I(p) = \frac{1}{p(1-p)} = \frac{1}{0.16} = 6.25$.`},
{t:"num",q:md`With $n = 100$ Bernoulli observations and $\hat p = 0.2$, what is the estimated standard error of $\hat p$?`,a:0.04,tol:1e-9,why:md`$\sqrt{\hat p(1-\hat p)/n} = \sqrt{0.16/100} = 0.04$, which equals $1/\sqrt{nI(\hat p)}$.`},
{t:"mc",q:md`The MLE of a normal standard deviation $\sigma$ is $\hat\sigma = \sqrt{\frac1n\sum(x_i - \bar x)^2}$. Which property of the MLE does this illustrate?`,o:[md`Equivariance: the MLE of $\sqrt{\sigma^2}$ is $\sqrt{\hat\sigma^2}$`,"Unbiasedness","Efficiency in finite samples","The Cramér–Rao bound"],a:0,why:md`Maximum likelihood commutes with reparameterisation. Note that $\hat\sigma$ is biased for $\sigma$ (and $\hat\sigma^2$ for $\sigma^2$).`},
{t:"mc",q:md`Minimising the average cross-entropy loss of a classifier $p_\theta(y\mid x)$ on a training set is equivalent to:`,o:[md`Maximum likelihood estimation of $\theta$ for the conditional model`,"Minimising the classifier's error rate","Method-of-moments estimation","Maximising the Fisher information"],a:0,why:md`The loss is $-\frac1n\sum_i\log p_\theta(y_i\mid x_i)$, the negative average log-likelihood.`},
{t:"proof",q:md`Let $X_1,\ldots,X_n\sim\mathcal N(\mu,\sigma^2)$ i.i.d. Derive the MLEs $\hat\mu$ and $\hat\sigma^2$, and show that $\mathbb E[\hat\sigma^2] = \frac{n-1}{n}\sigma^2$.`,sol:md`$\ell(\mu,\sigma^2) = -\frac n2\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_i(x_i - \mu)^2$.

$\partial_\mu\ell = \frac{1}{\sigma^2}\sum_i(x_i - \mu) = 0\Rightarrow\hat\mu = \bar x$.

$\partial_{\sigma^2}\ell = -\frac{n}{2\sigma^2} + \frac{1}{2\sigma^4}\sum_i(x_i - \mu)^2 = 0\Rightarrow\hat\sigma^2 = \frac1n\sum_i(x_i - \bar x)^2$ (substituting $\hat\mu$). The second derivatives confirm a maximum.

From the Bessel-correction result (DE 104 exam), $\mathbb E\left[\sum_i(X_i - \bar X)^2\right] = (n-1)\sigma^2$, so $\mathbb E[\hat\sigma^2] = \frac{n-1}{n}\sigma^2$: biased downward, but consistent, with bias $-\sigma^2/n\to0$. ∎`}
],
lab:{title:"Lab: when asymptotics lie",pkgs:["numpy"],
prompt:md`1. \`mle_exponential(x)\` returns $\hat\lambda$; \`mle_normal(x)\` returns $(\hat\mu, \hat\sigma^2)$ with the MLE (divide-by-$n$) variance.
2. \`wald_ci(k, n, z=1.959964)\` returns the Wald interval for a proportion from \`k\` successes in \`n\` trials, clipped to $[0, 1]$.
3. \`wilson_ci(k, n, z=1.959964)\` returns the Wilson score interval
$$\frac{\hat p + \frac{z^2}{2n}}{1 + \frac{z^2}{n}}\pm\frac{z}{1 + \frac{z^2}{n}}\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}.$$
4. \`coverage(ci_fn, p, n, reps, rng)\`: the fraction of simulated experiments whose interval contains the true \`p\`.

The tests check that Wald coverage collapses for rare events in small samples while Wilson's holds up.`,
starter:md`import numpy as np

def mle_exponential(x):
    pass

def mle_normal(x):
    pass

def wald_ci(k, n, z=1.959964):
    pass

def wilson_ci(k, n, z=1.959964):
    pass

def coverage(ci_fn, p, n, reps, rng):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
x = rng.exponential(1 / 3.0, 100000)
assert abs(mle_exponential(x) - 3.0) < 0.05
y = rng.normal(2.0, 1.5, 100000)
m, v = mle_normal(y)
assert abs(m - 2.0) < 0.02 and abs(v - 2.25) < 0.05
assert abs(mle_normal(np.array([1.0, 3.0]))[1] - 1.0) < 1e-12, "MLE variance divides by n"
lo, hi = wald_ci(0, 20)
assert lo == 0 and hi == 0, "Wald interval collapses at k = 0"
lo, hi = wilson_ci(0, 20)
assert lo == 0 or abs(lo) < 1e-12
assert 0.15 < hi < 0.18, f"Wilson upper bound at k=0, n=20 should be about 0.161, got {hi}"
c_w = coverage(wald_ci, 0.5, 100, 20000, rng)
assert 0.93 < c_w < 0.97, f"Wald coverage at p=0.5, n=100: {c_w}"
c_wald_rare = coverage(wald_ci, 0.02, 20, 20000, rng)
c_wil_rare = coverage(wilson_ci, 0.02, 20, 20000, rng)
assert c_wald_rare < 0.5, f"Wald should fail badly for rare events: {c_wald_rare}"
assert c_wil_rare > 0.9, f"Wilson should be close to nominal: {c_wil_rare}"
print(f"rare-event coverage: Wald {c_wald_rare:.3f}, Wilson {c_wil_rare:.3f}")
print("all good")
`,
solution:md`import numpy as np

def mle_exponential(x):
    return 1.0 / np.mean(x)

def mle_normal(x):
    x = np.asarray(x, float)
    return x.mean(), ((x - x.mean()) ** 2).mean()

def wald_ci(k, n, z=1.959964):
    p = k / n
    h = z * np.sqrt(p * (1 - p) / n)
    return max(0.0, p - h), min(1.0, p + h)

def wilson_ci(k, n, z=1.959964):
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z / d * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return max(0.0, c - h), min(1.0, c + h)

def coverage(ci_fn, p, n, reps, rng):
    ks = rng.binomial(n, p, reps)
    hits = 0
    for k in ks:
        lo, hi = ci_fn(int(k), n)
        hits += lo <= p <= hi
    return hits / reps
`}},
{id:"stat2",title:"Confidence intervals and the bootstrap",
brief:md`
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
`,
read:[
{min:150,t:"Wasserman, All of Statistics, ch. 7 (estimating the CDF) and ch. 8 (the bootstrap)",u:"https://link.springer.com/book/10.1007/978-0-387-21736-9",req:true},
{min:180,t:"Efron and Hastie, Computer Age Statistical Inference, ch. 10–11 (the jackknife and bootstrap; bootstrap confidence intervals)",u:"https://hastie.su.domains/CASI/",req:true,note:"Written by the bootstrap's inventor. Section 11.3 covers the BCa interval."},
{min:90,t:"Bradley Efron, Bootstrap Methods: Another Look at the Jackknife, Annals of Statistics 7(1), 1979",u:"https://projecteuclid.org/journals/annals-of-statistics/volume-7/issue-1/Bootstrap-Methods-Another-Look-at-the-Jackknife/10.1214/aos/1176344552.full",req:false,note:"The original paper."},
{min:60,t:"Hoeffding versus CLT intervals: Wasserman, ch. 4 (inequalities)",u:"https://link.springer.com/book/10.1007/978-0-387-21736-9",req:false}],
ex:[
{t:"mc",q:md`A 95% confidence interval for a mean comes out as $[2.1, 3.4]$. Which interpretation is correct?`,o:["If we repeated the whole experiment many times, about 95% of the intervals produced this way would contain the true mean","There is a 95% probability the true mean lies in $[2.1, 3.4]$","95% of the data lie in $[2.1, 3.4]$","The sample mean is within $[2.1, 3.4]$ with 95% probability"],a:0,why:md`The 95% is a property of the procedure. The second statement requires a prior and is a Bayesian credible interval.`},
{t:"num",q:md`$n = 25$ observations with known $\sigma = 10$. What is the half-width of the 95% $z$-interval for the mean? Use 1.96.`,a:3.92,tol:1e-9,why:md`$1.96\cdot10/\sqrt{25} = 3.92$.`},
{t:"num",q:md`For large $n$, what is the probability that a particular observation does **not** appear in a bootstrap sample? (4 decimal places)`,a:Math.exp(-1),tol:1e-4,why:md`$(1 - 1/n)^n\to e^{-1}\approx0.3679$.`},
{t:"mc",q:md`For which statistic does the naive nonparametric bootstrap famously fail?`,o:[md`The maximum of a Uniform$(0,\theta)$ sample, as an estimate of $\theta$`,"The sample mean of Gaussian data","A regression coefficient with i.i.d. errors","The sample median of a continuous distribution with positive density at the median"],a:0,why:md`The bootstrap maximum equals the sample maximum with probability about $1 - e^{-1}\approx0.63$, so its bootstrap distribution has a point mass that the true sampling distribution lacks.`},
{t:"mc",q:md`You bootstrap the error rate of a model on a time series of daily predictions, resampling individual days. The resulting interval is most likely:`,o:["Too narrow, because positively correlated errors make the effective sample size smaller than the number of days","Too wide","Exactly right","Undefined"],a:0,why:md`Resampling individual points destroys the dependence. Use a block bootstrap that resamples contiguous stretches.`},
{t:"proof",q:md`Prove that $\lim_{n\to\infty}(1 - 1/n)^n = e^{-1}$.`,sol:md`Take logs: $n\log(1 - 1/n)$. With the Taylor expansion $\log(1 - x) = -x - x^2/2 - \cdots$ for $|x| < 1$,
$$n\log(1 - 1/n) = n\left(-\frac1n - \frac{1}{2n^2} - O(n^{-3})\right) = -1 - \frac{1}{2n} - O(n^{-2})\to-1.$$
By continuity of $\exp$, $(1 - 1/n)^n\to e^{-1}$. ∎`}
],
lab:{title:"Lab: bootstrap intervals and their coverage",pkgs:["numpy"],
prompt:md`1. \`bootstrap_dist(x, stat, B, rng)\`: an array of \`B\` bootstrap replicates of \`stat\` (a function of a 1-D array).
2. \`percentile_ci(x, stat, B, alpha, rng)\`: the percentile interval.
3. \`paired_bootstrap_diff(correct_a, correct_b, B, alpha, rng)\`: given 0/1 arrays of per-example correctness for two models on the **same** test set, return \`(diff, lo, hi)\`: the observed accuracy difference (B minus A) and its percentile interval, resampling example indices jointly.

Vectorise: draw a \`(B, n)\` matrix of indices with \`rng.integers\`.`,
starter:md`import numpy as np

def bootstrap_dist(x, stat, B, rng):
    pass

def percentile_ci(x, stat, B, alpha, rng):
    pass

def paired_bootstrap_diff(correct_a, correct_b, B, alpha, rng):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(10, 2, 400)
d = bootstrap_dist(x, np.mean, 4000, rng)
assert d is not None and len(d) == 4000
assert abs(d.std() - 2 / np.sqrt(400)) < 0.015, f"bootstrap SE {d.std():.4f} should be about 0.1"
hits = 0
for s in range(300):
    r = np.random.default_rng(100 + s)
    sample = r.exponential(1.0, 60)
    lo, hi = percentile_ci(sample, np.mean, 1000, 0.1, r)
    hits += lo <= 1.0 <= hi
assert 0.82 < hits / 300 < 0.95, f"90% percentile CI coverage {hits/300:.3f}"
a = (rng.random(1000) < 0.80).astype(int)
flip = rng.random(1000) < 0.06
b = np.where(flip, 1, a)
diff, lo, hi = paired_bootstrap_diff(a, b, 4000, 0.05, rng)
assert abs(diff - (b.mean() - a.mean())) < 1e-12
assert lo > 0, "paired bootstrap should detect B's improvement"
ua = rng.permutation(a)
_, lo_u, hi_u = paired_bootstrap_diff(ua, b, 4000, 0.05, rng)
assert (hi - lo) < 0.6 * (hi_u - lo_u), "pairing should give a much narrower interval than unrelated samples"
print("all good")
`,
solution:md`import numpy as np

def bootstrap_dist(x, stat, B, rng):
    x = np.asarray(x)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    return np.array([stat(x[i]) for i in idx])

def percentile_ci(x, stat, B, alpha, rng):
    d = bootstrap_dist(x, stat, B, rng)
    return np.quantile(d, alpha / 2), np.quantile(d, 1 - alpha / 2)

def paired_bootstrap_diff(correct_a, correct_b, B, alpha, rng):
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    return b.mean() - a.mean(), np.quantile(diffs, alpha / 2), np.quantile(diffs, 1 - alpha / 2)
`}},
{id:"stat3",title:"Hypothesis testing and multiple comparisons",
brief:md`
## The logic of a test

A hypothesis test is a decision rule with controlled error rates. Split the possibilities into a **null hypothesis** $H_0$ (typically "no effect": the models are equally good, the coin is fair) and an alternative $H_1$. Choose a test statistic $T$ and a rejection region $R$. Two errors are possible:

| | $H_0$ true | $H_0$ false |
|---|---|---|
| reject | **type I error** (false positive), rate $\alpha$ | correct; probability = **power** |
| don't reject | correct | **type II error** (false negative), rate $\beta$ |

Tests fix $\alpha$ in advance, conventionally at 0.05, and then try to maximise power. Power grows with sample size and with effect size, and it falls as noise increases. The asymmetry is deliberate: $H_0$ is the claim you will abandon only on strong evidence.

### p-values

The **p-value** is the probability, computed under $H_0$, of a test statistic at least as extreme as the one you observed. It measures how surprising the data would be if $H_0$ were true. Three things it is *not*:

1. It is not $P(H_0 \text{ true}\mid\text{data})$. That would need a prior, as in DE 104's base-rate example.
2. It is not the size of the effect. A tiny effect with huge $n$ gives a tiny $p$. Report effect sizes with intervals.
3. A large p-value is not evidence *for* $H_0$. It may only reflect low power.

One fact makes p-values work as a decision rule. If $H_0$ is true and $T$ is continuous, the p-value is **Uniform$(0, 1)$**, so "reject when $p\le\alpha$" has type I error exactly $\alpha$. That's this module's proof problem, and it is the probability integral transform from DE 104 in disguise.

:::example Power, concretely
You test whether a new model's accuracy exceeds a baseline's known 0.80, using a one-sided $z$-test at $\alpha = 0.05$ on $n$ test items. If the true accuracy is 0.82, the standardised effect is $0.02/\sqrt{0.8\cdot0.2/n}$. Power is about $\Phi\big(0.02\sqrt n/0.4 - 1.645\big)$. With $n = 500$ that's $\Phi(-0.53) \approx 0.30$, so the test usually *misses* a real 2-point improvement. With $n = 2{,}500$ it's $\Phi(0.855) \approx 0.80$. Calculations like this, done *before* collecting data, tell you whether an experiment can possibly answer its question.
:::

### Likelihood ratios are the right currency

The **Neyman–Pearson lemma** says that for two simple hypotheses, the most powerful level-$\alpha$ test rejects when the likelihood ratio $\Lambda(x) = p_1(x)/p_0(x)$ exceeds a threshold. Every good test is a likelihood ratio test, at least approximately, and the **generalised likelihood ratio** statistic $2\log\Lambda$ is asymptotically $\chi^2$ under $H_0$ (Wilks' theorem). The same ratio drives sequential testing (**SPRT**), which stops as soon as the evidence is decisive, and it appears as the density ratios in off-policy reinforcement learning and in GAN theory.

## Permutation tests

To test whether two groups differ without assuming any distribution, start from the null hypothesis that the group labels don't matter. Under it, every relabelling of the pooled data is equally likely. So:

1. Compute the observed statistic, say $d_{\text{obs}} = \bar x - \bar y$.
2. Shuffle the labels $B$ times, recomputing the statistic each time.
3. The p-value is $\dfrac{1 + \#\{b : |d^\ast_b| \ge |d_{\text{obs}}|\}}{1 + B}$.

The "+1" counts the observed labelling as one of the permutations. It guarantees the p-value is never exactly 0, and it keeps the test valid at every $B$. Permutation tests are **exact** under exchangeability, they work for any statistic (medians, AUCs, F1 scores), and they are well suited to comparing models. For paired data, such as two models scored on the same items, permute *within* pairs by randomly swapping each item's two scores. That is the **paired permutation** or sign-flip test.

:::check Why does the permutation test assume *exchangeability* rather than independence?
The null must make every relabelling equally likely. That needs the joint distribution to be invariant under permuting units, which is exchangeability. If units are dependent in a way that labels track, for example time-ordered data with the treatment applied later, shuffling breaks the structure and the test becomes invalid.
:::

## Multiple comparisons

Run 20 independent tests at $\alpha = 0.05$ when every null is true, and the chance of at least one false positive is $1 - 0.95^{20}\approx0.64$. This is how most spurious findings are made, in machine learning as elsewhere: try enough architectures, seeds, prompts or hyperparameters, and one will look significantly better by chance.

**Bonferroni** controls the **family-wise error rate** (FWER), the probability of *any* false positive, by testing each of $m$ hypotheses at $\alpha/m$. The proof is just the union bound, so it holds under any dependence. It's simple and safe but conservative: with $m = 10{,}000$, you need $p < 5\times10^{-6}$.

**Benjamini–Hochberg** (BH) controls the **false discovery rate** (FDR), the expected *fraction* of rejections that are false:
$$\text{FDR} = \mathbb E\Big[\frac{V}{\max(R, 1)}\Big],$$
where $V$ is the number of false rejections and $R$ the number of rejections. Sort the p-values $p_{(1)}\le\cdots\le p_{(m)}$, find the largest $k$ with $p_{(k)}\le\frac{k}{m}q$, and reject the hypotheses with the $k$ smallest p-values. The threshold *rises* with rank: the more small p-values there are, the more lenient each comparison becomes. For independent tests, BH guarantees $\text{FDR} \le \frac{m_0}{m}q \le q$, where $m_0$ is the number of true nulls. It is far more powerful than Bonferroni when many hypotheses are tested, and it is standard in genomics.

:::pitfall Step-up, not stop-at-first-failure
BH finds the *largest* $k$ satisfying the condition and rejects everything up to it, even if some smaller-ranked p-values individually miss their own thresholds. Stopping at the first failure gives a different and less powerful procedure. The lab's test case is built to catch exactly this mistake.
:::

> **The garden of forking paths** (Gelman and Loken). Even without explicitly running many tests, every data-dependent analysis choice (which metric, which subset, which checkpoint, which seed to report) is an implicit comparison, and nominal p-values no longer mean what they claim. The defences are to pre-register the analysis, hold out a final test set that is touched exactly once, report all runs, and treat leaderboards built by repeated submission to one test set with suspicion. They overfit to the test set through the analyst.
`,
read:[
{min:180,t:"Wasserman, All of Statistics, ch. 10 (hypothesis testing and p-values), including section 10.7 on multiple testing",u:"https://link.springer.com/book/10.1007/978-0-387-21736-9",req:true},
{min:75,t:"Benjamini and Hochberg, Controlling the False Discovery Rate, JRSS-B 57(1), 1995",u:"https://www.jstor.org/stable/2346101",req:true,note:"One of the most cited statistics papers ever. The procedure is in section 3; the proof is short."},
{min:30,t:"Wasserstein and Lazar, The ASA Statement on p-Values: Context, Process, and Purpose, The American Statistician 70(2), 2016",u:"https://www.tandfonline.com/doi/full/10.1080/00031305.2016.1154108",req:false,note:"Six principles about what p-values do and do not mean."},
{min:45,t:"Gelman and Loken, The garden of forking paths (2013)",u:"https://sites.stat.columbia.edu/gelman/research/unpublished/p_hacking.pdf",req:false}],
ex:[
{t:"mc",q:md`A test gives $p = 0.03$. Which statement is correct?`,o:["If $H_0$ were true, a result at least this extreme would occur about 3% of the time","There is a 3% chance that $H_0$ is true","There is a 97% chance that $H_1$ is true","The effect is large"],a:0,why:md`A p-value is computed assuming $H_0$. It says nothing directly about the probability of $H_0$, and nothing about effect size.`},
{t:"num",q:md`20 independent tests are run at level 0.05, and all 20 null hypotheses are true. What is the probability of at least one rejection? (4 decimal places)`,a:1-Math.pow(0.95,20),tol:1e-4,why:md`$1 - 0.95^{20}\approx0.6415$.`},
{t:"num",q:md`Bonferroni correction for 50 tests at family-wise level 0.05: what per-test threshold do you use?`,a:0.001,tol:1e-12,why:md`$0.05/50 = 0.001$.`},
{t:"num",q:md`Benjamini–Hochberg at $q = 0.05$ with these 10 p-values: 0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216. How many hypotheses are rejected?`,a:2,tol:0,why:md`Thresholds are $0.005k$. $p_{(1)} = 0.001\le0.005$ and $p_{(2)} = 0.008\le0.010$, but $p_{(k)} > 0.005k$ for every $k\ge3$ (e.g. $0.039 > 0.015$). The largest qualifying $k$ is 2.`},
{t:"multi",q:md`Which changes increase the power of a test, all else equal? Select all that apply.`,o:["Larger sample size","Larger true effect size",md`Smaller significance level $\alpha$`,"Lower noise variance"],a:[0,1,3],why:md`Making $\alpha$ smaller makes rejection harder and so *reduces* power.`},
{t:"proof",q:md`Let $T$ be a test statistic with continuous, strictly increasing CDF $F_0$ under $H_0$, and define the one-sided p-value $P = 1 - F_0(T)$. Prove that under $H_0$, $P\sim\text{Uniform}(0,1)$.`,sol:md`Under $H_0$, $F_0(T)\sim\text{Uniform}(0,1)$ by the probability integral transform: for $u\in(0,1)$, $P(F_0(T)\le u) = P(T\le F_0^{-1}(u)) = F_0(F_0^{-1}(u)) = u$. If $U$ is uniform then so is $1 - U$, hence $P = 1 - F_0(T)$ is uniform. Consequently $P(P\le\alpha) = \alpha$: rejecting when $p\le\alpha$ has type I error exactly $\alpha$. ∎`}
],
lab:{title:"Lab: permutation tests and false discovery rates",pkgs:["numpy"],
prompt:md`1. \`perm_test(x, y, B, rng)\`: two-sided permutation test for a difference in means. Return \`(observed_diff, p_value)\` with \`observed_diff = mean(x) - mean(y)\` and $p = \frac{1 + \#\{|d^*|\ge|d_{\text{obs}}|\}}{1 + B}$.
2. \`bonferroni(pvals, alpha)\` and \`benjamini_hochberg(pvals, q)\`, each returning a boolean array (in the original order) marking rejections.
3. \`fdr_sim(m, m1, effect, n, q, reps, rng)\`: simulate \`m\` one-sample z-tests on \`n\` observations each, where the first \`m1\` hypotheses have true mean \`effect\` and the rest mean 0 (unit variance, two-sided p-values from the normal CDF). Return the average false discovery proportion of BH across \`reps\` repetitions (define it as 0 when nothing is rejected).`,
starter:md`import numpy as np
from math import erfc, sqrt

def norm_two_sided_p(z):
    return erfc(abs(z) / sqrt(2))

def perm_test(x, y, B, rng):
    pass

def bonferroni(pvals, alpha):
    pass

def benjamini_hochberg(pvals, q):
    pass

def fdr_sim(m, m1, effect, n, q, reps, rng):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
x, y = rng.normal(0.8, 1, 40), rng.normal(0, 1, 40)
d, p = perm_test(x, y, 5000, rng)
assert abs(d - (x.mean() - y.mean())) < 1e-12 and p < 0.05, f"should detect the shift, p = {p}"
null_p = [perm_test(rng.normal(size=15), rng.normal(size=15), 300, rng)[1] for _ in range(300)]
assert abs(np.mean(np.array(null_p) <= 0.1) - 0.1) < 0.05, "under H0 the p-value should be roughly uniform"
pv = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
assert benjamini_hochberg(pv, 0.05).sum() == 2
assert list(bonferroni(pv, 0.05)) == [True] + [False] * 9
shuffled = rng.permutation(pv)
assert set(shuffled[benjamini_hochberg(shuffled, 0.05)]) == {0.001, 0.008}, "keep the original order"
fdr = fdr_sim(200, 20, 3.0, 1, 0.1, 200, rng)
assert fdr < 0.1, f"BH should keep the FDR below q (got {fdr:.3f})"
print(f"empirical FDR {fdr:.3f} at q = 0.1")
print("all good")
`,
solution:md`import numpy as np
from math import erfc, sqrt

def norm_two_sided_p(z):
    return erfc(abs(z) / sqrt(2))

def perm_test(x, y, B, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    obs = x.mean() - y.mean()
    pooled = np.concatenate([x, y])
    n = len(x)
    count = 0
    for _ in range(B):
        z = rng.permutation(pooled)
        count += abs(z[:n].mean() - z[n:].mean()) >= abs(obs) - 1e-12
    return obs, (1 + count) / (1 + B)

def bonferroni(pvals, alpha):
    pvals = np.asarray(pvals)
    return pvals <= alpha / len(pvals)

def benjamini_hochberg(pvals, q):
    pvals = np.asarray(pvals)
    m = len(pvals)
    order = np.argsort(pvals)
    ok = pvals[order] <= q * np.arange(1, m + 1) / m
    rej = np.zeros(m, bool)
    if ok.any():
        k = np.max(np.nonzero(ok)[0])
        rej[order[:k + 1]] = True
    return rej

def fdr_sim(m, m1, effect, n, q, reps, rng):
    props = []
    for _ in range(reps):
        means = np.r_[np.full(m1, effect), np.zeros(m - m1)]
        z = rng.normal(means, 1, size=(n, m)).mean(axis=0) * np.sqrt(n)
        p = np.array([norm_two_sided_p(v) for v in z])
        rej = benjamini_hochberg(p, q)
        props.append(rej[m1:].sum() / max(rej.sum(), 1))
    return float(np.mean(props))
`}},
{id:"stat4",title:"The statistics of linear regression",
brief:md`
## The model

DE 102 treated least squares as geometry. Now treat it as **inference**. The linear model is
$$y = X\beta + \varepsilon,\qquad X\in\mathbb R^{n\times p}\ \text{fixed, full column rank},\quad \mathbb E[\varepsilon] = 0,\quad \operatorname{Cov}(\varepsilon) = \sigma^2I.$$
Ordinary least squares gives $\hat\beta = (X^\top X)^{-1}X^\top y$. Substitute the model: $\hat\beta = \beta + (X^\top X)^{-1}X^\top\varepsilon$. Everything follows from that one line.

- **Unbiased:** $\mathbb E[\hat\beta] = \beta + (X^\top X)^{-1}X^\top\mathbb E[\varepsilon] = \beta$.
- **Covariance:** with $A = (X^\top X)^{-1}X^\top$, $\operatorname{Cov}(\hat\beta) = A\,\sigma^2I\,A^\top = \sigma^2(X^\top X)^{-1}$.
- **Estimating $\sigma^2$:** $\hat\sigma^2 = \frac{\|y - X\hat\beta\|^2}{n - p}$ is unbiased. The residual lives in the $(n-p)$-dimensional orthogonal complement of $C(X)$, so it has only $n-p$ "degrees of freedom" of noise, and dividing by $n$ would underestimate. This is the regression version of the $n-1$ in the sample variance.
- **Inference:** with Gaussian errors, $\hat\beta$ is exactly Gaussian, and $\frac{\hat\beta_j - \beta_j}{\widehat{\operatorname{se}}_j}\sim t_{n-p}$ with $\widehat{\operatorname{se}}_j = \hat\sigma\sqrt{[(X^\top X)^{-1}]_{jj}}$. That gives confidence intervals and tests for each coefficient. Without Gaussianity, the CLT makes this approximately right for large $n$.

**Gauss–Markov theorem.** Under these assumptions (no Gaussianity needed), OLS is the **best linear unbiased estimator** (BLUE). For any other estimator $\tilde\beta = Cy$ with $\mathbb E\tilde\beta = \beta$ for all $\beta$, the difference $\operatorname{Cov}(\tilde\beta) - \operatorname{Cov}(\hat\beta)$ is positive semidefinite.

*Proof sketch.* Unbiasedness for all $\beta$ forces $CX = I$. Write $C = A + D$, where $A$ is the OLS matrix. Then $DX = 0$, so $AD^\top = (X^\top X)^{-1}X^\top D^\top = 0$, the cross terms vanish, and $\operatorname{Cov}(\tilde\beta) = \sigma^2(AA^\top + DD^\top) \succeq \sigma^2AA^\top$. $\blacksquare$

:::example A standard error by hand
Fit $y = a + bx$ to $(0, 1), (1, 1), (2, 3), (3, 3)$. Here $\bar x = 1.5$, $\bar y = 2$, $S_{xx} = \sum(x_i - \bar x)^2 = 5$ and $S_{xy} = \sum(x_i-\bar x)(y_i - \bar y) = 4$. So $\hat b = 4/5 = 0.8$ and $\hat a = 2 - 0.8\cdot1.5 = 0.8$. The residuals are $(0.2, -0.6, 0.6, -0.2)$, with $\text{RSS} = 0.8$, so $\hat\sigma^2 = 0.8/(4-2) = 0.4$. Then $\operatorname{se}(\hat b) = \hat\sigma/\sqrt{S_{xx}} = \sqrt{0.4/5} \approx 0.283$. The 95% interval uses $t_2$, whose 97.5% quantile is $4.30$: $0.8 \pm 1.22$, which includes 0. With four points, even a visible trend isn't established.
:::

## Reading the covariance

$\operatorname{se}(\hat\beta_j)$ depends on $[(X^\top X)^{-1}]_{jj}$, and that entry explodes when column $j$ is nearly a linear combination of the others. Precisely, $[(X^\top X)^{-1}]_{jj} = \frac{1}{\|x_j\|^2(1 - R_j^2)}$ for centred columns, where $R_j^2$ is the $R^2$ from regressing $x_j$ on the other columns. The factor $1/(1 - R_j^2)$ is the **variance inflation factor**. **Multicollinearity** therefore inflates standard errors, and individual coefficients become unstable and uninterpretable, even while predictions stay accurate, since predictions depend only on the well-determined combinations. That's why "the coefficient on feature 7" is rarely meaningful in a model with many correlated features, and why "feature importance" read from raw coefficients is fragile.

$R^2 = 1 - \text{RSS}/\text{TSS}$ is the fraction of variance explained. It can never decrease when you add a feature, even pure noise, so it can't guide model selection by itself. Held-out error can.

:::pitfall Coefficients are not causal effects
$\hat\beta_j$ estimates how $\mathbb E[y]$ changes with $x_j$ *holding the other included features fixed* in the observed data. If a confounder is omitted, $\hat\beta_j$ absorbs its effect (**omitted-variable bias**). If you include a variable that is itself caused by the treatment, you can manufacture an effect from nothing. Regression answers predictive questions. Causal questions need a causal design or explicit causal assumptions.
:::

## Regularisation as shrinkage

Gauss–Markov is about **unbiased** estimators, and that's exactly its limitation. **Ridge regression**
$$\hat\beta_\lambda = \arg\min_\beta\|y - X\beta\|^2 + \lambda\|\beta\|^2 = (X^\top X + \lambda I)^{-1}X^\top y$$
is biased, but it is well-defined for every $\lambda > 0$, even when $p > n$, and for a suitable $\lambda$ it has strictly lower MSE than OLS whenever $\sigma^2 > 0$ (Hoerl and Kennard, 1970).

The SVD makes it transparent. With $X = UDV^\top$, OLS fits the component of $y$ along each $u_j$ and divides by $d_j$, while ridge multiplies that component by
$$\frac{d_j}{d_j^2 + \lambda}\quad\text{instead of}\quad\frac{1}{d_j}.$$
Equivalently, each fitted component is *shrunk* by the factor $\frac{d_j^2}{d_j^2 + \lambda}$. Directions in which the data vary a lot (large $d_j$) are barely touched. Directions the data barely inform (small $d_j$, which is where the variance explodes) are shrunk towards 0. The **effective degrees of freedom**, $\sum_j\frac{d_j^2}{d_j^2+\lambda}$, slide from $p$ at $\lambda = 0$ down to 0 as $\lambda\to\infty$.

The **lasso** ($\lambda\|\beta\|_1$) produces exact zeros, and hence feature selection, because the $\ell_1$ ball has corners on the axes. Both are MAP estimates: ridge under a Gaussian prior and lasso under a Laplace prior (DE 104 module 5).

:::check In ridge regression with $\lambda = 10$, a direction with singular value $d = 1$ is shrunk by what factor? One with $d = 30$?
$1/(1 + 10) \approx 0.09$, so it's almost eliminated. $900/910 \approx 0.99$, so it's almost untouched. Ridge is a soft, data-adaptive version of truncating small singular values.
:::

## Choosing $\lambda$: cross-validation

Split the data into $K$ folds. For each candidate $\lambda$, fit on $K-1$ folds, measure the error on the held-out fold, and average across folds. Pick the $\lambda$ with the lowest average error, then refit on all the data. $K = 5$ or $10$ is standard, and it trades bias (each fit uses less data) against variance and compute. Search $\lambda$ on a **log grid**, such as $10^{-4}$ to $10^{4}$, because its effect is multiplicative.

Two rules are not optional.

1. Every data-dependent preprocessing step (standardisation, feature selection, imputation, PCA) must be **fitted inside each training fold** and then applied to the held-out fold. Fitting it on all the data first leaks held-out information into training. A pipeline that selects the 100 features most correlated with $y$ on the full dataset, then cross-validates, can show excellent accuracy on pure noise.
2. The CV error of the *selected* $\lambda$ is optimistically biased, because you took a minimum over noisy estimates. A final untouched test set, or nested cross-validation, is still needed to report performance honestly.

> In modern overparameterised regimes ($p > n$), the minimum-norm interpolating solution can generalise well, and test error can *decrease* as $p$ grows past $n$. This is **double descent**. Ridge with $\lambda\to0^+$ converges to exactly that minimum-norm solution, the same one gradient descent from zero finds (DE 102 module 2). The classical U-shaped bias–variance curve is the left half of a larger picture.
`,
read:[
{min:180,t:"Wasserman, All of Statistics, ch. 13 (linear and logistic regression)",u:"https://link.springer.com/book/10.1007/978-0-387-21736-9",req:true},
{min:360,t:"James et al., An Introduction to Statistical Learning, 2nd ed., ch. 3 (linear regression), ch. 5 (resampling) and ch. 6.2 (shrinkage)",u:"https://www.statlearning.com/",req:true,note:"Do the applied labs in Python versions of ISLR (ISLP) if you want extra practice."},
{min:180,t:"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, 2nd ed., sections 3.2–3.4 (free PDF)",u:"https://hastie.su.domains/ElemStatLearn/",req:false,note:"The SVD view of ridge shrinkage is in section 3.4.1."},
{min:180,t:"Hastie, Montanari, Rosset and Tibshirani, Surprises in High-Dimensional Ridgeless Least Squares Interpolation (2019)",u:"https://arxiv.org/abs/1903.08560",req:false,note:"The theory of double descent for linear regression."}],
ex:[
{t:"num",q:md`Fit $y = a + bx$ by least squares to $(1, 2), (2, 4), (3, 5)$. What is the slope $b$?`,a:1.5,tol:1e-9,why:md`$\bar x = 2$, $\bar y = 11/3$, $S_{xy} = (-1)(2 - 11/3) + 0 + (1)(5 - 11/3) = 3$, $S_{xx} = 2$, so $b = 1.5$.`},
{t:"num",q:md`$\sigma^2 = 4$ and $X^\top X = \operatorname{diag}(100, 25)$. What is the standard error of $\hat\beta_2$?`,a:0.4,tol:1e-9,why:md`$\sqrt{\sigma^2[(X^\top X)^{-1}]_{22}} = \sqrt{4/25} = 0.4$.`},
{t:"num",q:md`A regression has residual sum of squares 20 and total sum of squares 80. What is $R^2$?`,a:0.75,tol:1e-9,why:md`$1 - 20/80 = 0.75$.`},
{t:"mc",q:md`What does the Gauss–Markov theorem guarantee?`,o:["Among linear unbiased estimators, OLS has the smallest variance","OLS has the smallest mean squared error of any estimator","OLS is unbiased even when $X$ is rank-deficient","The errors are Gaussian"],a:0,why:md`It's restricted to linear *unbiased* estimators. Biased estimators like ridge can have lower MSE.`},
{t:"mc",q:md`You standardise features using the mean and standard deviation of the *entire* dataset, then run 10-fold cross-validation. What's wrong?`,o:["Information from each validation fold leaked into training via the scaling statistics, so the CV estimate is optimistic","Nothing: scaling is not a learned step","Standardisation should come after model fitting","Cross-validation requires unscaled features"],a:0,why:md`Every data-dependent preprocessing step must be fitted inside the training folds. Use a pipeline.`},
{t:"proof",q:md`Show that the ridge objective $\|y - X\beta\|^2 + \lambda\|\beta\|^2$ with $\lambda > 0$ has the unique minimiser $(X^\top X + \lambda I)^{-1}X^\top y$, even when $X^\top X$ is singular.`,sol:md`The gradient is $-2X^\top(y - X\beta) + 2\lambda\beta$; setting it to zero gives $(X^\top X + \lambda I)\beta = X^\top y$.

$X^\top X$ is positive semidefinite, so its eigenvalues are $\ge0$, and those of $X^\top X + \lambda I$ are $\ge\lambda > 0$. Hence $X^\top X + \lambda I$ is positive definite and invertible, giving the stated solution. The Hessian $2(X^\top X + \lambda I)\succ0$, so the objective is strictly convex and this stationary point is its unique global minimiser. ∎`}
],
lab:{title:"Lab: OLS standard errors and ridge by cross-validation",pkgs:["numpy"],
prompt:md`1. \`ols(X, y)\` returns \`(beta, se)\`: coefficients and their standard errors using $\hat\sigma^2 = \text{RSS}/(n - p)$. Use \`np.linalg.lstsq\` for \`beta\` and \`np.linalg.inv\` for the covariance.
2. \`ridge(X, y, lam)\` returns the ridge coefficients (no intercept handling; the tests centre the data).
3. \`kfold_indices(n, k, rng)\` returns a list of \`k\` disjoint index arrays covering \`range(n)\` after a random shuffle.
4. \`cv_ridge(X, y, lams, k, rng)\` returns \`(best_lam, mean_errors)\`: mean held-out squared error for each \`lam\`, averaged over folds.`,
starter:md`import numpy as np

def ols(X, y):
    pass

def ridge(X, y, lam):
    pass

def kfold_indices(n, k, rng):
    pass

def cv_ridge(X, y, lams, k, rng):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
n, p = 200, 3
X = rng.normal(size=(n, p)); beta = np.array([1.0, -2.0, 0.5])
y = X @ beta + rng.normal(scale=1.0, size=n)
b, se = ols(X, y)
assert np.allclose(b, np.linalg.lstsq(X, y, rcond=None)[0])
cov = np.sum((y - X @ b) ** 2) / (n - p) * np.linalg.inv(X.T @ X)
assert np.allclose(se, np.sqrt(np.diag(cov))), "standard errors"
hits = 0
for s in range(400):
    r = np.random.default_rng(10 + s)
    yy = X @ beta + r.normal(size=n)
    bb, ss = ols(X, yy)
    hits += abs(bb[1] - beta[1]) <= 1.96 * ss[1]
assert 0.92 < hits / 400 < 0.98, f"coefficient CI coverage {hits/400}"
assert np.allclose(ridge(X, y, 0.0), b)
assert np.linalg.norm(ridge(X, y, 100.0)) < np.linalg.norm(b), "ridge must shrink"
folds = kfold_indices(103, 5, rng)
allidx = np.sort(np.concatenate(folds))
assert len(folds) == 5 and np.array_equal(allidx, np.arange(103)), "folds must partition the indices"
n2, p2 = 60, 50
X2 = rng.normal(size=(n2, p2)); b2 = rng.normal(scale=0.3, size=p2)
y2 = X2 @ b2 + rng.normal(scale=2.0, size=n2)
lams = [1e-4, 0.1, 1, 10, 100, 1000]
best, errs = cv_ridge(X2, y2, lams, 5, rng)
assert len(errs) == len(lams)
assert best in (1, 10, 100), f"CV should prefer moderate shrinkage here, picked {best}"
assert errs[0] > min(errs), "near-zero lambda should overfit when p is close to n"
print("all good")
`,
solution:md`import numpy as np

def ols(X, y):
    n, p = X.shape
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    s2 = np.sum((y - X @ b) ** 2) / (n - p)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b, se

def ridge(X, y, lam):
    p = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)

def kfold_indices(n, k, rng):
    return np.array_split(rng.permutation(n), k)

def cv_ridge(X, y, lams, k, rng):
    folds = kfold_indices(len(y), k, rng)
    errs = []
    for lam in lams:
        e = []
        for f in folds:
            tr = np.setdiff1d(np.arange(len(y)), f)
            b = ridge(X[tr], y[tr], lam)
            e.append(np.mean((y[f] - X[f] @ b) ** 2))
        errs.append(np.mean(e))
    return lams[int(np.argmin(errs))], np.array(errs)
`}},
{id:"stat5",title:"Honest evaluation of learning systems",
brief:md`
## The three-way split and what each part is for

- **Training set**: fit the parameters.
- **Validation set** (or cross-validation): choose hyperparameters, architectures and early-stopping points. Every choice made by looking at it leaks information into the model, so its error is optimistically biased for the final system.
- **Test set**: estimate the performance of the *final* chosen system, once. If you look at test results and then go back to change the model, the test set has become a validation set, and you no longer have an unbiased estimate of anything.

Why does looking cause bias? Suppose you evaluate 50 configurations that are all truly equal at 80% accuracy on a 1,000-example validation set. Each measured accuracy has a standard error of about 1.3 points. The *maximum* of 50 such noisy measurements is typically about $2.25$ standard errors above the truth, so roughly 83%. Selecting the best looks like an improvement even when there is nothing to find. This is the **winner's curse**, and it is why the selected model must be re-evaluated on fresh data.

**Adaptive overfitting** at community scale happens when a benchmark's test set is reused for years by thousands of researchers. Recht et al. (2019) built new test sets for CIFAR-10 and ImageNet following the original collection protocols, and found accuracy drops of 3 to 15 percentage points. Reassuringly, the *ranking* of models was largely preserved, and the drop came mostly from the new sets being slightly harder, not from overfitting the old test set. The lesson cuts both ways: benchmarks are more robust than feared, and absolute numbers are less portable than claimed.

## Leakage

**Leakage** is information available during training that would not be available at prediction time. It makes a model look far better than it will be. Kapoor and Narayanan (2023) found leakage errors in hundreds of published papers across 17 fields. The common forms:

- **Preprocessing leakage**: scaling, imputation or feature selection fitted on all the data before splitting (module 4).
- **Duplicate leakage**: duplicates or near-duplicates across splits. This is rampant in web-scraped datasets, and it is the core problem of **LLM benchmark contamination**, where test questions appear in pretraining text.
- **Target leakage**: features that encode the label, such as a "received treatment X" flag when predicting the diagnosis that triggers X.
- **Temporal leakage**: random splits of time-ordered data let the model train on the future.
- **Group leakage**: the same patient, user, speaker or document appearing in both train and test. The model can memorise the individual instead of learning the task.

The fix is always the same: **split by the unit you need to generalise across.** If deployment means new patients next year, then the test set must contain different patients, from later.

:::check A model predicting hospital readmission scores 0.93 AUC with a random split of visits and 0.71 with a split by patient. Which number should you report, and what explains the gap?
0.71. With a random split, the same patients appear on both sides, and the model learns patient-specific patterns (chronic conditions, frequent visitors) that won't transfer to new patients. The gap measures how much the first number was memorisation.
:::

## Comparing two models properly

Both models are evaluated on the **same** test examples, so their errors are correlated: hard examples tend to be hard for both. A paired analysis uses that correlation, and an unpaired one throws it away.

**McNemar's test.** Count the disagreements: $n_{01}$ examples where A is wrong and B is right, and $n_{10}$ where A is right and B is wrong. Examples where both are right or both are wrong carry no information about which model is better. Under the null of equal accuracy, each disagreement is equally likely to go either way, so $n_{01}\sim\text{Binomial}(n_{01} + n_{10}, \tfrac12)$, and the continuity-corrected statistic
$$\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}}$$
is approximately $\chi^2_1$. The exact binomial test is better when there are few disagreements.

:::example Why pairing matters
Two models with accuracies 0.85 and 0.87 on 1,000 examples. Unpaired, the difference has a standard error of about $\sqrt{(0.85\cdot0.15 + 0.87\cdot0.13)/1000} \approx 0.0155$, so a 2-point gap is about 1.3 standard errors: not significant. But suppose they disagree on only 60 examples, splitting 20 and 40. McNemar gives $(20 - 1)^2/60 \approx 6.0$, with $p \approx 0.014$. The difference is concentrated where it can be detected. The same data support opposite conclusions depending on whether you use the pairing.
:::

Beyond a single test, report **variance across random seeds**. In deep learning, retraining with a different seed (initialisation, data order, dropout) can move results by more than the claimed improvement. Several seeds, with means and intervals, are the minimum. If compute allows only one run per method, say so, and temper the claims.

## Distribution shift

The train/test paradigm assumes the test data come from the training distribution. In deployment they rarely do. The standard taxonomy:

- **Covariate shift**: $p(x)$ changes but $p(y\mid x)$ doesn't. Example: a model trained on daytime photos is deployed at night.
- **Label shift**: $p(y)$ changes but $p(x\mid y)$ doesn't. Example: disease prevalence rises during an outbreak.
- **Concept drift**: $p(y\mid x)$ itself changes. Example: what counts as spam evolves, and fraudsters adapt to the detector.

Importance weighting by $w(x) = p_{\text{test}}(x)/p_{\text{train}}(x)$ corrects covariate shift in principle, but it has enormous variance when the distributions differ much: the effective sample size $(\sum w)^2/\sum w^2$ collapses. The honest practice is to evaluate on data that resemble deployment, to break results down by subgroup, and to state plainly which distribution your numbers apply to.

## Calibration

A classifier is **calibrated** if its confidence means what it says: among predictions made with confidence 0.8, about 80% are correct. Formally, $P(\hat y = y\mid \hat p = c) = c$. Modern neural networks are often *overconfident* (Guo et al., 2017), and LLMs fine-tuned with RLHF often lose the calibration their base models had.

**Measure it** with a reliability diagram: bin the predictions by confidence and plot accuracy against mean confidence per bin. The **expected calibration error** (ECE) is the bin-size-weighted average gap $\sum_b\frac{|B_b|}{n}|\text{acc}(B_b) - \text{conf}(B_b)|$. Its value depends on the binning, so report the bin count.

**Fix it cheaply** with **temperature scaling**: divide all logits by a single scalar $T > 0$ fitted to minimise validation NLL. $T > 1$ softens overconfident predictions. Because dividing by $T$ preserves the order of the logits, the predicted class never changes, so accuracy is untouched. Only the confidence moves. It's one parameter, so it can't overfit the validation set in any meaningful way, and it usually removes most of the miscalibration.

:::pitfall Calibration is not accuracy, and accuracy is not calibration
A model that always predicts the base rate (say 0.7 for the majority class) on every input is perfectly calibrated and useless. A highly accurate model can be badly overconfident. Report both, and add a **proper scoring rule** such as log loss or the Brier score, which rewards calibration and sharpness together.
:::
`,
read:[
{min:90,t:"Recht, Roelofs, Schmidt and Shankar, Do ImageNet Classifiers Generalize to ImageNet? (ICML 2019)",u:"https://arxiv.org/abs/1902.10811",req:true,note:"Read sections 1–4. A model of careful empirical methodology."},
{min:75,t:"Kapoor and Narayanan, Leakage and the Reproducibility Crisis in Machine-Learning-Based Science, Patterns 4(9), 2023",u:"https://arxiv.org/abs/2207.07048",req:true,note:"A taxonomy of eight types of leakage found across 17 scientific fields."},
{min:90,t:"Thomas Dietterich, Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms, Neural Computation 10(7), 1998",u:"https://direct.mit.edu/neco/article/10/7/1895/6224/Approximate-Statistical-Tests-for-Comparing",req:false,note:"Why McNemar and the 5×2 cross-validated t-test, and why the naive t-test over CV folds is wrong."},
{min:60,t:"Guo, Pleiss, Sun and Weinberger, On Calibration of Modern Neural Networks (ICML 2017)",u:"https://arxiv.org/abs/1706.04599",req:false}],
ex:[
{t:"mc",q:md`A team tunes hyperparameters by repeatedly checking accuracy on the test set, then reports the final test accuracy. The reported number is most likely:`,o:["Optimistically biased, because the test set was used for model selection","Unbiased, since the test data were never used for training","Pessimistically biased","Unaffected as long as the test set is large"],a:0,why:md`Selection on the test set turns it into a validation set. A large test set reduces but does not remove the bias.`},
{t:"num",q:md`Model A and model B are evaluated on the same 500 examples. A is right and B wrong on 30 examples; B is right and A wrong on 40. Compute McNemar's statistic with continuity correction. (4 decimal places)`,a:81/70,tol:1e-4,why:md`$(|30 - 40| - 1)^2/(30 + 40) = 81/70\approx1.1571$, well below the 3.84 critical value of $\chi^2_1$ at 5%. Not significant.`},
{t:"mc",q:md`You're predicting hospital readmission and each patient has several visits in the data. How should you split train and test?`,o:["By patient, so no patient appears in both sets","Randomly by visit","By visit date only","It doesn't matter if the test set is large"],a:0,why:md`Random visit-level splits let the model memorise patient-specific patterns and overstate performance on new patients.`},
{t:"multi",q:md`Which of these are forms of distribution shift? Select all that apply.`,o:[md`$p(x)$ changes while $p(y\mid x)$ stays fixed`,md`$p(y)$ changes while $p(x\mid y)$ stays fixed`,md`$p(y\mid x)$ changes over time`,"The test set is larger than the training set"],a:[0,1,2],why:md`Covariate shift, label shift and concept drift. Dataset size isn't a shift.`},
{t:"mc",q:md`A model predicts with confidence above 0.95 on 1,000 test examples and is right on 820 of them. This suggests the model is:`,o:["Overconfident (poorly calibrated) in that confidence range","Well calibrated","Underconfident","Overfitting the test set"],a:0,why:md`Calibrated predictions at confidence 0.95 or more would be right at least about 95% of the time. Temperature scaling on validation data is the standard first fix.`},
{t:"proof",q:md`Explain, with a short argument, why a paired comparison of two classifiers on the same test set has lower variance than comparing their accuracies as if they came from independent samples. Use $\operatorname{Var}(\hat a_B - \hat a_A) = \operatorname{Var}(\hat a_A) + \operatorname{Var}(\hat a_B) - 2\operatorname{Cov}(\hat a_A, \hat a_B)$.`,sol:md`Let $A_i, B_i\in\{0,1\}$ indicate correctness on example $i$, so $\hat a_A = \frac1n\sum A_i$ and $\hat a_B = \frac1n\sum B_i$. Treating the test examples as i.i.d. draws, $\operatorname{Cov}(\hat a_A,\hat a_B) = \frac1n\operatorname{Cov}(A_i, B_i)$.

Two reasonable classifiers tend to find the same examples easy or hard, so $\operatorname{Cov}(A_i, B_i) > 0$. The covariance term is therefore subtracted, and the variance of the difference is smaller than $\operatorname{Var}(\hat a_A) + \operatorname{Var}(\hat a_B)$, which is what an unpaired analysis uses. Pairing removes the example-difficulty component of the noise that both models share, so the same data give a tighter interval and a more powerful test. ∎`}
],
lab:{title:"Lab: calibration and temperature scaling",pkgs:["numpy"],
prompt:md`You're given validation logits and labels from an overconfident classifier.

1. \`softmax(Z)\` (rows), and \`nll(Z, y)\`: the mean negative log-likelihood.
2. \`ece(probs, y, bins=15)\`: expected calibration error. Bin examples by their top-class confidence into \`bins\` equal-width bins on $[0, 1]$; ECE $= \sum_b\frac{|B_b|}{n}\,|\text{acc}(B_b) - \text{conf}(B_b)|$.
3. \`fit_temperature(Z, y)\`: the temperature $T > 0$ minimising \`nll(Z / T, y)\`. A grid search over \`np.exp(np.linspace(-3, 3, 601))\` is fine.

Temperature scaling never changes which class is predicted. Why?`,
starter:md`import numpy as np

def softmax(Z):
    pass

def nll(Z, y):
    pass

def ece(probs, y, bins=15):
    pass

def fit_temperature(Z, y):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
n, k = 5000, 10
L = rng.normal(size=(n, k)) * 1.5          # a calibrated model's logits
Pt = np.exp(L - L.max(1, keepdims=True)); Pt /= Pt.sum(1, keepdims=True)
y = (Pt.cumsum(1) > rng.random((n, 1))).argmax(1)   # labels drawn from those probabilities
Z = 3.0 * L                                   # the deployed model is 3x overconfident
P = softmax(Z)
assert P is not None and np.allclose(P.sum(1), 1)
assert abs(nll(Z, y) - (-np.log(P[np.arange(n), y]).mean())) < 1e-10
before = ece(P, y)
T = fit_temperature(Z, y)
after = ece(softmax(Z / T), y)
assert 2.0 < T < 4.5, f"fitted temperature {T:.2f} should undo the 3x overconfidence"
assert before > 0.1 and after < 0.03, f"ECE before {before:.3f}, after {after:.3f}"
assert (softmax(Z / T).argmax(1) == P.argmax(1)).all(), "temperature scaling must not change predictions"
perfect = np.eye(k)[y]
assert ece(perfect, y) < 1e-12
print(f"T = {T:.2f}; ECE {before:.3f} -> {after:.3f}")
print("all good")
`,
solution:md`import numpy as np

def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

def nll(Z, y):
    Z = Z - Z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(Z).sum(axis=1))
    return float(np.mean(lse - Z[np.arange(len(y)), y]))

def ece(probs, y, bins=15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = pred == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)

def fit_temperature(Z, y):
    grid = np.exp(np.linspace(-3, 3, 601))
    losses = [nll(Z / t, y) for t in grid]
    return float(grid[int(np.argmin(losses))])
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`$X_1,\ldots,X_n\sim\text{Poisson}(\lambda)$ with $\sum x_i = 36$ and $n = 12$. What is the MLE of $\lambda$?`,a:3,tol:1e-9,why:md`$\hat\lambda = \bar x = 3$.`},
{t:"num",q:md`For the same Poisson model, the Fisher information per observation is $1/\lambda$. What is the asymptotic standard error of $\hat\lambda$? (4 decimal places)`,a:0.5,tol:1e-4,why:md`$\sqrt{\hat\lambda/n} = \sqrt{3/12} = 0.5$.`},
{t:"mc",q:md`Which of these is **not** a valid reason a 95% bootstrap percentile interval might undercover?`,o:["The number of bootstrap replicates $B$ is very large","The sample size is small","The data are dependent but were resampled as if independent","The statistic depends on extreme order statistics"],a:0,why:md`Large $B$ only reduces Monte Carlo noise in the interval endpoints.`},
{t:"num",q:md`A researcher tests 100 hyperparameter settings against a baseline, each at $\alpha = 0.05$, and none truly helps. How many "significant" improvements should they expect by chance?`,a:5,tol:1e-9,why:md`$100\times0.05 = 5$.`},
{t:"multi",q:md`Which practices reduce the risk of overstating a model's performance? Select all that apply.`,o:["Splitting by user or document rather than by row when rows are grouped","Fitting preprocessing inside each cross-validation fold","Reporting the best of many random seeds","Deduplicating near-identical examples across train and test"],a:[0,1,3],why:md`Reporting the best seed is selection on noise; report the mean and spread over seeds.`},
{t:"num",q:md`OLS with $n = 50$ observations and $p = 5$ coefficients leaves a residual sum of squares of 90. What is $\hat\sigma^2$?`,a:2,tol:1e-9,why:md`$\text{RSS}/(n - p) = 90/45 = 2$.`},
{t:"mc",q:md`In the SVD basis of $X$, ridge regression multiplies the OLS component along singular direction $j$ by:`,o:[md`$\frac{d_j^2}{d_j^2 + \lambda}$`,md`$\frac{\lambda}{d_j^2 + \lambda}$`,md`$\frac{d_j}{\lambda}$`,md`$e^{-\lambda d_j}$`],a:0,why:md`Directions with small singular values $d_j$ are shrunk the most, which is exactly where OLS has the highest variance.`},
{t:"proof",q:md`Show that the MLE of the Bernoulli parameter $p$ from $n$ observations with $k$ successes is $\hat p = k/n$, and compute the Fisher information of a single observation.`,sol:md`$\ell(p) = k\log p + (n - k)\log(1 - p)$. Then $\ell'(p) = \frac kp - \frac{n-k}{1-p} = 0$ gives $k(1 - p) = (n - k)p$, so $\hat p = k/n$. Also $\ell''(p) = -\frac{k}{p^2} - \frac{n-k}{(1-p)^2} < 0$, so this is a maximum (for $0 < k < n$).

For one observation $X$, $\log p(X) = X\log p + (1 - X)\log(1 - p)$, with second derivative $-\frac{X}{p^2} - \frac{1-X}{(1-p)^2}$. Taking $-\mathbb E$ with $\mathbb EX = p$:
$$I(p) = \frac{p}{p^2} + \frac{1-p}{(1-p)^2} = \frac1p + \frac{1}{1-p} = \frac{1}{p(1-p)}.$$
∎`}
]},
project:{hours:14,title:"A benchmark study you would defend in review",
brief:md`Compare at least four classifiers on a real tabular dataset with the methodological care of a good paper, and write it up so that someone could reproduce every number.

**Data.** A dataset from the [UCI repository](https://archive.ics.uci.edu/) or [OpenML](https://www.openml.org/) with at least 5,000 rows, ideally one with a natural grouping or time structure (for example a credit, clinical or sensor dataset).

**Requirements**

1. Decide and justify the split unit (row, group or time). Hold out a test set and do not touch it until the final evaluation.
2. Build every model (for example logistic regression, a random forest, gradient boosting, and a small neural network) inside a single pipeline so that all preprocessing is fitted within folds. Tune hyperparameters with nested or ordinary cross-validation on the training portion only.
3. Report test accuracy and a second metric that suits the problem (AUC, F1, or a cost-weighted metric), each with a bootstrap 95% confidence interval.
4. Compare the best model with every other model using McNemar's test or a paired bootstrap, and correct for multiple comparisons with Holm or Benjamini–Hochberg.
5. Measure calibration (reliability diagram and ECE) and apply temperature or Platt scaling fitted on validation data.
6. Repeat the whole pipeline over five random seeds and report the spread.
7. Run one deliberate leakage experiment (for example, scaling before splitting, or a random split of grouped data) and quantify how much it inflates the results.

**Write-up (three to four pages)** in the style of a paper's experimental section: setup, results table with intervals, significance analysis, calibration, the leakage experiment, and a limitations paragraph that states which deployment conditions your numbers do and do not cover.`,
rubric:["Split unit justified and the test set used exactly once","All preprocessing inside cross-validation folds via a pipeline","Every metric reported with a bootstrap confidence interval","Paired significance tests with a multiple-comparisons correction","Calibration measured and corrected","Seed variance reported and a leakage experiment quantified","Write-up includes a limitations section about distribution shift"]}
});
