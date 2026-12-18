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
