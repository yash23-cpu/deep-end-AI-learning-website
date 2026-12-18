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
