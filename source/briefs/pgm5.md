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
