## Bounding a distribution over networks

PAC-Bayes changes the object being bounded. Instead of a single hypothesis, it bounds the expected error of a **randomised predictor**: draw $h$ from a posterior distribution $Q$, then predict with it. The price of a data-dependent $Q$ is measured against a **prior** $P$, fixed before the training data are seen. The basic theorem (McAllester, 1999; the version here is due to Maurer and Seeger) states that with probability at least $1 - \delta$, simultaneously for every $Q$,
$$\mathrm{kl}\big(\hat L(Q)\,\Vert\,L(Q)\big)\le\frac{\mathrm{KL}(Q\Vert P) + \ln(2\sqrt n/\delta)}{n},$$
where $\mathrm{kl}(q\Vert p)$ is the KL divergence between Bernoulli distributions with means $q$ and $p$. Inverting the kl gives an upper bound on $L(Q)$. Pinsker's inequality, $\mathrm{kl}(q\Vert p)\ge2(q - p)^2$, gives the weaker but more readable form $L(Q)\le\hat L(Q) + \sqrt{(\mathrm{KL} + \ln(2\sqrt n/\delta))/(2n)}$.

The KL term replaces a capacity measure. It is small when the posterior stays close to the prior, so the bound rewards networks that end up near where they started, measured in units of the noise the posterior adds. For Gaussians with equal variance $s^2$, $\mathrm{KL} = \lVert w - w_0\rVert^2/(2s^2)$: the number of parameters does not appear, only how far training moved the weights relative to how much they can be perturbed. **Flat minima**, where large perturbations leave the loss unchanged, allow a large $s$ and hence a small KL. Hochreiter and Schmidhuber argued in 1997 that flat minima generalise; PAC-Bayes turns the intuition into a theorem.

## Where the bound comes from

The proof is short. The Donsker–Varadhan inequality, proved in this module, says $E_Q[f]\le\mathrm{KL}(Q\Vert P) + \ln E_P[e^f]$ for any $f$. Take $f(h) = n\,\mathrm{kl}(\hat L(h)\Vert L(h))$. Because $P$ does not depend on the sample, one can bound $E_S E_P[e^f]\le2\sqrt n$ by a direct computation, and Markov's inequality makes $E_P[e^f]\le2\sqrt n/\delta$ with probability $1 - \delta$. Joint convexity of kl moves the expectation inside. The inequality holds for all $Q$ at once, so $Q$ may be chosen after looking at the data, for example by optimising the bound itself.

The same structure appears in statistical physics as the **Gibbs variational principle**: the free energy $-\ln E_P[e^f]$ is the minimum over distributions $Q$ of $\mathrm{KL}(Q\Vert P) - E_Q[f]$, attained by the Gibbs distribution $Q\propto Pe^f$. PAC-Bayes posteriors that minimise the linearised bound are exactly such Gibbs distributions, and the inverse temperature plays the role of the sample size.

## Making it non-vacuous

Dziugaite and Roy (2017) applied this to a multilayer perceptron trained on binary MNIST with hundreds of thousands of parameters. They centred the prior at the random initialisation, used a diagonal Gaussian posterior around the trained weights, and minimised the bound directly by stochastic gradient descent over the posterior means and variances, with a union bound over a grid of prior variances. The result was bounds of 16 to 22% on the error of the stochastic network, depending on the architecture, where every previous bound for such networks exceeded 100%. Repeated on random labels, the bound became vacuous, as it should.

Later work tightened this. Lotfi et al. (2022) combined PAC-Bayes with compression: a network that can be quantised and encoded in few bits has a small description length, and the **Occam bound** $(\ln|H| + \ln(1/\delta))/n$ with $\ln|H|$ measured in nats of code length gives non-vacuous bounds on ImageNet. In 2023 the same group produced the first non-vacuous bounds for large language models.

:::check A colleague says that a PAC-Bayes bound of 12% proves their trained network has at most 12% error. What is missing?
The bound is on the stochastic network: each prediction uses freshly perturbed weights. To conclude anything about the deterministic network at the posterior mean needs a further argument, such as a margin condition showing that small perturbations rarely change its predictions. Also, the prior must not have used the training data, and any grid of priors or hyperparameters searched must be paid for in a union bound.
:::

## Data-dependent priors and the limits of the approach

The prior can depend on the data distribution, just not on the sample. A common trick is to split the data: learn the prior from one part and evaluate the bound on the other. This can tighten bounds enormously, though the bound then applies only to the remaining data. Jiang et al.'s large study found PAC-Bayes and sharpness-based measures among the few that predict generalisation across hyperparameter changes, which is evidence that they capture something real.

:::pitfall Union bounds are not optional
Every quantity chosen by looking at the data, such as the prior scale, must be covered by a union bound, paying $\ln k$ for $k$ candidates. Searching many priors and reporting the best without the correction gives a bound that does not hold.
:::

## The lab

You will implement the binary kl and its inverse by bisection, the kl and McAllester bounds, the Gaussian KL and the Occam bound, and then compute a bound for a 50-parameter logistic regression classifier by searching over posterior scales with a proper union bound. It will come out below 30%.
