## Monte Carlo inference

When exact inference is too expensive, estimate the answer by **sampling**. If you can draw samples $x^{(1)}, \ldots, x^{(N)}$ from a distribution $p$, then for any function $f$,
$$\mathbb E_p[f(X)]\approx\frac1N\sum_{i=1}^Nf(x^{(i)}),$$
with standard error $\sigma_f/\sqrt N$ by the central limit theorem, *whatever the dimension*. That dimension-free rate is why Monte Carlo methods dominate high-dimensional integration, from Bayesian statistics to physics to the sampling step of every generative model. The difficulty is getting samples from the right distribution, and in particular from a posterior conditioned on evidence.

## Sampling from a Bayesian network

**Prior (ancestral) sampling** draws each variable in topological order from its CPT, given the values already drawn for its parents. Each run produces an exact sample from the joint distribution. To estimate a *posterior* $P(X\mid\mathbf e)$ there are three classic approaches.

**Rejection sampling.** Draw prior samples and discard those inconsistent with the evidence. The kept samples are exact draws from the posterior, but the fraction kept is $P(\mathbf e)$, which shrinks exponentially with the amount of evidence. With evidence of probability $10^{-6}$, you discard a million samples per useful one.

**Likelihood weighting.** Fix the evidence variables at their observed values instead of sampling them, sample the rest in topological order, and give each sample a **weight** equal to the product of the probabilities of the evidence values given their parents:
$$w = \prod_{i: X_i\in\mathbf E}P(e_i\mid\text{parents}(X_i)).$$
The weighted average of $[X = x]$ is a consistent estimate of $P(x\mid\mathbf e)$. It is an instance of **importance sampling**: samples come from a proposal $q$ (here, the network with evidence clamped), and weights $p/q$ correct for the mismatch.

:::example Likelihood weighting in the sprinkler network
In AIMA's sprinkler network (Cloudy causes Sprinkler and Rain, which both cause WetGrass), estimate $P(\text{Rain}\mid\text{Sprinkler}, \text{WetGrass})$. A sample draws Cloudy, say true, then sets Sprinkler to true and multiplies the weight by $P(s\mid c) = 0.1$, draws Rain, say true, then sets WetGrass to true and multiplies by $P(w\mid s, r) = 0.99$, for a total weight of $0.099$. Averaging many such weighted samples converges to the exact answer, about $0.320$. Rejection sampling on the same query keeps only the 28% of samples where the sprinkler is on and the grass is wet.
:::

:::pitfall Weights can degenerate
Likelihood weighting samples non-evidence variables *before* seeing the evidence that depends on them. If evidence sits at the leaves and is unlikely under most of the samples, a few samples carry almost all the weight and the estimate has enormous variance. The **effective sample size**, $(\sum_iw_i)^2/\sum_iw_i^2$, tells you how many samples you really have. Importance sampling in high dimensions almost always degenerates this way unless the proposal is very close to the target, which is the motivation for Markov chain methods.
:::

## Markov chain Monte Carlo

**Markov chain Monte Carlo** (MCMC) constructs a Markov chain whose **stationary distribution** is the target posterior $\pi$, then runs it. After a **burn-in** period the states are (dependent) samples from $\pi$. The standard sufficient condition is **detailed balance**:
$$\pi(x)T(x\to x') = \pi(x')T(x'\to x)\quad\text{for all }x, x'.$$
Summing both sides over $x$ shows $\sum_x\pi(x)T(x\to x') = \pi(x')$: $\pi$ is stationary. If the chain is also irreducible and aperiodic, it converges to $\pi$ from any starting state (DE 104's Markov chain module).

**Gibbs sampling** resamples one variable at a time from its conditional distribution given all the others. In a Bayesian network that conditional depends only on the variable's **Markov blanket** (module 1):
$$P(x_i\mid\text{everything else})\propto P\big(x_i\mid\text{parents}(X_i)\big)\prod_{Y_j\in\text{children}(X_i)}P\big(y_j\mid\text{parents}(Y_j)\big).$$
Each update is cheap and local, and Gibbs sampling satisfies detailed balance for each update. Evidence variables are simply never resampled.

**Metropolis–Hastings** (Metropolis et al., 1953; Hastings, 1970) needs only the target's density up to a constant. From state $x$, propose $x'\sim q(x'\mid x)$ and accept it with probability
$$A = \min\Big(1, \frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)}\Big),$$
otherwise stay at $x$. The normalising constant cancels in the ratio, which is why MCMC works for posteriors whose normaliser $P(\mathbf e)$ is unknown. For a symmetric proposal such as a Gaussian random walk, $A = \min(1, \pi(x')/\pi(x))$.

:::check A random-walk Metropolis sampler accepts 99% of its proposals. Is that good?
Usually not. A very high acceptance rate means the steps are tiny, so the chain moves slowly and successive samples are highly correlated. A very low rate means it rarely moves at all. For random-walk proposals in many dimensions, theory suggests aiming for about 23% acceptance (Roberts, Gelman and Gilks, 1997); in one dimension, around 44%.
:::

## Diagnosing MCMC

MCMC gives no warning when it hasn't converged. The standard practice is to run **several chains** from dispersed starting points and compare them (the Gelman–Rubin $\hat R$ statistic should be close to 1), to look at trace plots, and to compute the **effective sample size** accounting for autocorrelation. Multimodal targets are the classic failure: a chain can sit in one mode indefinitely while looking perfectly converged.

Modern samplers make better proposals using gradients of $\log\pi$. **Hamiltonian Monte Carlo** simulates a physical system to propose distant states that are still likely to be accepted, and its adaptive version, NUTS (Hoffman and Gelman, 2014), is the default engine of the probabilistic programming languages Stan and PyMC. **Langevin dynamics**, a gradient step plus noise, connects MCMC to the score-based diffusion models of the Abyssal zone, which generate images by running a learned Langevin-like process.

## In the lab

You will implement prior sampling, rejection sampling, likelihood weighting and Gibbs sampling for Bayesian networks, and check all three posterior estimates against the exact answer on the sprinkler network. Then you will write a random-walk Metropolis–Hastings sampler and verify it on a Gaussian target, including how the step size controls the acceptance rate.
