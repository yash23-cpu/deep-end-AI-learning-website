## Search is most of the work

Hyperparameters, such as the learning rate, its schedule, weight decay, batch size and warm-up, often matter as much as the architecture. The Google tuning playbook estimates that a large share of practitioners' compute goes into finding them. Doing this well is a research skill in its own right: careless search wastes resources, and unequal search produces false conclusions, as the next module shows.

## Random beats grid

Bergstra and Bengio (2012) made a simple observation. In most problems only a few hyperparameters matter much, but you do not know in advance which. A grid of $9$ points over two hyperparameters tries only three values of each. If only one matters, you have spent nine trials to learn about three values. Nine random points try nine distinct values of each. More generally, the probability that at least one of $n$ random trials lands in the best fraction $q$ of the space is $1 - (1 - q)^n$, independent of the dimension: 60 random trials find the top 5% with 95% probability. Grid search's cost grows exponentially with dimension, a form of the **curse of dimensionality**. Quasi-random sequences, such as Sobol points, spread trials more evenly still and are what the tuning playbook recommends for exploration.

Search on the right scale. Learning rates and weight decays vary over orders of magnitude and should be searched on a log scale; a uniform search over $[10^{-5}, 10^{-1}]$ spends 90% of its trials above $10^{-2}$.

## Stopping bad runs early

Most configurations are clearly bad long before training ends. **Successive halving** exploits this: start many configurations on a small budget, keep the best $1/\eta$ of them, multiply the budget by $\eta$, and repeat. With 81 configurations and $\eta = 3$, five rounds each cost the same as one full run, so the whole search costs five full runs instead of 81. The risk is that early rankings mislead, for example when a high learning rate looks bad early but wins late. **Hyperband** (Li et al., 2017) hedges by running successive halving with several trade-offs between the number of configurations and the starting budget. The idea is the same as the **multi-armed bandit** problem in statistics: allocate trials adaptively to the options that look promising.

## Bayesian optimisation

When each evaluation is expensive, it pays to think hard about where to evaluate next. **Bayesian optimisation** fits a surrogate model, usually a Gaussian process, to the results so far, and chooses the next point by maximising an **acquisition function** that balances a good predicted value against uncertainty. **Expected improvement** is the expected amount by which the new point beats the best so far, under the surrogate's posterior; the proof in this module derives its closed form,
$$\mathrm{EI}(x) = (f^* - \mu(x))\Phi(z) + \sigma(x)\varphi(z),\qquad z = \frac{f^* - \mu(x)}{\sigma(x)}.$$
Snoek, Larochelle and Adams (2012) showed that this approach could tune neural networks better than human experts. The method originated in geostatistics, where **kriging**, the Gaussian-process interpolation that mining engineers used to estimate ore grades between boreholes, is the same mathematics.

:::example When not to use Bayesian optimisation
Gaussian processes scale cubically with the number of observations and work best in up to about twenty dimensions. With cheap evaluations, many parallel workers or many hyperparameters, random or quasi-random search with early stopping is usually better. Bayesian optimisation shines when each evaluation takes hours and there are a handful of knobs.
:::

## Transfer across scale

For large models you cannot tune at full size. Under standard parameterisations, the optimal learning rate drifts as width grows. Yang et al. (2022) showed that under the **maximal update parameterisation** (μP) it stays approximately fixed, so hyperparameters tuned on a small proxy model transfer zero-shot to a much larger one. Combined with scaling laws from DE 503, this is how frontier labs choose hyperparameters for runs they can afford only once.

:::pitfall Tuning on the test set by another name
Every look at a held-out score that influences a decision turns it into a validation score. Running Bayesian optimisation against the test set, or re-running a search until the test result looks good, contaminates it as surely as training on it.
:::

## The lab

You will implement successive halving and check its budget, a Gaussian-process posterior with Cholesky factorisation, expected improvement checked against Monte Carlo, and a Bayesian optimisation loop that beats random search on a multimodal function at equal budget.
