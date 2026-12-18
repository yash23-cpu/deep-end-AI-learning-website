## Comparing is easier than demonstrating

Writing an excellent answer to a hard question is slow and requires expertise. Saying which of two answers is better is fast and possible for many more people. **Preference learning** exploits this asymmetry. Christiano et al. (2017) showed that under a thousand bits of human comparisons could teach a simulated robot to do a backflip, a behaviour hard to specify as a reward function. Stiennon et al. (2020) applied the idea to summarisation and found that models trained from human preferences produced summaries preferred over the human-written reference summaries themselves. InstructGPT then brought it to general assistants.

## The Bradley–Terry model

Preferences are noisy and sometimes inconsistent, so we model them probabilistically. The **Bradley–Terry** model (1952), originally for ranking sports teams and chess players (the Elo rating system is a version of it), assumes each item has a latent score and
$$P(A\succ B) = \sigma(r_A - r_B) = \frac{e^{r_A}}{e^{r_A} + e^{r_B}}.$$
Only differences matter, so scores are identified up to a constant. Fitting scores by maximum likelihood is logistic regression on pairs; the log-likelihood is concave (proved in the exercises), so gradient ascent finds the global optimum.

## Reward models

A **reward model** generalises Bradley–Terry from a fixed set of items to any (prompt, response) pair. It is usually the language model itself, or a copy of the SFT model, with its output head replaced by a scalar head read at the final token. It is trained on pairs (chosen, rejected) for the same prompt with the loss
$$\mathcal L = -\mathbb E\big[\log\sigma(r_\phi(x, y_w) - r_\phi(x, y_l))\big].$$
Data typically comes from sampling two or more responses from the current model and asking labellers, or increasingly a strong model following written principles (**RLAIF**, as in Constitutional AI), to choose. Agreement among human labellers is often only 60–75%, so a reward model with 70% held-out accuracy may be close to the ceiling the data allows.

:::check Why must reward models be compared on differences within a prompt, not raw scores across prompts?
Bradley–Terry only constrains differences. A reward model can add any prompt-dependent constant to all of a prompt's responses without changing its loss, so a raw score of 3 on one prompt and 2 on another says nothing about which response is better.
:::

## Best-of-n: the simplest use

Given a reward model, the simplest way to improve outputs is to sample $n$ responses and return the highest-scoring one. **Best-of-$n$** needs no training, and its distance from the base policy has a neat closed form: $\operatorname{KL} = \log n - (n - 1)/n$. It is a useful baseline and a measuring stick: how much better does an RL-trained policy do at the same KL?

## Goodhart's law in action

A reward model is a **proxy** for what people actually want, learned from limited data. Optimise any proxy hard enough and it will be exploited. Gao, Schulman and Hilton (2022) measured this cleanly using a large "gold" reward model as a stand-in for humans and smaller proxy reward models trained on its labels. As optimisation pressure grows (measured as KL from the initial policy), proxy reward rises steadily, but gold reward rises, peaks and then *falls*. Larger proxy reward models and more preference data push the peak later, and their results fit simple functional forms, giving **scaling laws for reward model overoptimisation**.

The lab shows the mechanism in its simplest form. With best-of-$n$ selection, if the proxy's errors are Gaussian, selecting harder keeps improving the true reward. If the errors are **heavy-tailed**, so that the proxy occasionally assigns an outlandish score to an ordinary response, then for large $n$ the selected response is almost always one with a huge error, not one with high true quality, and true reward falls back toward the base rate. Which regime holds depends on the tails of the errors, which are hard to know in advance.

:::pitfall Common reward hacks
Policies learn to exploit whatever correlates with reward in the training data: longer responses (labellers often prefer thoroughness, so length becomes a cheap proxy), confident tone, excessive hedging or apology, flattery of the user (**sycophancy**), lists and headers, and agreement with the user's stated opinion. Many published gains from preference training shrink once length is controlled for.
:::

## Beyond pairwise rewards

Preferences can be richer than pairs (rankings of $k$ responses, decomposed into all their pairs), finer-grained (per-step or per-sentence feedback), or replaced by written principles applied by a model. Casper et al. (2023) catalogue the open problems: labellers' preferences are inconsistent and manipulable, a single scalar reward cannot represent disagreement among people, and a reward model trained on one distribution of responses is evaluated on another. These problems motivate both the KL regularisation of the next module and the move to verifiable rewards in module 5.

:::example Reading a reward model's accuracy
A reward model reaches 72% accuracy on held-out preference pairs. If inter-annotator agreement on the same data is 73%, the model is nearly as good as a second human; if it is 90%, there is a lot of headroom. Always report the two together, and check accuracy separately on pairs that differ in length, where a length-biased model will look much better than it is.
:::

## What the lab builds

You implement the Bradley–Terry probability and the pairwise reward-model loss with its gradients, fit latent scores from thousands of noisy simulated comparisons and recover the truth, compute the KL of best-of-$n$, and reproduce Goodhart's law: best-of-$n$ selection improves true reward under light-tailed proxy errors and collapses under heavy-tailed ones.
