## What caused the gain?

A typical paper proposes a method with several parts and shows that it beats a baseline. The reader then wants to know which parts matter. The standard answer is an **ablation study**: remove each component in turn and measure the drop. The word comes from neuroscience and surgery, where removing a piece of tissue and observing the deficit was for a century the main way to learn what brain regions do, and it inherits the same weakness: when parts interact, removing one tells you about its role in the presence of the others, not its contribution in general.

## When ablations mislead

Suppose two components help only together, say a new normalisation that matters only with a larger learning rate, each worth nothing alone and 4 points together, and a third adds 1 point independently. Removing either of the first two loses 4 points, so leave-one-out ablations credit each with 4, a total of 9 for a gain of 5. Adding each to the baseline alone shows 0, 0 and 1, a total of 1. Neither method attributes the gain coherently, because the gain is not a sum of separate contributions.

## The Shapley value

Cooperative game theory faced exactly this problem: how to divide the payoff of a coalition among players whose contributions interact. Shapley's answer (1953) averages each player's marginal contribution over every order in which the coalition could be assembled:
$$\phi_i = \sum_{S\subseteq N\setminus\{i\}}\frac{|S|!\,(n - |S| - 1)!}{n!}\big(v(S\cup\{i\}) - v(S)\big).$$
It is the unique attribution satisfying four axioms: the shares add up to the total gain (**efficiency**, the proof in this module), symmetric players receive equal shares, a player that never contributes receives nothing, and attributions for a sum of games add. In the example above, Shapley gives 2, 2 and 1. Leave-one-out and add-one-in are the marginal contributions in orderings where a component comes last or first; Shapley averages over all positions.

Exact Shapley values need the value of every subset, $2^n$ trainings for $n$ components, which is affordable for a handful of components and cheap models. Sampling orderings gives unbiased estimates for more. The same idea underlies SHAP for explaining individual predictions (Lundberg and Lee) and Data Shapley for valuing training examples (Ghorbani and Zou), though in both cases what the "value function" means needs care.

## Factorial designs

Agricultural statistics solved a related problem in the 1920s. Fisher, at the Rothamsted experimental station, realised that varying one factor at a time, such as fertiliser, then seed variety, then irrigation, is both wasteful and blind to interactions. In a **two-level factorial design**, every combination of factors at a low and a high level is run, $2^k$ runs for $k$ factors. Each main effect is the difference between the average response at the high and low levels of that factor, and *every* run contributes to *every* effect, so the standard error of an effect is $2\sigma/\sqrt N$ with $N$ total runs. Interactions are estimated in the same way, from the product of the factors' levels. When $2^k$ is too many, **fractional factorial** designs run a carefully chosen subset, deliberately confounding high-order interactions that are assumed negligible.

For ML ablations this means: when components may interact, run the full grid of on/off combinations with replicates, estimate main effects and interactions with standard errors, and report both. Three components need eight configurations, often fewer total runs than three separate one-at-a-time studies with adequate seeds.

:::check A paper ablates five components one at a time with three seeds each and reports that component C contributes 0.2 points, within noise. What can you conclude?
Little. C may matter only in combination with another component, which a one-at-a-time study cannot detect, and three seeds give little power to detect a small effect anyway. A $2^5$ factorial with a couple of replicates would estimate C's main effect from all 64 runs and reveal interactions.
:::

## Baselines deserve the same care

Melis, Dyer and Blunsom (2018) re-tuned standard LSTM language models with large-scale automatic search and found that they beat several more recent architectures that had been reported as improvements. Narang et al. (2021) tested dozens of proposed transformer modifications in a common codebase and found that most did not transfer. Part of every claimed gain is the extra attention given to the new method. A fair ablation includes a baseline tuned with the same budget.

:::pitfall Retrain, don't just remove
Removing a component from a trained model measures how much the trained model has come to depend on it, not how much it helped training. Dropping a layer from a trained network can be catastrophic even if a network trained without it would be just as good. Decide which question you are asking.
:::

## The lab

You will compute exact Shapley values and compare them with leave-one-out and add-one-in attributions on additive and complementary systems, and run a replicated $2^3$ factorial experiment that recovers planted main effects and an interaction within their standard errors.
