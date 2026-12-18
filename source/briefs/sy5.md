## Why scaling laws matter to an engineer

A frontier training run costs tens or hundreds of millions of dollars and can be done only once. You cannot tune it by trial and error. **Scaling laws**, the empirical regularity that loss falls as a smooth power law in parameters, data and compute over many orders of magnitude, let you run the trial and error on models a thousand times smaller and extrapolate. Hestness et al. (2017) observed power laws across translation, language modelling, image classification and speech; Kaplan et al. (2020) fitted them carefully for transformers. In this module the laws are not a scientific curiosity but a planning tool: how big should the model be, how many tokens should it see, and what loss will it reach?

## The compute-optimal frontier

For a fixed budget of $C\approx6ND$ FLOPs (module 1), a bigger model sees fewer tokens. Kaplan et al. concluded that model size should grow much faster than data, $N\propto C^{0.73}$, and the models of 2020–2021 followed: GPT-3 saw about 1.7 tokens per parameter. Hoffmann et al. (2022) revisited the question with over 400 models trained with properly tuned learning-rate schedules and reached a different answer. They used three methods: fixing model sizes and varying training length, fitting **IsoFLOP profiles** (loss against model size along curves of constant compute, each with a clear minimum), and fitting a parametric loss
$$L(N, D) = E + \frac A{N^\alpha} + \frac B{D^\beta},$$
where $E$ is the irreducible loss of the data and the other terms are the penalties for finite model and finite data. The first two methods gave $N^*\propto C^{0.50}$ and $C^{0.49}$: parameters and tokens should grow in equal proportion, about **20 tokens per parameter**. To demonstrate, they trained Chinchilla, 70 billion parameters on 1.4 trillion tokens, with the same compute as their 280-billion-parameter Gopher trained on 300 billion, and Chinchilla was better across the board. Later analyses traced most of the disagreement with Kaplan et al. to methodological choices, such as excluding embedding parameters and not tuning the learning-rate schedule to each run's length.

The proof in this module derives the closed-form optimum of the parametric law under $6ND = C$:
$$N^* = G\left(\frac C6\right)^{\beta/(\alpha+\beta)},\qquad G = \left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha+\beta)}.$$

## A replication with a lesson

Besiroglu et al. (2024) tried to reproduce the third method by reconstructing the data points from the paper's figure. They found that the published parametric fit ($\alpha = 0.34$, $\beta = 0.28$) did not fit the data well and was inconsistent with the other two methods. The lab exposes the symptom: at Gopher's budget of $5.76\times10^{23}$ FLOPs, the published constants imply an optimum of about 32 billion parameters at about 93 tokens per parameter, far from the 20 that Chinchilla itself was trained with. Refitting gave estimates consistent with roughly 20 tokens per parameter. The authors also noted that the reported confidence intervals were implausibly narrow, as if from hundreds of thousands of experiments. The lesson generalises: fitting a sum of power laws is ill-conditioned, small changes in the loss function or optimiser move the exponents, and a fit should be checked against the decision you will make with it.

:::check Why does fitting a pure power law $y = ax^{-b}$ to losses that approach a floor underestimate how quickly the reducible loss falls?
Near the floor, $y$ flattens. A pure power law can only flatten by having a small exponent, so it confuses "approaching $E$" with "improving slowly". Subtracting the right $E$ first restores the straight line in log–log space. The lab's `fit_with_floor` searches over candidate floors for exactly this reason.
:::

## Beyond compute-optimal: paying for inference

Compute-optimal means cheapest to *train* to a given loss. But a deployed model's lifetime cost includes inference, about $2N$ FLOPs per generated token, and a popular model may serve many more tokens than it was trained on. Sardana and Frankle (2023) added that cost to the objective: when expected inference demand is large, the optimum shifts to a smaller model trained on far more data, reaching the same loss with lower total cost. Practice had already moved this way. Llama 2 7B saw 2 trillion tokens (about 290 per parameter); Llama 3 8B saw about 15 trillion (nearly 1,900 per parameter), and its loss was still falling. The lab's `min_cost_for_loss` makes the trade-off concrete.

## Transferring hyperparameters

Extrapolation needs every small model to be trained well, but the best learning rate changes with width under standard parameterisation, so a sweep at small scale does not tell you what to use at large scale. **muP** (maximal update parameterisation; Yang et al., 2022) rescales initialisations and per-layer learning rates so that the optimal hyperparameters stay approximately fixed as width grows. Yang et al. tuned a 40-million-parameter proxy and transferred its settings to a 6.7-billion-parameter GPT-3, beating the published model for about 7% of the pre-training cost in tuning. Wortsman et al. (2023) showed that the training instabilities of large models, attention-logit growth and output-logit divergence, can be reproduced in small models at high learning rates, and that remedies found there (query–key layer normalisation, an auxiliary z-loss) transfer.

:::pitfall Loss is not capability
Scaling laws predict pre-training loss on the training distribution. Downstream accuracy on a particular benchmark can be a sharp, unpredictable function of that loss, and a different data mixture changes the constants entirely. Use scaling laws to choose $N$ and $D$ for a fixed data recipe, then measure capability directly.
:::

## The lab

You will implement the Chinchilla loss and its closed-form optimum, write a power-law fitter with and without an irreducible floor, invert the law to find the tokens needed to reach a target loss, and minimise total training-plus-inference cost over model sizes. One test reproduces the Besiroglu discrepancy from the published constants.
