## Learning without changing a weight

GPT-3's paper was titled *Language Models are Few-Shot Learners*. Shown a handful of input–output examples in its prompt, the model performed a new task with no gradient updates: its weights were fixed, and all the "learning" happened inside one forward pass. This **in-context learning** was not designed in; it emerged from next-token prediction on diverse text. Understanding *what algorithm* a forward pass runs when it learns in context is one of the central scientific questions about transformers, and it is where this course ends because it connects architecture to the interpretability and theory of the Hadal zone.

## Induction heads

Elhage et al. (2021) analysed small attention-only transformers exactly, treating the residual stream as a sum of paths. In two-layer models they found a circuit they called an **induction head**, which implements the rule: if the current token is $A$, find an earlier occurrence of $A$ and predict the token that followed it. Given "… Harry Potter … Harry", predict "Potter".

It takes two heads in different layers:

1. A **previous-token head** in layer 1 attends from each position to the one before it and writes "my predecessor was $X$" into the residual stream.
2. The **induction head** in layer 2 uses the current token as its query and those predecessor features as its keys. It therefore attends to positions whose *predecessor* matches the current token, the positions just after earlier occurrences of $A$, and its value–output circuit copies the token found there.

The second head's keys depend on the first head's output, which Elhage et al. call **K-composition**. No single layer can do this: a one-layer model can only look up tokens by their own identity, not by their neighbours'.

Olsson et al. (2022) then showed that induction heads form abruptly early in training, in a **phase change** that coincides with a sharp improvement in in-context learning, measured as how much better a model predicts token 500 than token 50. In small models they could knock out the heads and remove the ability; in large ones the evidence is correlational but consistent. More abstract versions of the same pattern, matching on meaning rather than exact tokens, appear to underlie fuzzier copying and translation.

:::check Why can't an induction head work on the first occurrence of a pattern?
It copies what followed a previous occurrence of the current token. On first sight there is no previous occurrence, so it has nothing to copy, which is why the lab tests prediction only on the repeated half of the sequence.
:::

## In-context learning as an algorithm

A cleaner setting isolates the phenomenon. Garg et al. (2022) trained transformers from scratch on prompts $(x_1, f(x_1), \ldots, x_n, f(x_n), x_q)$, with a fresh random function $f$ from a class, such as linear functions, in every prompt. The trained models predicted $f(x_q)$ about as well as the optimal estimator for the class: least squares for linear functions, with error dropping sharply once $n$ reached the dimension. They also learned sparse linear functions, decision trees and two-layer networks in context.

What are they computing? **Von Oswald et al. (2023)** gave a constructive answer. Put each example in one token, $z_i = (x_i, y_i)$, and the query as $(x_q, 0)$. A single **linear** self-attention layer with suitable weights adds to each token's last coordinate
$$-\frac\eta n\sum_iy_i\,x_i^\top x_j = -w_1^\top x_j,\qquad w_1 = \frac\eta n\sum_iy_ix_i,$$
which is exactly the weight vector after one gradient-descent step on the in-context least-squares loss from $w = 0$. Training tokens now hold residuals $y_j - w_1^\top x_j$, so a second identical layer takes a second step, and $L$ layers perform $L$ steps of gradient descent. They found that transformers trained on this task converge to weights close to this construction. Ahn et al. (2023) proved that the optimum of a one-layer linear transformer is **preconditioned** gradient descent, adapting to the data's covariance, and Akyürek et al. (2023) found that larger models move from gradient-descent-like to ridge-regression-like behaviour.

:::pitfall A construction is not an explanation of GPT-4
These results establish what attention *can* compute and what small models trained on synthetic tasks *do* compute. Real language models trained on text are far messier, and whether anything like gradient descent happens inside them is disputed. Treat the constructions as existence proofs that reframe the question, not as answers to it.
:::

## Other lenses

**Bayesian inference.** Xie et al. (2022) modelled pre-training text as generated from latent "concepts" (topics, formats, tasks). A model that predicts such text well must infer the concept from context, so a prompt of examples is evidence that sharpens its posterior over tasks. In-context learning is then implicit Bayesian inference, **task location** rather than learning something new.

**Empirical surprises.** Min et al. (2022) found that replacing demonstration labels with random ones hurt performance on many classification tasks far less than expected: much of the benefit came from showing the input distribution, label space and format. Later work showed that larger models *can* follow flipped or semantically unrelated labels, so the reliance on labels grows with scale.

## From in-context learning to everything else

In-context learning is why prompting works, why few-shot examples and chain-of-thought help (DE 502), and why retrieval-augmented generation can inject knowledge at inference time (DE 504). Induction heads are the founding example of **mechanistic interpretability** (DE 505), which reverse-engineers networks into circuits. The idea that a fixed network can run a learning algorithm in its activations, sometimes called **mesa-optimisation**, is also a central concern of alignment research (DE 506): if a model can learn and optimise at inference time, we need to know what objective it is optimising.

:::example Seeing it yourself
Take any small open model and feed it a random sequence of tokens repeated twice. Per-token loss on the second copy drops to nearly zero: that is induction. Plotting each head's attention on the second copy usually reveals heads attending to the position one after the previous occurrence of the current token, the signature of an induction head.
:::

## What the lab builds

You implement gradient descent for in-context least squares, the token construction, and a linear self-attention layer, then verify that $L$ stacked layers with von Oswald's weights reproduce $L$ gradient-descent steps exactly. Finally you hand-build a two-layer induction head from one-hot embeddings and check that it predicts every token of a repeated sequence perfectly, and fails on the first pass as it should.
