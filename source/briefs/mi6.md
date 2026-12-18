## Algorithms we fully understand

Most of interpretability is partial: a feature here, a fragment of a circuit there. This module covers two cases where researchers worked out, end to end, the algorithm that training produced, and what they learned about how training produces it. Both are now standard reference points, and both carry lessons about phase changes in learning.

## Induction heads

How does a language model use its context? The simplest useful trick is **induction**: if the current token is A, and earlier in the context A was followed by B, predict B. It is how a model completes a name it has seen once, continues a repeated sequence, or copies a variable name. Elhage et al. (2021) found the mechanism in two-layer attention-only models. It takes two heads in different layers. A **previous-token head** in the first layer writes, at each position, information about the token before it. An **induction head** in the second layer then uses **K-composition**: its keys read the previous-token information, so a query for "A" matches positions whose *preceding* token was A, that is, the positions right after earlier occurrences of A. Its OV circuit copies the token found there.

Olsson et al. (2022) argued that induction heads are the main source of **in-context learning** in small models, and perhaps in large ones. Their central evidence was a **phase change**: early in training, over a narrow window of steps, induction heads form, in-context learning improves sharply (measured as the loss on the 500th token of a context minus that on the 50th), and the training loss curve shows a visible bump. Architectural changes that made induction heads easier to form moved the phase change earlier, and the improvement moved with it. For small attention-only models the causal case was strong; for large models the evidence was correlational, a limitation the paper stated plainly. The lab implements the induction score used to find such heads: present a random sequence twice and measure attention to the token after the current token's previous occurrence.

## Grokking

Power et al. (2022) trained small transformers on algorithmic tasks such as modular addition and observed something strange. Training accuracy reached 100% quickly, while test accuracy stayed near chance; then, thousands of steps later, test accuracy rose suddenly to 100%. They called it **grokking**. Weight decay mattered: without it, the jump came much later or not at all.

Nanda et al. (2023) reverse-engineered a one-layer transformer trained to compute $(a + b)\bmod113$ from 30% of all pairs. The algorithm was unexpected and elegant. The network embeds each number $a$ as $\cos(w_ka)$ and $\sin(w_ka)$ for a handful of key frequencies $w_k = 2\pi k/113$ (it used five). Attention and the MLP combine the two inputs using the angle-addition identities to compute $\cos(w_k(a + b))$ and $\sin(w_k(a + b))$. The unembedding then computes, for each candidate answer $c$,
$$\cos(w_k(a + b - c)) = \cos(w_k(a + b))\cos(w_kc) + \sin(w_k(a + b))\sin(w_kc),$$
which is maximal exactly when $c\equiv a + b$, as the proof in this module shows. Numbers are treated as positions on a set of clocks, and addition as rotation.

Knowing the algorithm let them define **progress measures**: quantities, computed from the weights, that track the circuit's formation. These revealed that grokking is not sudden at all. Training passes through three phases: **memorisation** of the training set; **circuit formation**, in which the Fourier algorithm grows gradually while test accuracy stays flat because memorisation still dominates the output; and **cleanup**, in which weight decay removes the memorisation components, and the generaliser, already present, finally determines test performance. The apparent discontinuity was a smooth process seen through a threshold.

Physics has a vocabulary for such behaviour, phase transitions, in which smooth changes in an underlying quantity produce abrupt changes in an observable. A line of work called developmental interpretability borrows tools from singular learning theory to detect such transitions during the training of larger models.

:::check Why did the grokked network learn a Fourier algorithm rather than a lookup table?
Both fit the training data, but the lookup table cannot generalise and needs large weights for each memorised pair, which weight decay penalises. The Fourier circuit is compact, uses few parameters effectively, and is favoured once the regularisation has time to act.
:::

## The frontier

What does this look like in large models? Anthropic's "Biology of a Large Language Model" (Lindsey et al., 2025) applied attribution graphs (module 5) to Claude 3.5 Haiku and reported mechanisms such as two-step reasoning ("the capital of the state containing Dallas" passing through an internal representation of Texas), **planning** in poetry, where candidate rhyme words were selected before the line leading to them was written, parallel pathways for arithmetic, and cases where a model's written chain of thought did not reflect the computation that produced its answer. These are partial, prompt-specific explanations with acknowledged gaps, and Sharkey et al.'s survey of open problems (2025) is clear that full understanding of frontier models remains distant. But the trajectory, from toy models to production systems in a few years, is why the field matters for the safety questions of DE 506.

:::pitfall Elegant algorithms are found where they are looked for
Clean results come from small models on tasks with known structure. Real models are messier: many partial mechanisms, overlapping heuristics, and behaviour spread across components. A satisfying story about one prompt is a hypothesis about the model, not a description of it.
:::

## The lab

You will compute induction targets and scores on repeated random sequences, implement the clock algorithm for modular addition from the trigonometric identities, and recover the key frequencies from an embedding matrix hidden by a random rotation.
