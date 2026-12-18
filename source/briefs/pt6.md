## A new axis of scaling

For most of deep learning's history, a model's capability was fixed at the end of training: every query got one forward pass per token. Reasoning models changed this. Their accuracy keeps rising as they are allowed to think longer, sample more, or search harder, so **test-time compute** has become a second scaling axis alongside parameters and data. OpenAI's o1 announcement showed smooth improvement in both directions, with RL training compute and with thinking time. This module covers how to spend inference compute well, and how the results feed back into training.

## Coverage and selection

Brown et al. (2024) measured **coverage**, the fraction of problems solved by at least one of $k$ samples, and found it grows log-linearly over four orders of magnitude of samples. On SWE-bench Lite, a weaker open model's coverage rose from 15.9% with one sample to 56% with 250, above the single-sample state of the art at the time. If you can recognise the correct sample, repeated sampling is a powerful way to buy accuracy.

Recognising it is the catch. With a perfect verifier (unit tests that fully specify the task, a proof checker), accuracy equals coverage. With majority voting or a learned reward model, accuracy plateaus well below coverage. The exercises prove why for an imperfect verifier: as samples grow, accuracy converges to the verifier's **precision**, the probability that an accepted sample is correct. Stroebl, Kapoor and Narayanan (2024) showed this limit is reached quickly in practice, and that a weak model with resampling cannot generally match a strong model, because false positives accumulate.

:::check A verifier accepts 90% of correct answers and 10% of wrong ones. For a problem the model solves 30% of the time, what does best-of-many converge to? For a problem it solves 5% of the time?
For 30%: $0.27/(0.27 + 0.07)\approx79\%$. For 5%: $0.045/(0.045 + 0.095)\approx32\%$. Hard problems are exactly where an imperfect verifier helps least.
:::

## Spending compute optimally

Snell et al. (2024) compared ways to use a fixed inference budget: parallel sampling with a verifier, beam search guided by a process reward model, and sequential revision, in which the model rewrites its own previous attempt. The best method depended on difficulty. On easy problems, sequential revisions helped most, since the first attempt was nearly right. On harder ones, broader search against a verifier did better. Allocating compute adaptively per problem beat best-of-$n$ with about four times less compute, and on problems where the small model had moderate success, test-time compute could substitute for a model about 14 times larger. On the hardest problems, a larger pre-trained model remained the better investment.

**Budget forcing** (Muennighoff et al., 2025, "s1") showed a blunt but effective control for single-chain reasoning: fine-tune on 1,000 high-quality reasoning traces, then at inference either cut thinking off at a token budget or suppress the end-of-thinking token and append "Wait" to make the model keep going. Accuracy scaled with the enforced length, up to a point.

:::pitfall Longer is not always better
Reasoning models can **overthink**: on easy questions they produce thousands of tokens of redundant checking, and past some length accuracy can fall as errors creep into long chains. Measuring accuracy against tokens used, not just accuracy, is the honest comparison.
:::

## Turning search into training data

If search finds better answers than the model produces directly, train the model on the search's output. This is **expert iteration**, the same loop as AlphaZero (DE 501): improve by search, distil back into the policy.

**STaR** (Zelikman et al., 2022) did this for reasoning. Generate rationales, keep those that reach the correct answer, fine-tune on them, and repeat. For problems the model failed, **rationalisation** gives it the answer as a hint and keeps the rationale it produces. **Rejection-sampling fine-tuning** is the general form: sample many responses, keep those that pass a verifier or score highly, fine-tune. It is simple, stable, and a strong baseline against which RL methods should be compared; GRPO can be seen as its on-policy, advantage-weighted generalisation.

## Distillation

A large reasoning model is expensive to serve. **Distillation** trains a smaller student to imitate it. Hinton, Vinyals and Dean (2015) trained the student on the teacher's softened output distribution at temperature $T$, multiplying the loss by $T^2$ to keep gradient magnitudes comparable; the soft targets carry "dark knowledge" about which wrong answers are nearly right. For language models, the common form is simpler: generate reasoning traces from the teacher and fine-tune the student on them (sequence-level distillation).

DeepSeek-R1's distilled models made the point sharply: fine-tuning Qwen and Llama models from 1.5 to 70 billion parameters on about 800,000 samples from R1 produced strong reasoners, and for the smaller models distillation outperformed running large-scale RL on them directly. Reasoning discovered expensively by RL on a large model transfers cheaply by imitation.

:::example The economics in one comparison
Suppose a 70-billion-parameter model answers a class of problems correctly 60% of the time with one sample, and a 7-billion-parameter model 35% of the time, with coverage 80% at 16 samples and a verifier of precision 85%. Best-of-16 on the small model gives roughly 68% accuracy (coverage times the chance the verifier picks well, capped near its precision) for about 16 small-model passes, roughly 1.6 times the large model's single-pass compute. Whether that trade is worth it depends on latency, verifier cost, and whether the problems are the kind where the verifier is reliable.
:::

## What the lab builds

You simulate best-of-$n$ selection with an imperfect verifier and confirm that accuracy rises with $n$ and then saturates at the verifier's precision, implement weighted voting, implement Hinton's temperature-scaled distillation loss with its gradient, and build a rejection-sampling fine-tuning dataset from verified samples.
