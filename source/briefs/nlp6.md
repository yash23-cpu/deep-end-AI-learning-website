## The model gives probabilities; you choose the text

A language model outputs a distribution over the next token. Turning that into text requires a **decoding** rule, and the choice matters as much as the model. The same model can produce fluent prose, repetitive loops or incoherent rambling depending on how you sample. And once text is generated, how do you know if it is good? This module covers both questions, which are among the most practically important in working with language models today.

## Maximisation and its failure

Module 3's greedy and beam search look for the most probable continuation. For translation, where the output is tightly constrained by the input, that works. For open-ended generation it fails badly: the text becomes bland, then repetitive, often looping on one phrase forever. Holtzman et al. (2020) showed why. Human text is not the most probable text: under a language model, human-written continuations have per-token probabilities that vary widely, with frequent surprising words, whereas maximisation picks a uniformly high-probability path. And repetition is self-reinforcing: the more a phrase has repeated, the more probable the model thinks another repetition is.

## Sampling, and how to tame it

The obvious alternative is to sample from the model's distribution. Pure sampling avoids repetition but has a different failure: the distribution has a long tail of individually unlikely tokens that collectively carry significant mass, and sampling one of them derails the text. Three controls trade quality against diversity:

- **Temperature** divides the logits by $T$ before the softmax. $T < 1$ sharpens the distribution toward the mode (and $T\to0$ is greedy); $T > 1$ flattens it toward uniform.
- **Top-$k$** sampling keeps only the $k$ most probable tokens and renormalises. The trouble is that a fixed $k$ is too many when the model is confident and too few when it is not.
- **Nucleus (top-$p$)** sampling keeps the smallest set of tokens whose cumulative probability reaches $p$, typically 0.9 to 0.95. The candidate set adapts: one or two tokens when the next word is obvious, hundreds when many continuations are plausible.

:::check With next-token probabilities $(0.5, 0.3, 0.1, 0.05, 0.05)$, which tokens does nucleus sampling with $p = 0.85$ keep, and with what probabilities?
Sorted cumulative sums are 0.5, 0.8, 0.9, ...: the first three tokens are needed to reach 0.85. Renormalised, they get $0.5/0.9$, $0.3/0.9$ and $0.1/0.9$.
:::

Newer variants include **min-$p$** (keep tokens with probability above a fraction of the top token's) and repetition penalties that down-weight tokens already generated. For tasks with a verifiable answer, such as maths or code, a different strategy works: sample many candidates and pick by majority vote (**self-consistency**) or by a checker, which is where the next idea comes from.

## Evaluating generated text

**Reference-based metrics** compare the output with human references. BLEU (module 3) measures $n$-gram precision; **ROUGE** (Lin, 2004), the summarisation standard, measures recall-oriented overlap, with ROUGE-L based on the longest common subsequence. Both reward surface overlap, so a correct paraphrase can score poorly and a fluent but wrong output can score well. Learned metrics such as BERTScore and COMET correlate better with human judgement.

**Diversity metrics** such as distinct-$n$ (the fraction of $n$-grams that are unique) detect repetition and mode collapse, which overlap metrics miss.

**Functional correctness** is the cleanest signal when it exists: run the code against unit tests, check the maths answer. Chen et al. (2021) defined **pass@$k$**, the probability that at least one of $k$ samples passes. Estimating it by drawing exactly $k$ samples is noisy, so they draw $n\ge k$, count the $c$ correct ones, and use the unbiased estimator $1 - \binom{n - c}k/\binom nk$ (the proof exercise).

:::pitfall Benchmarks leak
Language models are trained on large scrapes of the web, which contain the test sets of many public benchmarks, their solutions, and discussions of both. A model that has seen the test set can score well without the ability the benchmark claims to measure. Signs of **contamination** include much better performance on older benchmark items than on newer, similar ones, and the ability to reproduce test items verbatim. Mitigations include held-out private test sets, freshly written problems with dates after the training cutoff (as LiveCodeBench does), and canary strings that let you detect a benchmark in training data.
:::

## Models as judges, and humans as judges

For open-ended outputs such as chat answers, human preference is the real target. **Chatbot Arena** collects pairwise human votes between anonymised models and fits a Bradley–Terry model (DE 201) to rank them. Human evaluation is expensive, so **LLM-as-a-judge** uses a strong model to compare or grade outputs. Zheng et al. (2023) found GPT-4 judgements agreed with human experts about as often as experts agreed with each other, but documented biases: a preference for the first answer shown (**position bias**), for longer answers (**verbosity bias**), and for its own outputs (**self-preference**). Swap positions and average, control for length, and validate the judge against human labels on your task before trusting it.

:::example Holistic evaluation
No single number captures a language model. HELM (Liang et al., 2022) evaluates many models on many scenarios and many metrics at once, including accuracy, calibration, robustness, fairness, bias, toxicity and efficiency, under standardised prompts. Its lesson is that rankings change with the metric and the scenario, and that a model's "score" is meaningless without the conditions under which it was measured. The Hadal zone's evaluation course returns to the problem for agents.
:::

## In the lab

You will implement temperature scaling, top-$k$ and nucleus filtering and a sampler that combines them, entropy, ROUGE-L via the longest common subsequence, distinct-$n$, and the unbiased pass@$k$ estimator, which the tests check against a simulation.
