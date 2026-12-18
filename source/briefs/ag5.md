## Every number has an error bar

A benchmark score is an estimate. The questions in a benchmark are a sample from some larger population of questions you care about, and a model's accuracy on them would differ on another sample. With $n$ questions and accuracy $\hat p$, the standard error is about $\sqrt{\hat p(1 - \hat p)/n}$; on 500 questions at 70%, a 95% confidence interval spans about ±4 points. Yet leaderboards routinely rank models separated by one. Miller (2024) set out the statistics that should accompany every evaluation, and they are the subject of this module.

Several refinements matter in practice. When questions come in **clusters**, such as several questions about the same passage, they are not independent, and the standard error must be computed over clusters or it will be too small, sometimes by a factor of three. When a model is sampled at nonzero temperature, its score also varies from run to run; averaging several runs per question reduces that component of variance but not the variance from which questions happen to be in the benchmark. And when comparing two models on the same questions, **pair** the comparison.

## Paired comparisons

Question difficulty varies enormously, and an easy question is easy for both models. So the two models' per-question scores are positively correlated, and the variance of their difference is
$$\operatorname{Var}(a - b) = \operatorname{Var}(a) + \operatorname{Var}(b) - 2\operatorname{Cov}(a, b),$$
which the exam asks you to prove and which is often several times smaller than the unpaired variance. Two models whose individual confidence intervals overlap can still differ very significantly. The **paired bootstrap** resamples questions, keeping each question's pair of scores together, and reads a confidence interval off the resampled differences. **McNemar's test** (1947) uses only the discordant questions, those one model got right and the other wrong; under the null hypothesis that the models are equally good, each discordant question is equally likely to go either way. Dietterich (1998) compared such tests for machine learning and recommended McNemar's for exactly this setting.

## Sampling metrics: pass@k

Code generation is often judged by whether any of $k$ samples passes the tests, **pass@k**. Chen et al. (2021), introducing HumanEval, pointed out that the obvious estimate, $1 - (1 - c/n)^k$ from $c$ correct out of $n$ samples, is biased, and gave the unbiased estimator $1 - \binom{n - c}k/\binom nk$, with the proof in this module. Generate $n > k$ samples and use the estimator; computing it as a product avoids overflowing binomial coefficients.

## Judges and arenas

Many tasks have no reference answer: is this essay better than that one? Two approaches dominate. **LLM-as-a-judge** asks a strong model to grade or compare responses. Zheng et al. (2023) found that GPT-4's judgements agreed with human experts' over 80% of the time, about as often as the experts agreed with each other, but documented systematic biases: **position bias** (favouring the first answer shown), **verbosity bias** (favouring longer answers) and **self-enhancement bias** (favouring answers in the judge's own style). Mitigations are to swap the order and average, to control for length, and to validate the judge against human labels on your own task before trusting it.

**Chatbot Arena** (Chiang et al., 2024) instead collects human votes between anonymous pairs of models and fits a **Bradley–Terry** model, in which model $i$ beats model $j$ with probability $p_i/(p_i + p_j)$, reported on the familiar Elo scale. The lab fits it with the minorisation–maximisation algorithm. Arena rankings capture real user preferences at scale, but those preferences reward style and confidence as well as correctness, and the population of prompts is whatever users happen to ask.

## Contamination and Goodhart

A benchmark that leaked into a model's training data measures memory, not ability. Detection methods include $n$-gram overlap between test items and training data (GPT-3's paper used 13-grams), testing whether a model can complete benchmark questions verbatim, and the most convincing method: writing fresh questions of the same kind. Zhang et al. (2024) did this for grade-school mathematics with GSM1k and found some models' accuracy dropped by up to 13 points relative to GSM8K, while frontier models showed little drop.

Behind contamination sits a broader law from economics. Charles Goodhart observed in 1975 that any statistical regularity relied on for control tends to collapse: "when a measure becomes a target, it ceases to be a good measure". Benchmarks that become targets of optimisation, by researchers choosing what to report as much as by training data, stop measuring what they were designed to measure. Psychometrics, the science of educational testing, offers tools that machine-learning evaluation is only beginning to borrow: **item response theory** models each question's difficulty and discrimination alongside each test-taker's ability, revealing which items actually separate strong from weak models and which are noise.

:::check A new model beats the old one by 1.5 points on a 1,000-question benchmark. What would you compute before announcing it?
A paired confidence interval or McNemar's test on the per-question results; the cluster structure of the questions, if any; the variance across several sampling runs; and, if the benchmark is public and old, some check for contamination. Without these, 1.5 points could easily be noise.
:::

:::pitfall Choosing the best of many evaluations
If you try twenty prompts or checkpoints and report the best, the reported score is biased upward even if every evaluation is honest. Select on a validation split and report on a held-out test split, or report every configuration you tried.
:::

## The lab

You will implement the unbiased pass@k estimator and verify its unbiasedness by simulation, confidence intervals, the paired bootstrap, McNemar's test, Bradley–Terry with its Elo conversion, and an $n$-gram contamination check.
