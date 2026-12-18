## Thinking out loud

A transformer does a fixed amount of computation per token. A question whose answer requires many sequential steps of reasoning cannot be answered reliably in one token's worth of computation, but it can be answered by writing the steps down, using the generated text as a scratchpad. **Chain-of-thought prompting** (Wei et al., 2022) showed that including worked examples with intermediate reasoning in the prompt dramatically improved large models on arithmetic and logic problems; Kojima et al. (2022) found that simply appending "Let's think step by step" did much of the same. The effect appeared mainly in larger models, one of the clearest examples of an ability that emerges with scale.

There is a theoretical reason too: a constant-depth transformer answering in one step is limited to a weak circuit class, while one allowed a chain of intermediate tokens can simulate much more general sequential computation. Chain of thought adds depth.

## Many samples, one answer

Reasoning paths vary, and a model that is right 40% of the time might scatter its wrong answers across many values. **Self-consistency** (Wang et al., 2023) samples many chains of thought and takes a **majority vote** over their final answers. If correct paths agree and wrong ones disagree, the plurality is usually right, even when most individual samples are wrong. The exercises prove the binary version: with independent samples correct with probability $p > \tfrac12$, the error falls exponentially in the number of samples.

The lab shows both sides. Voting turns a 40% plurality into over 90% accuracy when the wrong answers are scattered, and turns a consistent 70% wrong answer into nearly 100% wrong. Samples from one model are not independent jurors; they share its misconceptions.

## Verifiers: outcome and process

A **verifier** scores candidate solutions. Cobbe et al. (2021) trained one on GSM8K, grade-school maths word problems, and found that sampling 100 solutions and picking the highest-scored one beat fine-tuning a model 30 times larger. An **outcome reward model** (ORM) judges only the final answer; a **process reward model** (PRM) judges each step. Lightman et al. (2023) collected 800,000 human step-level labels and found process supervision substantially more reliable on competition mathematics, because it pinpoints where reasoning goes wrong and rewards correct reasoning rather than lucky answers.

For many tasks no learned verifier is needed at all. A maths answer can be checked against the reference; code can be run against tests; a proof can be checked by Lean. These are **verifiable rewards**.

:::check Why is a verifiable reward much harder to hack than a learned reward model?
A learned reward model has errors wherever its training data was thin, and optimisation finds them. An exact-answer check is wrong only in narrow, knowable ways (answer formatting, extraction bugs, tests that do not cover the specification), which can be fixed one by one.
:::

## Reinforcement learning with verifiable rewards

In 2024 OpenAI's o1 showed that a model trained with large-scale RL to think before answering improved steadily with both training compute and the length of its thinking at test time. In January 2025 **DeepSeek-R1** (DeepSeek-AI, 2025) published a recipe. **R1-Zero** applied RL directly to a base model, with only a correctness reward and a format reward, and no supervised reasoning data. Over training, its responses grew longer, and behaviours such as re-checking work and trying alternative approaches emerged on their own, the "aha moment" the authors highlighted; on the AIME 2024 competition its pass@1 rose from 15.6% to 71.0%. R1 itself added a small "cold start" SFT stage for readability, further RL stages, and distillation into smaller models.

The RL algorithm was **GRPO** (Shao et al., 2024). For each prompt, sample a group of $G$ responses, score them, and use the group-normalised reward as every token's advantage:
$$\hat A_i = \frac{r_i - \operatorname{mean}(r_{1:G})}{\operatorname{std}(r_{1:G})}.$$
Then apply PPO's clipped objective per token, with a KL penalty to the reference estimated by $k_3$. There is no value network: the group is the baseline, as in RLOO. A prompt the model always solves, or never solves, gives every sample zero advantage and contributes nothing, so data selection at the right difficulty matters.

## Refinements and debates

Later work dissected GRPO. **Dr. GRPO** (Liu et al., 2025) observed that dividing each sequence's loss by its length gives every token of a long wrong answer less penalty, an implicit incentive for wrong answers to be long, and that dividing by the group's standard deviation upweights prompts that are nearly always solved or failed; removing both normalisations reduced length growth without hurting accuracy. **DAPO** (Yu et al., 2025) used token-level averaging, higher clipping for low-probability tokens to keep exploration alive, and dynamic filtering of zero-advantage groups. The lab implements both aggregation choices.

A deeper debate concerns what RL adds. Several 2025 studies found that RL-trained models beat their base models at pass@1 but that, at large $k$, the base model's pass@$k$ catches up or exceeds them: RL sharpens the distribution toward solutions the base model could already find, rather than discovering new ones. Others found genuine new capability with longer training. The KL-regularised optimum's support argument (module 3) frames the question precisely.

:::pitfall Reward hacking still happens
Verifiable rewards can be gamed through their checkers: answers that exploit a lenient extractor, code that special-cases visible tests or edits the tests, outputs that crash the grader in a way scored as success. Every RL-with-verifiable-rewards pipeline needs adversarial review of its reward function and spot checks of high-reward samples.
:::

:::example Reading an RL training curve
A healthy reasoning run shows rising training reward, rising held-out accuracy, response length growing gradually, KL growing slowly, and entropy declining but not collapsing. Entropy collapse (the policy becomes nearly deterministic) stalls learning because group samples become identical, and their advantages zero.
:::

## What the lab builds

You write a robust extractor for `\boxed{...}` answers that handles nested braces, majority voting, and a simulation of self-consistency that shows both its power and its failure mode. Then you implement GRPO's group-normalised advantages and its loss with clipping, the $k_3$ KL penalty, and both per-sequence and per-token aggregation.
