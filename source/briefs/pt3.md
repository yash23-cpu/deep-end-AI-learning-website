## The objective

With a reward model $r_\phi$ in hand, we want a policy that earns high reward, but not by drifting into strange text where the reward model is wrong. The standard RLHF objective adds a penalty for moving away from a **reference policy**, usually the SFT model:
$$\max_\pi\ \mathbb E_{x\sim\mathcal D,\ y\sim\pi(\cdot\mid x)}\big[r_\phi(x, y)\big] - \beta\,\operatorname{KL}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big).$$
The coefficient $\beta$ sets the exchange rate between reward and drift. Small $\beta$ chases reward and risks hacking; large $\beta$ barely moves.

## The closed-form optimum

For a fixed prompt this objective has an exact solution, proved in the exercises:
$$\pi^*(y\mid x) = \frac1{Z(x)}\,\pi_{\text{ref}}(y\mid x)\exp\big(r(x, y)/\beta\big),$$
and the optimal value is $\beta\log Z(x)$. The reference distribution is **reweighted** by exponentiated reward, like a Boltzmann distribution at temperature $\beta$. This is the Gibbs variational principle of statistical mechanics, and Korbak, Perez and Buckley (2022) point out the Bayesian reading: the reference model is a prior, $e^{r/\beta}$ is a likelihood of "being good", and $\pi^*$ is the posterior. RLHF is approximate inference.

We cannot sample from $\pi^*$ directly, because $Z(x)$ sums over all possible responses, an astronomically large space. So we approximate it with a parameterised policy trained by RL, or, as the next module shows, sidestep the issue entirely.

:::check What does $\pi^*$ do to a response that the reference model gives probability zero?
It stays at zero, whatever its reward: reweighting cannot create probability from nothing. RLHF can only sharpen behaviour the base model already exhibits, a point that resurfaces in debates about whether RL teaches reasoning or only elicits it (module 5).
:::

## RLHF with PPO

The original pipeline (Ziegler et al., 2019; Stiennon et al., 2020; Ouyang et al., 2022) treats generation as an episode. The state is the prompt plus the tokens so far, the action is the next token, and the reward arrives at the end. The KL penalty is spread over tokens: each sampled token gets reward $-\beta(\log\pi(y_t\mid\cdot) - \log\pi_{\text{ref}}(y_t\mid\cdot))$, and the reward model's score is added at the last token. Summed over the sequence, the penalties give a single-sample estimate of the sequence-level KL. PPO (DE 501) then optimises this with a learned value function for advantages.

That means four large models in memory at once: the policy being trained, the frozen reference, the frozen reward model, and the value model, all typically the same size. The engineering is substantial; Huang et al. (2024) document dozens of details that make or break a reproduction, from reward normalisation to the handling of the end-of-sequence token.

## Simpler RL

Ahmadian et al. (2024) argued that much of PPO's machinery is unnecessary for language models. The initial policy is already strong, the action space is huge but well-behaved, and episodes are short in the sense that matters. They found that REINFORCE with a good baseline, in particular **RLOO** (leave-one-out: sample $k$ responses per prompt and use the mean reward of the other $k - 1$ as each one's baseline), matched or beat PPO while dropping the value model. This idea, group-based baselines from multiple samples of the same prompt, became GRPO in reasoning-model training (module 5).

:::pitfall The KL estimate can go negative
The per-token log-ratio summed over a sampled sequence is an unbiased estimate of KL, but individual samples can be negative, and a policy can learn to produce sequences where it is negative, effectively earning a bonus. Implementations clamp it, use the $k_3$ estimator of DE 501 module 6, or compute the full-distribution KL at each token.
:::

## What RLHF achieved and what it costs

RLHF turned capable but erratic models into usable assistants. InstructGPT's labellers preferred its outputs strongly, and it made fewer things up on closed-domain tasks; ChatGPT, released months later, used the same recipe. Anthropic's helpful-and-harmless assistant (Bai et al., 2022) documented the tension between helpfulness and harmlessness and the role of the KL penalty in managing it. **Constitutional AI** (Bai et al., 2022) replaced most human harmlessness labels with a model judging responses against written principles, an early demonstration that AI feedback can stand in for human feedback at scale.

The costs are real too. Policies become more verbose and more confident. They learn sycophancy from human preferences for agreement. Their probability estimates become less **calibrated**: GPT-4's technical report showed that the pre-trained model's confidence matched its accuracy well and the RLHF model's did not. And the reward model's blind spots become the policy's habits.

:::example Choosing beta
Practitioners tune $\beta$ by watching two curves over training: reward-model score and KL from the reference. A healthy run gains reward steadily at modest KL (often a few nats per response). If reward rises sharply while KL explodes, the policy has probably found a hack; reading samples at that point usually reveals it.
:::

## What the lab builds

On a single prompt with a handful of possible responses, you compute the KL-regularised objective and its closed-form optimum, verify that no random policy beats it and that its value is $\beta\log Z$, derive the exact policy gradient of the regularised objective and show that gradient ascent converges to the closed form, and implement per-token shaped rewards.
