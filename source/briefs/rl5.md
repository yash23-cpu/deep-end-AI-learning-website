## Optimise the policy directly

Value-based methods learn $Q$ and act greedily. That works well for discrete actions, but a greedy max over a continuous action space is itself an optimisation problem, small changes in $Q$ can flip the greedy action abruptly, and the optimal policy is sometimes stochastic (in games with hidden information, a deterministic policy can be exploited). **Policy gradient** methods parameterise the policy $\pi_\theta(a\mid s)$ directly, with a softmax for discrete actions or a Gaussian for continuous ones, and do gradient ascent on the expected return $J(\theta)$.

## The likelihood-ratio trick

The difficulty is that $J(\theta) = \mathbb E_{\tau\sim\pi_\theta}[G(\tau)]$ depends on $\theta$ through the distribution of trajectories, which also depends on unknown environment dynamics. The **log-derivative trick** solves this:
$$\nabla_\theta\mathbb E_{\tau\sim p_\theta}[G(\tau)] = \mathbb E_{\tau\sim p_\theta}[G(\tau)\nabla_\theta\log p_\theta(\tau)],$$
and since $\log p_\theta(\tau) = \log\mu_0(s_0) + \sum_t\log\pi_\theta(a_t\mid s_t) + \sum_t\log P(s_{t+1}\mid s_t, a_t)$, the dynamics terms do not depend on $\theta$ and vanish from the gradient. We need only the policy's own log-probabilities, which we can differentiate. This is the score-function estimator of DE 405, here called **REINFORCE** (Williams, 1992):
$$\nabla J\approx\sum_tG_t\nabla_\theta\log\pi_\theta(a_t\mid s_t).$$
Increase the log-probability of actions in proportion to the return that followed them.

## The policy gradient theorem

Sutton, McAllester, Singh and Mansour (2000) gave the exact form:
$$\nabla J(\theta) = \sum_sd_\pi(s)\sum_a\pi_\theta(a\mid s)\,q_\pi(s, a)\,\nabla_\theta\log\pi_\theta(a\mid s),$$
where $d_\pi$ is the discounted state-visitation distribution. The gradient does not involve the derivative of $d_\pi$, even though changing the policy changes which states are visited, which is what makes sampled estimates possible. For a tabular softmax policy the formula reduces to $\partial J/\partial\theta_{s,a} = d_\pi(s)\pi(a\mid s)A_\pi(s, a)$, and the lab checks this against finite differences of the exactly computed return.

:::check In the tabular softmax gradient, which actions have their logits increased?
Those with positive **advantage** $A_\pi(s, a) = q_\pi(s, a) - v_\pi(s)$, those better than the policy's average in that state, weighted by how often the state is visited.
:::

## Variance, baselines and critics

REINFORCE is unbiased but notoriously noisy: returns vary enormously between episodes, and every action in an episode is credited with the whole return. Three refinements tame it.

**Causality.** An action cannot affect rewards that came before it, so use the reward-to-go $G_t$ rather than the full episode return.

**Baselines.** Subtracting any $b(s)$ leaves the gradient unbiased, because $\mathbb E_{a\sim\pi}[\nabla\log\pi(a\mid s)] = 0$ (proved in the exercises). A good baseline, close to $v_\pi(s)$, removes the large shared component of the returns. The lab shows a tenfold or larger variance reduction when rewards carry a constant offset, which plain REINFORCE wastes most of its samples fighting.

**Critics.** Learn $\hat V_\phi(s)$ by TD and use it both as the baseline and to bootstrap the return. The policy is the **actor**, the value function the **critic**. The simplest advantage estimate is the TD error $\delta_t = r_t + \gamma\hat V(s_{t+1}) - \hat V(s_t)$: low variance, but biased if $\hat V$ is wrong.

## Generalised advantage estimation

**GAE** (Schulman et al., 2016) interpolates between the two extremes with a parameter $\lambda$:
$$\hat A_t = \sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k}.$$
With $\lambda = 0$ it is the one-step TD error; with $\lambda = 1$ it is the Monte Carlo return minus the baseline (by the telescoping identity of module 2). Values around 0.95 work well in practice. It is computed with one backward pass over a trajectory, as in the lab, and is the advantage estimator inside PPO and most modern policy-gradient code.

:::pitfall Policy gradients are on-policy
The gradient formula is an expectation over the *current* policy's trajectories. Data from an old policy gives a biased gradient unless reweighted by importance ratios $\pi_\theta(a\mid s)/\pi_{\text{old}}(a\mid s)$, and products of such ratios over long trajectories have exploding variance. This is why classic policy gradient methods discard data after each update, and it is the problem that the next module's trust-region methods manage.
:::

## Asynchronous and batched actor–critic

**A3C** (Mnih et al., 2016) ran many actor–learners in parallel on CPU threads, each with its own environment copy, decorrelating experience without a replay buffer. Its synchronous variant, **A2C**, batches the parallel environments and performs one update per step, which suits GPUs better and performs as well. Both use $n$-step advantages and an **entropy bonus**, $+\beta H(\pi(\cdot\mid s))$, that keeps the policy from becoming deterministic too early.

:::example Why language models use policy gradients
A language model is a policy over tokens, and a completed response receives one scalar reward from a reward model or a verifier. There is no meaningful Q-function to maximise over a vocabulary of 100,000 tokens and a horizon of thousands, but $\nabla\log\pi_\theta$ is exactly what the model's training code already computes. RLHF and reasoning-model training (DE 502) are policy-gradient methods: PPO in the original InstructGPT, and simpler REINFORCE-style variants with group baselines, such as GRPO, since.
:::

## What the lab builds

You compute the exact return of a tabular softmax policy and its exact gradient by the policy gradient theorem, verify it against finite differences, and run gradient ascent to near-optimality. Then you implement discounted returns and GAE, checking the $\lambda = 0$ and $\lambda = 1$ limits, and measure REINFORCE's variance with and without a baseline.
