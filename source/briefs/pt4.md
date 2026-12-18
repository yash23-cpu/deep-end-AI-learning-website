## Skip the reward model

RLHF with PPO trains a reward model, then runs reinforcement learning against it, sampling from the policy throughout. Rafailov et al. (2023) noticed that the closed-form optimum of the previous module makes much of this unnecessary. Their paper's subtitle states the idea: *your language model is secretly a reward model*.

## The derivation

Start from the optimum of the KL-regularised objective, $\pi^*(y\mid x) = \pi_{\text{ref}}(y\mid x)e^{r(x,y)/\beta}/Z(x)$, and solve for the reward:
$$r(x, y) = \beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x).$$
Any policy defines an **implicit reward** this way. Substitute it into the Bradley–Terry model for a preference pair $(y_w, y_l)$ on the same prompt. The intractable $\beta\log Z(x)$ appears in both rewards and **cancels**:
$$P(y_w\succ y_l\mid x) = \sigma\Big(\beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big).$$
Now parameterise $\pi^*$ as the model $\pi_\theta$ and maximise the likelihood of the observed preferences. That gives the **DPO loss**:
$$\mathcal L_{\text{DPO}}(\theta) = -\mathbb E_{(x, y_w, y_l)}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big)\Big].$$
It is a binary classification loss on pairs, computed from four log-probabilities (policy and reference, on chosen and rejected). No reward model, no sampling, no value function, no PPO. If the preferences really follow Bradley–Terry with some reward $r$ and the data covers all responses, its minimiser is exactly the RLHF optimum, which the lab verifies on a small problem.

## What the gradient does

Differentiating, the gradient increases the log-probability of the chosen response and decreases that of the rejected one, weighted by $\sigma(-m)$, where $m$ is the current implicit-reward margin. Pairs the model already ranks correctly by a wide margin get little weight; misranked pairs get a lot. It behaves like logistic regression on the implicit reward.

:::check DPO increases the margin between chosen and rejected log-ratios. Must the chosen response's probability go up?
No. The loss depends only on the difference, so both probabilities can fall as long as the rejected one falls faster. In practice this often happens: chosen-response likelihood drops during DPO training, sometimes moving probability to responses that appear in neither column (Razin et al. call this likelihood displacement).
:::

## Where DPO goes wrong

**Overfitting to deterministic preferences.** If a dataset always prefers $y_w$ to $y_l$, the Bradley–Terry likelihood is maximised by an infinite reward gap. DPO then pushes the log-ratio margin toward infinity, driving the rejected response's probability toward zero and moving the policy arbitrarily far from the reference, despite the nominal KL regularisation. The regularisation in DPO holds only at the population optimum, not along the path to it on finite data. The lab demonstrates the margin growing without bound.

**IPO** (Azar et al., 2023) fixes this by replacing the log-sigmoid with a squared loss that pulls the margin toward a fixed target $1/(2\beta)$, so the optimum is finite. Their analysis frames both methods within a general family ($\Psi$PO) of preference objectives.

**Offline data.** Standard DPO trains on a fixed dataset, usually of responses from other models. The policy is never corrected on its own outputs, and the implicit reward is only trained where the data is. Xu et al. (2024) found carefully tuned PPO beating DPO on several benchmarks, particularly code, and Tajwar et al. (2024) found that methods using **on-policy** samples, and objectives that actively push down probability on bad responses, do better. **Online** or **iterative DPO** (sample from the current policy, label pairs with a reward model or judge, train, repeat) recovers much of the gap.

:::pitfall Beta means something different here
In RLHF with PPO, $\beta$ is a penalty weight you can monitor directly through the measured KL. In DPO, $\beta$ sets the scale of the implicit reward and the softness of the classification, and the policy's actual KL from the reference must be measured separately. Small $\beta$ in DPO can move the policy far.
:::

## A family of direct methods

DPO spawned many variants. **KTO** (Ethayarajh et al., 2024) works from unpaired labels (this response is good, that one is bad) using a loss inspired by prospect theory's asymmetric treatment of gains and losses. **ORPO** and **SimPO** drop the reference model by adding an odds-ratio term to SFT or by using length-normalised log-probability as the implicit reward. Each fixes a particular weakness, and each introduces its own hyperparameters. The current practice in open models such as Tülu 3 combines several stages: SFT, then preference optimisation (often DPO variants on on-policy data), then RL with verifiable rewards.

:::example DPO in numbers
With $\beta = 0.1$, suppose after some training the chosen response's log-probability has risen by 2 nats relative to the reference and the rejected one's has fallen by 1. The margin is $0.1\times3 = 0.3$, the loss is $\log(1 + e^{-0.3})\approx0.554$, and the pair's gradient weight is $\sigma(-0.3)\approx0.43$. An untouched pair would have loss $\ln2\approx0.693$ and weight 0.5.
:::

## What the lab builds

You implement the DPO loss with its gradients and the implicit reward. Then, on a small problem with a softmax policy over a few responses, you compute the expected DPO loss over all preference pairs and its exact gradient, train to convergence, and confirm that with Bradley–Terry preferences DPO lands on the RLHF optimum $\pi_{\text{ref}}e^{r/\beta}/Z$, while with deterministic preferences the margin grows without bound.
