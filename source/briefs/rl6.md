## The step-size problem

In supervised learning, a learning rate that is too large wastes a few steps. In policy optimisation it can be catastrophic. The data for the next update is collected by the current policy, so a bad update produces a bad policy, which collects uninformative data, from which recovery may be impossible. Early deep policy-gradient agents often learned steadily and then collapsed in a single update.

The deeper issue is that the gradient is computed in parameter space, but what matters is how much the *policy*, a probability distribution, changes. A small change to one parameter can transform a policy's behaviour, while a large change to another does almost nothing. Step sizes should be measured in the space of distributions.

## The surrogate objective

The **performance difference lemma** (Kakade and Langford, 2002), proved in the exercises, states exactly how a new policy's return compares with the old one's:
$$J(\pi') - J(\pi) = \frac1{1 - \gamma}\mathbb E_{s\sim d_{\pi'}}\mathbb E_{a\sim\pi'}[A_\pi(s, a)].$$
We have samples from $d_\pi$, not $d_{\pi'}$. Replacing one with the other, and reweighting actions by importance ratios, gives the **surrogate objective**
$$L_\pi(\pi') = \mathbb E_{s\sim d_\pi,\,a\sim\pi}\Big[\frac{\pi'(a\mid s)}{\pi(a\mid s)}A_\pi(s, a)\Big],$$
which matches the true improvement to first order at $\pi' = \pi$. Schulman et al. (2015) bounded the error of this approximation by a term proportional to the maximum KL divergence between the policies: improve the surrogate while staying close in KL, and the true return is guaranteed to improve.

## Natural gradients

The KL divergence between nearby distributions is approximately a quadratic form, $\operatorname{KL}(\pi_\theta\,\|\,\pi_{\theta + \Delta})\approx\tfrac12\Delta^\top F\Delta$, where $F$ is the **Fisher information matrix**. Maximising the linearised objective subject to this quadratic constraint gives the **natural gradient** $F^{-1}\nabla J$ (Amari, 1998; Kakade, 2001). It is invariant to reparameterisation: whatever coordinates the policy is written in, the step changes the distribution in the same way.

For a single softmax distribution, the lab finds something striking. The vanilla gradient of expected reward with respect to the logits is $\pi\odot(r - \pi^\top r)$, which vanishes as the policy becomes confident (the softmax saturates). The natural gradient is $r - \bar r$, the centred rewards, independent of the current policy entirely: it never stalls. This is the information-geometric reason natural-gradient methods escape the plateaus that slow vanilla policy gradients.

:::check The softmax Fisher matrix is singular. Why, and why is this harmless?
Adding the same constant to every logit leaves the distribution unchanged, so the all-ones direction has zero Fisher information. Using the pseudo-inverse simply ignores that direction, which does not affect the policy.
:::

## TRPO

**Trust Region Policy Optimization** (Schulman et al., 2015) maximises the surrogate subject to an average KL constraint $\bar{\operatorname{KL}}(\pi_{\text{old}}\,\|\,\pi_\theta)\le\delta$. It computes the natural gradient direction with **conjugate gradients**, using Fisher-vector products so that $F$ is never formed, then runs a **backtracking line search** that halves the step until the KL constraint holds and the surrogate improves. TRPO was reliable on continuous control and Atari, but complex: second-order machinery, awkward with shared actor–critic networks or dropout.

## PPO

**Proximal Policy Optimization** (Schulman et al., 2017) gets most of TRPO's stability with first-order optimisation. With ratio $r_t(\theta) = \pi_\theta(a_t\mid s_t)/\pi_{\text{old}}(a_t\mid s_t)$, it maximises
$$L^{\text{CLIP}}(\theta) = \mathbb E_t\Big[\min\big(r_t\hat A_t,\ \operatorname{clip}(r_t, 1 - \varepsilon, 1 + \varepsilon)\hat A_t\big)\Big].$$
If an action had positive advantage, the objective stops rewarding increases of its probability once the ratio exceeds $1 + \varepsilon$; if negative, once it falls below $1 - \varepsilon$. The min makes it a pessimistic bound: moves in the harmful direction are never clipped away, so the gradient always pulls back from them. Because the objective stays sensible as the policy moves, PPO can safely take several epochs of minibatch SGD on each batch of data, which makes it far more sample-efficient than vanilla policy gradients.

PPO became the default deep RL algorithm, and the first RLHF systems (InstructGPT, the original ChatGPT) used it to fine-tune language models.

:::pitfall PPO is a family of implementation details
Engstrom et al. (2020) found that much of PPO's advantage over TRPO came from code-level choices, not the clipped objective: value-function clipping, reward and observation normalisation, orthogonal initialisation, learning-rate annealing, gradient clipping and advantage normalisation. Huang et al. (2022) catalogued 37 such details. When reproducing results, match the details, and report them.
:::

## Monitoring KL

Clipping does not bound the KL divergence; a policy can drift far through many small clipped updates. Practitioners monitor an estimate of KL between old and new policies and stop the epoch early if it exceeds a threshold. Given samples from $q$ and the ratio $r = p/q$, the obvious estimator $-\log r$ is unbiased but has high variance and is often negative. Schulman's $k_3 = (r - 1) - \log r$ is also unbiased (since $\mathbb E_q[r] = 1$), always non-negative, and lower in variance. It is now widely used, including as the KL penalty in language-model RL. The lab compares all three.

:::example Why clipping helps, in one number
Suppose an action has advantage $+2$ and PPO's update has already raised its probability by 50% (ratio 1.5). The unclipped objective would offer $3$ for pushing further; the clipped one offers $2.4$, a constant, so its gradient is zero. The update stops pushing that action and spends its effort elsewhere.
:::

## What the lab builds

You implement PPO's clipped objective and its gradient, checking it against finite differences and confirming that clipped samples give zero gradient only in the advantageous direction. You compare the three KL estimators on Gaussian samples, compute the softmax Fisher matrix and the natural gradient, and write a TRPO-style backtracking line search under a KL constraint.
