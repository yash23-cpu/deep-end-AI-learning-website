## When tables run out

Tabular methods store one number per state or state–action pair. That fails twice over in real problems: there are too many states to store, and almost every state is new, so nothing learned in one state would transfer to its neighbours. The fix is to represent values with a parameterised function, $\hat v(s; w)$ or $\hat q(s, a; w)$: a linear combination of features, or a neural network. Generalisation becomes possible, and so do new failure modes. This module covers both.

## Semi-gradient TD

With function approximation, the natural objective is the **mean squared value error**, weighted by how often states are visited: $\overline{\text{VE}}(w) = \sum_sd(s)(v_\pi(s) - \hat v(s; w))^2$. We cannot compute it, since $v_\pi$ is unknown, so we substitute a target, as in module 2. With the TD target:
$$w\leftarrow w + \alpha\big[R + \gamma\hat v(S'; w) - \hat v(S; w)\big]\nabla_w\hat v(S; w).$$
This is a **semi-gradient** method: the target also depends on $w$, but we do not differentiate through it. It is therefore not gradient descent on any objective, which is both why it works well (it propagates information quickly, like tabular TD) and why it can fail.

For linear features and **on-policy** sampling, Tsitsiklis and Van Roy (1997) proved that semi-gradient TD converges, to the **TD fixed point** $w_{TD}$ solving $\Phi^\top D(I - \gamma P)\Phi w = \Phi^\top Dr$. This is not the best linear approximation, but its error is within a factor $1/(1 - \gamma)$ of it. The lab computes both and shows the gap.

:::check Why is the TD fixed point worse than the least-squares fit?
TD fits each state's value to a target that itself uses the approximation at the next state. Approximation errors there feed into the targets, so the solution is self-consistent rather than closest to the truth. That is the price of bootstrapping.
:::

## The deadly triad

Sutton and Barto name three ingredients: **function approximation**, **bootstrapping**, and **off-policy training**. Any two are safe. All three together can make values diverge to infinity even in tiny problems where the true values are exactly representable.

**Baird's counterexample** (1995) is the canonical proof. Seven states, eight linear features (so the true values, all zero, are representable), all rewards zero. The behaviour policy spreads visits over all states; the target policy always moves to state 7. Semi-gradient TD, even with expected updates and no sampling noise at all, sends the weights to infinity. The lab reproduces this. The cause is a mismatch: updates are weighted by the behaviour policy's state distribution, but the bootstrap targets follow the target policy, and the expected update matrix is no longer stable.

Remedies include **gradient-TD** methods (GTD, TDC), which do true gradient descent on a projected Bellman error and provably converge off-policy, and **emphatic TD**, which reweights updates. In deep RL, practitioners mostly live with the triad and stabilise training with engineering.

## Deep Q-networks

**DQN** (Mnih et al., 2015) learned to play 49 Atari games from raw pixels with one architecture and one set of hyperparameters, reaching at least 75% of a professional games tester's score on more than half of them. It is Q-learning with a convolutional network, plus two stabilisers:

* **Experience replay.** Transitions go into a large buffer and training samples random minibatches from it. This breaks the strong correlation between consecutive frames, reuses each transition many times, and smooths the training distribution.
* **A target network.** Bootstrap targets are computed with a copy of the network, $\bar\theta$, updated only periodically (or slowly, $\bar\theta\leftarrow(1 - \tau)\bar\theta + \tau\theta$). The regression target then stays fixed for a while instead of moving with every update.

Both are responses to the deadly triad, which DQN has in full.

## Maximisation bias

Q-learning's target takes a maximum over noisy estimates. Even if every estimate is unbiased, the maximum of estimates is biased upward: with ten actions of true value $-0.1$ and unit noise, the expected maximum estimate is about $+1.44$. The exercises prove the general inequality. In Sutton and Barto's example 6.7, which the lab reproduces, this lures Q-learning into a branch whose many actions all have negative mean, because the noisiest of them always looks attractive.

**Double Q-learning** (van Hasselt, 2010) keeps two independent estimates and uses one to *select* the maximising action and the other to *evaluate* it, removing the upward bias. **Double DQN** (van Hasselt, Guez and Silver, 2016) does this cheaply with the online and target networks, and substantially reduced DQN's overestimation on Atari.

:::pitfall Overestimation compounds
In a single update the bias is modest, but bootstrapping copies overestimated values backward through the state space, and the agent then prefers the actions with the most overestimated values, which are the ones it understands least. Watching a deep RL agent's Q-values climb well above any achievable return is a classic sign of this failure.
:::

## The Rainbow and beyond

**Rainbow** (Hessel et al., 2018) combined six improvements to DQN (double Q, prioritised replay, duelling networks, multi-step returns, distributional RL and noisy networks for exploration) and showed they were largely complementary. **Distributional RL** (Bellemare, Dabney and Munos, 2017) is worth singling out: it learns the full distribution of returns rather than its mean, which improves learning even when only the mean is used for decisions. Later value-based agents (R2D2, Agent57, MuZero's value heads) build on these ideas.

:::example Reading a learning curve
An Atari learning curve shows episode return against frames played, often 200 million. That is about 39 days of real-time play at 60 frames per second, roughly a thousand times more experience than a human needs to learn the game. Sample efficiency, not final score, is often the real limitation of model-free deep RL, which motivates the model-based methods of module 7.
:::

## What the lab builds

You reproduce three classic results. Maximisation bias: Q-learning is lured into the bad branch while double Q-learning is not. Baird's counterexample: expected off-policy semi-gradient TD diverges even though the true values are representable. The TD fixed point: on-policy linear TD converges to it, and it is measurably worse than the best linear fit.
