## The exploration–exploitation dilemma

An agent that always takes the action that currently looks best may never discover a better one. An agent that keeps trying alternatives wastes reward on actions it already knows are poor. Balancing the two is the **exploration–exploitation** dilemma, and it is cleanest to study with all the other difficulties of RL removed: one state, $K$ actions, each with an unknown reward distribution. This is the **multi-armed bandit**, named after a row of slot machines.

Bandits are not just a toy. They run A/B tests that adapt as data comes in, choose which news article or advertisement to show, allocate patients in adaptive clinical trials, and tune hyperparameters. And their algorithms reappear inside full RL: UCB inside Monte Carlo tree search (module 7), posterior sampling as a principled exploration strategy for MDPs.

## Measuring performance: regret

Let $\mu^* = \max_a\mu_a$ and $\Delta_a = \mu^* - \mu_a$ be the **gap** of arm $a$. The **regret** after $T$ rounds is the expected reward lost relative to always playing the best arm:
$$\mathcal R_T = T\mu^* - \mathbb E\Big[\sum_{t=1}^TR_t\Big] = \sum_a\Delta_a\,\mathbb E[N_a(T)],$$
where $N_a(T)$ counts the pulls of arm $a$. Good algorithms have regret that grows **sublinearly**, so the average loss per round goes to zero.

**Lai and Robbins** (1985) proved that no reasonable algorithm can do better than logarithmic regret: each suboptimal arm must be pulled at least about $\ln T/\operatorname{KL}(\mu_a, \mu^*)$ times, because that many samples are needed to be confident it is worse. The best algorithms match this bound.

## Epsilon-greedy

Play the empirically best arm, but with probability $\varepsilon$ pick an arm uniformly at random. It is simple and often adequate, but with a fixed $\varepsilon$ it explores forever at the same rate, so regret grows **linearly**: a constant fraction of rounds is spent on arms known to be bad. Decaying $\varepsilon$ fixes this in principle but needs tuning to the problem's gaps, which are unknown.

## Optimism in the face of uncertainty

**UCB1** (Auer, Cesa-Bianchi and Fischer, 2002) plays the arm with the highest **upper confidence bound**:
$$a_t = \arg\max_a\ \bar x_a + \sqrt{\frac{2\ln t}{N_a}}.$$
The bonus is large for arms tried rarely and shrinks as they are pulled. Either an arm's bound is high because its mean is genuinely high (exploit), or because it is uncertain (explore), and in both cases pulling it is sensible. Hoeffding's inequality, in the exercise proof, shows the true mean exceeds the bound with probability at most $t^{-4}$, and this gives regret $O\big(\sum_{a:\Delta_a>0}\ln T/\Delta_a\big)$, logarithmic as Lai and Robbins require.

The principle, **optimism in the face of uncertainty**, generalises: act as if the world is as good as is plausibly consistent with your data. If you are right, you gain reward; if wrong, you learn quickly that you were wrong.

:::check An arm has been pulled 1,000 times with mean 0.5, another 10 times with mean 0.45, at round 2,000. Which does UCB1 pull?
The bonuses are $\sqrt{2\ln2000/1000}\approx0.12$ and $\sqrt{2\ln2000/10}\approx1.23$, so the indices are about 0.62 and 1.68. It pulls the rarely tried arm.
:::

## Posterior sampling

**Thompson sampling** (Thompson, 1933, the oldest bandit algorithm) is Bayesian. Maintain a posterior over each arm's mean; each round, draw one sample from each posterior and play the arm whose sample is largest. For Bernoulli rewards with Beta priors this takes two counters per arm: Beta($1 + $successes, $1 + $failures).

Each arm is played with exactly the posterior probability that it is the best one. Arms that are clearly bad are almost never sampled high; arms with wide posteriors sometimes are. Thompson sampling matches the Lai–Robbins bound for Bernoulli bandits, handles delayed feedback gracefully, and often outperforms UCB in practice, as in the lab. Its weakness is that it needs a tractable posterior, which is easy for simple reward models and hard for deep networks.

:::pitfall Bandit regret bounds assume stationarity
If arm means drift (user preferences change, a model is retrained), confidence bounds built from all past data become overconfident. Discounted or sliding-window variants of UCB and Thompson sampling forget old data on purpose.
:::

## From bandits to full RL

In an MDP, exploration is harder: a reward may be many steps away, so the agent must explore *deliberately*, not just randomise its next action. Epsilon-greedy explores in a random walk, which in a long corridor takes time exponential in its length to reach the end. Approaches that scale include count-based bonuses (reward for visiting rare states), extended to images by **pseudo-counts** from density models (Bellemare et al., 2016) and by **random network distillation**, which rewards states where a network fails to predict a fixed random network's output. These took deep RL agents through Montezuma's Revenge, an Atari game where random exploration almost never scores a single point.

:::example A/B testing as a bandit
A classical A/B test splits traffic evenly for a fixed period and then picks a winner, paying full regret on the losing variant throughout. A Thompson-sampling allocation shifts traffic toward the better variant as evidence accumulates. The cost is that the final estimate of the losing variant is less precise, a real trade-off between earning and learning that statisticians and product teams must decide consciously.
:::

## What the lab builds

You implement epsilon-greedy, UCB1 and Beta–Bernoulli Thompson sampling, compute cumulative regret, and measure on a four-armed problem that fixed-$\varepsilon$ exploration pays linear regret while Thompson sampling's grows sublinearly and is lowest of the three.
