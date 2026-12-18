## Models again

Module 1 planned with a known model; modules 2 to 6 learned without one. Model-free deep RL is general but profligate: DQN needed hundreds of millions of frames. **Model-based** RL learns or is given a model of the environment and uses it to plan, trading computation for experience. The most spectacular results in the field's history, from TD-Gammon's successors to AlphaGo and MuZero, combine learning with search.

## Dyna: learning, planning and acting as one loop

Sutton's **Dyna** architecture (1991) unifies them. After each real step, the agent (1) updates its value function from the real transition, as in Q-learning, (2) updates a model with what it observed, and (3) performs $n$ extra Q-learning updates on transitions *simulated* from the model. Planning and learning are the same operation applied to different sources of experience.

With a deterministic model that simply memorises observed transitions, Dyna-Q on a maze propagates the goal's value backward through the whole explored state space between real steps, so the agent finds a short path in a few episodes rather than dozens. The lab measures this. The cost is computation per real step, and the dependency on the model being right: if the environment changes (a shortcut opens), a memorised model is confidently wrong, which **Dyna-Q+** addresses with a bonus for transitions not tried recently.

:::check Dyna-Q does 50 planning updates per real step. Why does that speed up learning in a maze, where each real step reveals only one transition?
At the start, only the transition into the goal has nonzero reward. Without planning, that value creeps back one state per episode. With planning, the model replays every known transition many times between real steps, so the value propagates back along the whole known path at once.
:::

## Monte Carlo tree search

For games with huge state spaces, planning must focus on the states reachable from the current one. **Monte Carlo tree search** builds a search tree incrementally from the root, by repeating four steps:

1. **Selection.** Descend from the root, at each node choosing a child by a bandit rule that balances exploiting good moves with exploring under-tried ones.
2. **Expansion.** Add a new node when the descent leaves the tree.
3. **Evaluation.** Estimate the new node's value, originally by a random **rollout** to the end of the game.
4. **Backup.** Propagate the result up the path, updating visit counts and value estimates, from each player's perspective in turn.

**UCT** (Kocsis and Szepesvári, 2006) uses UCB1 (module 3) for selection, treating each node as a bandit, and proved convergence to the minimax value. After the simulation budget is spent, the most visited child is played. MCTS needs no evaluation function and no domain knowledge beyond the rules, and it transformed computer Go in 2006–2008 from beginner to strong amateur. The lab runs it on Nim, where it discovers, without being told, the winning strategy that the exercises prove.

## AlphaGo Zero and AlphaZero

**AlphaGo** (2016) beat Lee Sedol with MCTS guided by networks trained partly on human games. **AlphaGo Zero** (Silver et al., 2017) learned from self-play alone and beat it 100–0. Its loop is policy iteration with search:

* A single network outputs a **policy prior** $p(a\mid s)$ and a **value** $v(s)$.
* MCTS replaces rollouts with the value network, and selects moves by **PUCT**:
$$a^* = \arg\max_a\ Q(s, a) + c\,P(s, a)\frac{\sqrt{N(s)}}{1 + N(s, a)},$$
which explores moves the prior favours until visit counts accumulate.
* The search's visit-count distribution is a better policy than the raw prior (**policy improvement**). The network is trained to predict these visit distributions and the eventual game result (**policy evaluation**).

**AlphaZero** (2017) applied the same algorithm, unchanged, to chess and shogi, beating the strongest existing programs after hours of self-play. The conceptual lesson extends well beyond games: search turns a decent policy into a better one, and learning distils the better one back into the network. "Search plus learning" reappears in reasoning models (DE 502), where sampling many solutions and training on the verified ones is the same loop.

:::pitfall Perfect models are rare
AlphaZero's model is the game's rules: exact and free. In robotics, dialogue or markets, a learned model's errors compound over a planning horizon, and a planner will actively seek out states where the model is wrong in its favour, exploiting the model the way a policy exploits a reward. Short horizons, ensembles of models to measure uncertainty, and penalties for leaving the data's support are the usual defences.
:::

## Learned models: MuZero

**MuZero** (Schrittwieser et al., 2020) removed the rules. It learns a model in an abstract latent space that predicts only what planning needs, rewards, values and policies, not observations. Its MCTS runs entirely inside the learned model. It matched AlphaZero in Go, chess and shogi and set a new state of the art on Atari. **Dreamer** (Hafner et al.) instead learns a world model that does predict observations and trains an actor–critic on imagined trajectories, and its third version mastered a wide range of domains with fixed hyperparameters, including collecting diamonds in Minecraft from scratch.

## Offline reinforcement learning

Sometimes no interaction is possible at all: medical treatment records, logged recommendations, driving data. **Offline RL** learns a policy from a fixed dataset. The core difficulty is **distributional shift**: a Q-function trained on the data will extrapolate, often optimistically, for actions the data never tried, and maximisation finds exactly those errors. Methods such as conservative Q-learning penalise values of unseen actions; others constrain the policy to stay near the data's behaviour (Levine et al., 2020, survey the field). The same tension, between improving on the data and trusting estimates only where data exists, is central to RL from human feedback, where the "dataset" is human preference comparisons.

:::example Evaluating RL honestly
Agarwal et al. (2021) showed that many published deep RL improvements disappear under proper statistics: results reported over 3–5 seeds with point estimates are noisy enough that rankings flip. They recommend interquartile means, bootstrap confidence intervals, and performance profiles across tasks. Henderson et al. (2018) showed that even random seeds and codebases can change conclusions. The course project asks you to report this way.
:::

## What the lab builds

You implement Dyna-Q with a memorised model and measure how much planning speeds up learning in a maze, write the PUCT selection rule, and implement UCT with random rollouts for Nim, checking that from every winnable position it finds the move leaving a multiple of four.
