## Learning from consequences

Reinforcement learning studies an **agent** interacting with an **environment** over time. At each step it observes a state, takes an action, and receives a reward and a new state. Nobody tells it which action was right. It must discover, by trying, which behaviour leads to the most reward over the long run, and it must cope with **delayed credit**: a chess move's value may only become clear thirty moves later. This is the problem that animals solve, that control engineers have studied since the 1950s, and that produced the first superhuman game players and, more recently, the reasoning abilities of language models.

## Markov decision processes

The standard formalism is the **Markov decision process** (MDP): a set of states $\mathcal S$, actions $\mathcal A$, transition probabilities $P(s'\mid s, a)$, expected rewards $R(s, a)$, and a **discount factor** $\gamma\in[0, 1)$. The **Markov property** says the future depends on the past only through the current state, which is a modelling choice: if it fails, enlarge the state (for example, stack recent frames, as DQN did with Atari).

A **policy** $\pi(a\mid s)$ maps states to action probabilities. The **return** from time $t$ is the discounted sum of future rewards, $G_t = \sum_{k\ge0}\gamma^kR_{t+k+1}$. Discounting keeps infinite sums finite and expresses a preference for sooner rewards; $1/(1 - \gamma)$ is a rough effective horizon. The goal is a policy that maximises expected return.

## Value functions and the Bellman equations

The **state-value function** $v_\pi(s) = \mathbb E_\pi[G_t\mid S_t = s]$ and the **action-value function** $q_\pi(s, a) = \mathbb E_\pi[G_t\mid S_t = s, A_t = a]$ measure how good it is to be somewhere, or to do something there, when following $\pi$. Because the return is the first reward plus the discounted return from the next state, values satisfy a recursive consistency condition, the **Bellman expectation equation**:
$$v_\pi(s) = \sum_a\pi(a\mid s)\Big[R(s, a) + \gamma\sum_{s'}P(s'\mid s, a)v_\pi(s')\Big].$$
For a finite MDP this is a linear system, $v_\pi = r_\pi + \gamma P_\pi v_\pi$, solvable as $v_\pi = (I - \gamma P_\pi)^{-1}r_\pi$. The **optimal** value function satisfies the **Bellman optimality equation**, with a max in place of the average over the policy:
$$v^*(s) = \max_a\Big[R(s, a) + \gamma\sum_{s'}P(s'\mid s, a)v^*(s')\Big].$$
Once $v^*$ (or $q^*$) is known, acting greedily with respect to it is optimal. Every finite discounted MDP has a deterministic optimal policy.

:::check Why does the optimality equation not have a closed-form solution like the expectation equation?
The max makes it nonlinear. It is solved iteratively, by value iteration or policy iteration, or as a linear programme.
:::

## Dynamic programming

When $P$ and $R$ are known, **dynamic programming** (Bellman, 1957) computes optimal policies exactly. Two algorithms dominate.

**Value iteration** applies the optimality operator repeatedly: $v_{k+1} = Tv_k$. The proof in the exercises shows $T$ is a **$\gamma$-contraction** in the max norm, so by the Banach fixed-point theorem the iterates converge geometrically to the unique fixed point $v^*$, from any start. Each iteration is cheap; many may be needed when $\gamma$ is close to 1.

**Policy iteration** alternates **policy evaluation** (solve the linear system for $v_\pi$) and **policy improvement** (act greedily with respect to $q_\pi$). The **policy improvement theorem** guarantees each new policy is at least as good everywhere, and strictly better somewhere unless already optimal. Since there are finitely many deterministic policies, it terminates, usually in a handful of iterations, each more expensive. Between the two lies **generalised policy iteration**: any interleaving of partial evaluation and partial improvement converges. Almost every RL algorithm in this course is a sampled, approximate instance of this pattern.

:::example A gridworld by hand
In a 4×4 grid with a goal in one corner and reward $-1$ per step, the optimal value of each square is $-(d - 1)$, where $d$ is its distance to the goal (in the lab's convention the final step into the goal is free). Value iteration discovers this one ring at a time: after $k$ iterations, the squares within $k$ steps of the goal have their correct values. Add a pit and slippery moves, and the optimal policy starts to give the pit a wide berth, trading path length for safety. The lab checks both.
:::

## Why this is not the end of the story

Dynamic programming needs the full model and sweeps over every state. Backgammon has about $10^{20}$ states, Go about $10^{170}$, and a robot's state is continuous. Real problems also rarely come with $P$ written down. The rest of the course relaxes these requirements one at a time: learning from sampled experience without a model (module 2), exploring to gather that experience (module 3), approximating values with functions instead of tables (module 4), optimising policies directly (modules 5 and 6), and using models and search again, but learned and sampled (module 7).

:::pitfall Reward is not intent
The agent optimises exactly the reward you specify, not what you meant. A boat-racing agent that circles forever collecting respawning bonus targets instead of finishing the race, a well-known example from OpenAI in 2016, did exactly what its reward asked. **Reward hacking** of this kind is a central problem in aligning language models trained with learned rewards (DE 502 and DE 506).
:::

## Connections

The Bellman equation is the discrete-time form of the Hamilton–Jacobi–Bellman equation of optimal control, and value iteration is the same backward induction used to price American options in finance and to solve finite games. In neuroscience, the firing of dopamine neurons closely tracks the temporal-difference error of the next module, one of the most celebrated correspondences between an algorithm and the brain (Schultz, Dayan and Montague, 1997).

## What the lab builds

You implement exact policy evaluation, Bellman backups, value iteration and policy iteration on arbitrary finite MDPs, verify the contraction property numerically, check that no random policy beats the computed optimum, and build a gridworld with pits and slippery moves whose optimal policy you can reason about by hand.
