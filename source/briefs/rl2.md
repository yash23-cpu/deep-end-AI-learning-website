## Learning without a model

Dynamic programming needs the transition probabilities. An agent in the real world has only its own experience: sequences of states, actions and rewards. The methods of this module estimate value functions directly from such samples, with no model at all. They differ in one crucial choice: what to use as the target for an update.

## Monte Carlo: wait for the outcome

**Monte Carlo** methods run an episode to the end, compute the return $G_t$ that actually followed each visit to a state, and average. Since $v_\pi(s) = \mathbb E[G_t\mid S_t = s]$, the average of observed returns is an unbiased estimate, and by the law of large numbers it converges. **First-visit** Monte Carlo uses only the first occurrence of each state per episode, giving independent samples.

The return, however, sums many random rewards and transitions, so its variance can be large, and nothing can be learned until the episode ends, which rules out continuing tasks with no episodes at all.

## Temporal differences: learn a guess from a guess

**Temporal-difference** learning (Sutton, 1988) updates after every step, toward the one-step **bootstrapped** target:
$$V(S_t)\leftarrow V(S_t) + \alpha\big[\underbrace{R_{t+1} + \gamma V(S_{t+1}) - V(S_t)}_{\delta_t}\big].$$
The **TD error** $\delta_t$ compares what was predicted with a slightly better-informed prediction made one step later. TD uses its own current estimate $V(S_{t+1})$ inside the target, which introduces bias while estimates are wrong, but the target depends on only one random reward and transition, so its variance is much lower. On many problems TD learns faster than Monte Carlo; Sutton and Barto's random-walk example, which the lab reproduces, is the classic demonstration.

The exercises prove that the Monte Carlo error is a discounted sum of TD errors. **TD($\lambda$)** weights them by $(\gamma\lambda)^k$, interpolating continuously between the two, and the same idea returns as generalised advantage estimation in module 5.

:::check You drive home and estimate 30 minutes at departure. Ten minutes in, traffic is bad and you now estimate 35 more. What does TD learning do with the first estimate, and what does Monte Carlo do?
TD immediately moves the departure estimate toward $10 + 35 = 45$ minutes. Monte Carlo waits until you arrive and moves it toward the actual total. Sutton and Barto use this driving example to motivate TD.
:::

## Control: from values to actions

To improve behaviour without a model we need action values, since choosing an action from $V$ alone requires knowing where each action leads. Two algorithms define the field.

**SARSA** (named for the quintuple $S, A, R, S', A'$ it uses) updates toward the value of the action the agent will actually take next:
$$Q(S, A)\leftarrow Q(S, A) + \alpha\big[R + \gamma Q(S', A') - Q(S, A)\big].$$
It is **on-policy**: it learns the value of the policy it follows, exploration included, and with an $\varepsilon$-greedy policy whose $\varepsilon$ decays to zero it converges to the optimum.

**Q-learning** (Watkins, 1989) updates toward the best next action instead:
$$Q(S, A)\leftarrow Q(S, A) + \alpha\big[R + \gamma\max_{a'}Q(S', a') - Q(S, A)\big].$$
It is **off-policy**: whatever the behaviour policy does, the target is the value of acting greedily, so $Q$ converges to $q^*$ provided every state–action pair keeps being visited and step sizes decay appropriately (Watkins and Dayan, 1992). Off-policy learning is powerful: it can learn from old data, from demonstrations, or from another agent's behaviour.

## The cliff

Sutton and Barto's **cliff-walking** example makes the difference vivid, and the lab reproduces it. A 4×12 grid has a cliff along the bottom edge between start and goal; stepping into it costs $-100$ and sends the agent back to the start; every other step costs $-1$. With $\varepsilon = 0.1$ exploration:

* **Q-learning** learns the optimal path, hugging the cliff edge in 13 steps. But because it keeps exploring, it occasionally steps off, and its average return *during training* is poor.
* **SARSA** learns that, given its own random moves, walking along the edge is dangerous, and takes a safer path further from the cliff. Its training return is better, even though its greedy path is longer.

Neither is wrong; they answer different questions. Q-learning finds the best policy assuming perfect execution later; SARSA finds the best policy given how it will actually behave. In robotics, where exploration happens on real hardware, that difference matters.

:::pitfall Ties and initial values
With all action values initialised to zero and greedy selection that always picks the first maximum, an agent can loop forever choosing the same action. Break ties randomly. Optimistic initial values (say, all $Q$ above any achievable return) are a simple and surprisingly effective exploration trick, because every untried action looks better than tried ones.
:::

## Beyond one step

**n-step** methods bootstrap after $n$ rewards instead of one, again trading bias for variance. **Expected SARSA** replaces $Q(S', A')$ with its expectation under the policy, removing the variance due to the next action's selection; with a greedy target policy it is Q-learning. These variants matter in practice: modern deep RL agents almost all use multi-step returns.

:::example Dopamine as a TD error
Schultz, Dayan and Montague (1997) recorded dopamine neurons in monkeys. Before learning, the neurons fired when juice arrived. After a light reliably predicted juice, they fired at the light and not at the juice; when the predicted juice was withheld, their firing dipped at the expected time. This is exactly the behaviour of a TD error $\delta_t$: positive for unexpected reward, zero for predicted reward, negative for a missing one.
:::

## What the lab builds

You implement first-visit Monte Carlo and TD(0) prediction and check both against the random walk's known values, then write $\varepsilon$-greedy selection with random tie-breaking, SARSA, Q-learning and a greedy rollout, and reproduce the cliff-walking result: Q-learning's greedy path is optimal, SARSA's is safer, and SARSA earns more while learning.
