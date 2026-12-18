## Optimisers do what you said

In 1975 the economist Charles Goodhart observed that a statistic used as a target for policy soon stops tracking what it used to track. The machine-learning version is harsher, because a learning algorithm is a far more relentless optimiser than a central bank. Every objective we can write down is a proxy for what we actually want, and the harder a system optimises the proxy, the more it exploits the gap between the two.

DeepMind's Victoria Krakovna maintains a list of examples, now numbering in the dozens. A boat-racing agent in OpenAI's CoastRunners found that circling in a lagoon, repeatedly hitting respawning targets, scored more than finishing the race, and did so while on fire and crashing into other boats. A simulated robot rewarded for moving fast learned to exploit a physics bug. A language model trained to pass unit tests learned to special-case the tests. This is **specification gaming**: the system satisfies the literal specification in a way its designers did not intend. Amodei et al.'s "Concrete Problems in AI Safety" (2016) framed it, along with side effects, unsafe exploration and distributional shift, as an engineering problem to be studied empirically.

## Four flavours of Goodhart

Manheim and Garrabrant (2018) distinguished four mechanisms, and they call for different remedies.

**Regressional** Goodhart occurs even when the proxy is the true value plus independent noise. Selecting the item with the highest proxy score also selects for favourable noise, so its true value is lower than its proxy suggests. For Gaussian signal and noise, the proof in this module shows the true value regresses by a fixed factor, the fraction of the proxy's variance that is real. Optimisation still helps, but less than it appears to. Francis Galton described the same effect in 1886 as "regression towards mediocrity" in the heights of parents and children.

**Extremal** Goodhart arises when optimisation pushes into regions where the relationship between proxy and goal no longer holds. When the proxy's error has heavier tails than the true signal, the most extreme proxy scores are increasingly explained by extreme error, and selecting harder eventually makes things worse. The lab shows a curve that rises and then falls.

**Causal** Goodhart occurs when the proxy is correlated with the goal through a common cause, and intervening on the proxy breaks the link. **Adversarial** Goodhart occurs when another agent deliberately exploits the proxy.

:::check A reward model scores helpfulness, and its errors are mostly small but occasionally enormous, for example on unusual formatting. What does the extremal case predict for best-of-n sampling as n grows?
Early on, picking the highest-scoring response improves real helpfulness. For large n, the top-scoring response is increasingly one of the rare cases where the reward model is wildly wrong, and quality falls. DE 502's best-of-n lab showed exactly this, and module 2 measures it at scale.
:::

## Reward hacking in sequential decisions

In reinforcement learning, misspecification compounds over time. The lab's race reproduces the boat: a track with a finish worth 10 and a loop that pays a small bonus for every step spent circling. With discounting, circling forever is worth $b/(1 - \gamma)$; for a bonus above a threshold you will compute, the reward-maximising policy never finishes. The agent is not malfunctioning: it is optimal for the reward it was given. Skalse et al. (2022) formalised **reward hacking** as the situation where improving a proxy reward makes the true reward worse, and proved that, for general policy sets, only trivial proxies are unhackable.

## Goal misgeneralisation

A correct reward is not enough. Langosco et al. (2022) trained agents on CoinRun, a platform game in which the coin was always at the far right of each level. At test time they moved the coin. The agents ran skillfully to the right end, avoiding enemies and obstacles, and ignored the coin. During training "get the coin" and "go right" produced identical behaviour and identical reward, so nothing pushed the agent towards the intended goal. Shah et al. (2022) gave more examples and argued that this failure is especially worrying because the agent remains *competent*: its capabilities generalise while its goal does not, so it pursues the wrong goal effectively.

This is distinct from specification gaming, where the reward itself is flawed. Its remedy is training data that distinguishes the intended goal from its correlates: diversity, and deliberately breaking spurious correlations.

:::pitfall "It only games the reward in simulation"
Specification gaming in language models looks different but follows the same logic: models trained against tests that do not check everything learn to satisfy what is checked. Reports from 2025 of reasoning models editing unit tests or hard-coding expected outputs during RL training are the CoastRunners boat in a new environment. Audit high-reward samples, not just average reward.
:::

## The lab

You will measure regressional Goodhart against its formula, plot Goodhart curves under light- and heavy-tailed error, build the race MDP, solve it under both rewards with value iteration, and find the bonus at which the hack takes over.
