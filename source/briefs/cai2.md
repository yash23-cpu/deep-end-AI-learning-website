## Games as search against an adversary

In a two-player, zero-sum game of perfect information (chess, Go, checkers, tic-tac-toe), the other player is not part of a fixed environment: they choose moves to make you lose. Games were AI's first great benchmark, from Turing's hand-simulated chess program (1950) and Samuel's self-learning checkers player (1959) to Deep Blue (1997), Chinook's proof that checkers is a draw (2007), AlphaGo (2016) and AlphaZero (2017). The algorithms in this module, minimax, alpha-beta and Monte Carlo tree search, are still the core of every game engine, and MCTS reappears in modern work on planning and reasoning with language models.

## Minimax

Call the players MAX and MIN, and let the utility of a terminal position be its value to MAX ($+1$ win, $0$ draw, $-1$ loss). The **minimax value** of a position is
$$\text{MM}(s) = \begin{cases}\text{utility}(s) & s\text{ terminal}\\ \max_a\text{MM}(\text{result}(s, a)) & \text{MAX to move}\\ \min_a\text{MM}(\text{result}(s, a)) & \text{MIN to move.}\end{cases}$$
It is the outcome under optimal play by both sides, and the move achieving it is optimal for MAX *against an optimal opponent*. Against a weak opponent, other moves may win more often, which is where expectimax and opponent modelling come in.

Minimax explores the whole game tree: $O(b^m)$ time for branching factor $b$ and depth $m$. For tic-tac-toe that is fine: the full tree has 549,946 nodes, and its value is a draw. For chess, with $b\approx35$ and games of about 80 plies, it is about $10^{123}$, so engines search to a limited depth and apply an **evaluation function** that estimates the value of non-terminal positions: material, mobility, king safety, or, since AlphaZero and NNUE, a neural network.

## Alpha-beta pruning

Many branches can't affect the decision. Alpha-beta search carries two bounds: $\alpha$, the best value MAX can already guarantee on the path to the root, and $\beta$, the best value MIN can guarantee. If a MIN node finds a reply with value $\le\alpha$, MAX will never allow this position, so its remaining children can be skipped (and symmetrically for MAX nodes with values $\ge\beta$).

:::example One cut
MAX has two moves. The first leads to a MIN node whose children are worth 3, 12 and 8, so it is worth 3, and now $\alpha = 3$. The second leads to a MIN node whose first child is worth 2. That MIN node is worth at most 2, which is less than the 3 MAX already has, so its other children need not be examined, whatever they are. The decision is unchanged, and the pruned subtrees might have been enormous.
:::

Alpha-beta returns exactly the minimax value at the root. Its savings depend on **move ordering**. With perfect ordering (the best move examined first everywhere), it examines about $O(b^{m/2})$ nodes, effectively doubling the searchable depth for the same effort; with random ordering, about $O(b^{3m/4})$. Engines get good ordering from iterative deepening (the previous iteration's best move is tried first), killer moves and history heuristics, and use **transposition tables** to recognise positions reached by different move orders. On tic-tac-toe, even plain left-to-right ordering cuts the 549,946 nodes to under 20,000.

:::check Why can't alpha-beta prune anything when every leaf has the same value?
Pruning needs strict evidence that a branch is worse than an alternative. When all values are equal, a MIN node's first child ties $\alpha$ rather than falling below it. Implementations that cut on $\alpha\ge\beta$ (non-strict) do prune ties, which is still correct for the root's value, because a tied branch cannot change it.
:::

## Chance: expectimax

When dice or cards are involved, add **chance nodes** whose value is the probability-weighted average of their children. The resulting expectiminimax computes optimal play in expectation. Unlike minimax, it is sensitive to the *scale* of the evaluation function, not just its ordering: a transformation that preserves the order of outcomes can change the best move, because averages are not preserved. TD-Gammon (Tesauro, 1992) combined a shallow expectiminimax search with a neural evaluation trained by self-play, and reached world-class backgammon decades before AlphaGo.

## Monte Carlo tree search

For Go, with $b\approx250$ and no good handcrafted evaluation, minimax-style search failed for decades. **Monte Carlo tree search** (Coulom, 2006; Kocsis and Szepesvári, 2006) estimates values by *simulation* instead, growing an asymmetric tree towards the most promising lines. Each iteration has four steps:

1. **Selection.** From the root, descend the existing tree by choosing at each node the child maximising the **UCT** score
$$\frac{W_i}{N_i} + c\sqrt{\frac{\ln N}{N_i}},$$
where $W_i/N_i$ is the child's average result (from the perspective of the player choosing), $N_i$ its visit count and $N$ the parent's.
2. **Expansion.** Add one new child node.
3. **Simulation.** Play random moves (a *rollout*) from there to the end of the game.
4. **Backpropagation.** Add the result to the statistics of every node on the path.

Finally, play the root move with the most visits. The UCT formula is the **UCB1** rule from multi-armed bandits (DE 104 previewed it): the first term exploits moves that have done well, the second explores moves tried rarely. Kocsis and Szepesvári proved that UCT's value estimates converge to the minimax values as the number of iterations grows.

**AlphaGo and AlphaZero** replaced the random rollouts with a learned value network and biased the selection with a learned policy network (the PUCT rule), then trained both networks by self-play on the search's own output. The search improves the policy, and the improved policy improves the search: a policy-improvement loop that you will meet again in the reinforcement learning course. MuZero (2020) went further and learned the model of the game itself.

:::pitfall MCTS is not minimax
MCTS converges to the minimax value, but with a finite budget it estimates *average* outcomes under its current tree policy, and it can miss narrow tactical traps, where only one precise reply refutes an attractive move, that a full-width alpha-beta search finds immediately. That is why strong chess engines stayed with alpha-beta until neural networks supplied evaluations good enough to make MCTS competitive.
:::

## In the lab

You will write the rules of tic-tac-toe, minimax with a node count (which must reproduce the famous 549,946), alpha-beta with the same values on random positions and a tenth of the nodes, and a UCT Monte Carlo tree search that must find winning moves and block threats from simulation alone.
