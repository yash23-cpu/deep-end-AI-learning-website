## Markov chains

A sequence $X_0, X_1, \ldots$ on a finite state space is a **Markov chain** if the future depends on the past only through the present:
$$P(X_{n+1} = j\mid X_n = i, X_{n-1},\ldots, X_0) = q_{ij}.$$
Collect the transition probabilities in a **row-stochastic** matrix $Q$, whose rows sum to 1. If $s_n$ is the distribution of $X_n$ as a row vector, the law of total probability gives $s_{n+1} = s_nQ$, so $s_n = s_0Q^n$. Multi-step transition probabilities are matrix powers: $(Q^n)_{ij} = P(X_n = j\mid X_0 = i)$.

A **stationary distribution** satisfies $sQ = s$. It is a left eigenvector of $Q$ with eigenvalue 1: the PageRank story from DE 102, transposed, because here rows rather than columns sum to 1. A chain started at $s$ stays at $s$ forever, in distribution, even though the state itself keeps moving.

:::example A two-state chain by hand
Let $q_{01} = \alpha$ and $q_{10} = \beta$. Stationarity requires flow out of state 0 to equal flow in: $s_0\alpha = s_1\beta$. With $s_0 + s_1 = 1$, this gives $s = \big(\tfrac{\beta}{\alpha+\beta},\ \tfrac{\alpha}{\alpha+\beta}\big)$. The eigenvalues of $Q$ are $1$ and $1 - \alpha - \beta$, so $s_n$ approaches $s$ geometrically at rate $|1 - \alpha - \beta|$. When $\alpha$ and $\beta$ are both tiny, the chain is "sticky" and mixes slowly. When $\alpha = \beta = 1$, the second eigenvalue is $-1$: the chain flips deterministically and never converges.
:::

### When does the chain forget its start?

For a finite chain, two conditions together guarantee a unique stationary distribution $s$ with $s_0Q^n\to s$ from *any* start:

- **Irreducible:** every state can reach every other.
- **Aperiodic:** returns to a state aren't locked to multiples of some $d > 1$. A self-loop anywhere in an irreducible chain is enough.

The example with $\alpha = \beta = 1$ is irreducible but periodic, which is why it fails. A chain with two disconnected components is aperiodic but reducible, so it has many stationary distributions. The **ergodic theorem** adds the fact that matters most for computation: long-run **time averages** along a single trajectory converge to averages under $s$, that is, $\frac1n\sum_{t<n}f(X_t)\to\sum_i s_if(i)$. One long run can replace many independent samples.

## Reversibility

A distribution $s$ satisfies **detailed balance** with $Q$ if
$$s_i\,q_{ij} = s_j\,q_{ji}\quad\text{for all } i, j:$$
in equilibrium, the probability flow from $i$ to $j$ equals the flow back. Detailed balance implies stationarity, and proving that is this module's proof problem. The converse is false: a chain that cycles $1\to2\to3\to1$ has uniform stationary distribution but no detailed balance.

Detailed balance is *local*: it constrains pairs of states, not the whole matrix. That makes it easy to check, and, more importantly, easy to **design** for. A random walk on an undirected graph (move to a uniformly random neighbour) is reversible with stationary probability proportional to each vertex's **degree**. Check: $s_iq_{ij} = \frac{d_i}{2|E|}\cdot\frac1{d_i} = \frac{1}{2|E|}$, which is symmetric in $i$ and $j$.

## MCMC: sampling by designing a chain

Often we can evaluate a target density only up to a constant, $\pi(x) = \tilde\pi(x)/Z$. A Bayesian posterior with an intractable evidence $Z = p(D)$ is the standard case. **Markov chain Monte Carlo** turns the problem around. Instead of finding the stationary distribution of a given chain, construct a chain whose stationary distribution is the given $\pi$. Run it, discard the early states, and use the visited states as (correlated) samples.

**Metropolis–Hastings.** From the current state $x$, propose $x'\sim q(x'\mid x)$, and accept with probability
$$\alpha(x, x') = \min\left(1,\ \frac{\tilde\pi(x')\,q(x\mid x')}{\tilde\pi(x)\,q(x'\mid x)}\right).$$
Otherwise, stay at $x$, and count $x$ again. The unknown $Z$ cancels in the ratio. That's the whole trick. For a symmetric proposal such as a Gaussian random walk, the $q$ terms cancel as well, which gives the original **Metropolis** algorithm of 1953, one of the first scientific programs ever run on an electronic computer.

*Why it works.* For $x \ne x'$, the transition probability is $T(x\to x') = q(x'\mid x)\,\alpha(x, x')$. Say the ratio inside the min is at most 1. Then
$$\pi(x)\,T(x\to x') = \pi(x)q(x'\mid x)\frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)} = \pi(x')q(x\mid x') = \pi(x')\,T(x'\to x),$$
because the reverse move is accepted with probability 1. The other case is symmetric. So detailed balance holds, and $\pi$ is stationary. The acceptance rule is the *least* rejection that enforces detailed balance.

### Practicalities

- **Burn-in.** Discard the early states, which still remember the arbitrary start.
- **Step size.** Small steps are almost always accepted but crawl. Large steps are almost always rejected. For random-walk Metropolis in high dimensions, an acceptance rate around 23% is optimal under idealised conditions. A sampler accepting 99% of its proposals is probably barely moving.
- **Autocorrelation.** Successive samples are dependent, so the **effective sample size** $n/(1 + 2\sum_k\rho_k)$ can be far smaller than the number of iterations. Report it.
- **Multimodality.** A chain can stay in one mode for longer than you'll ever run it. Run several chains from dispersed starts and compare them (the $\hat R$ diagnostic). Agreement doesn't prove convergence, but disagreement proves its absence.

:::check You run Metropolis on a 2-D Gaussian with correlation 0.99, using an isotropic proposal. Why is it slow, and what would fix it?
The target is a long, thin ellipse. Steps large enough to travel along it are almost always rejected, because they step off the narrow axis. Steps small enough to be accepted crawl. It's the ill-conditioning problem from gradient descent again. Fix it with a proposal shaped like the target (preconditioning), or with gradient-based samplers.
:::

Gradient-based samplers use $\nabla\log\pi$, which also doesn't depend on $Z$, to move efficiently. **Langevin dynamics** takes steps $x \leftarrow x + \tfrac\eta2\nabla\log\pi(x) + \sqrt\eta\,\xi$, which is gradient ascent on the log-density plus calibrated noise. **Hamiltonian Monte Carlo** adds momentum and travels long distances per proposal. It powers Stan and NumPyro. Langevin dynamics driven by a *learned* score $\nabla\log\pi$ is exactly how score-based diffusion models generate images.

## Autoregressive generation is a Markov story too

A bigram model is a Markov chain on characters. A transformer language model is not Markov in its last token, but it *is* a Markov chain on the whole **context**: the next state is the current context plus one sampled token. Temperature, top-$k$ and nucleus sampling all reshape the transition distribution of that chain, trading diversity against fidelity. And "reasoning" models that sample long chains of thought are, mathematically, running a very large Markov chain and hoping its trajectory passes through a correct answer.
