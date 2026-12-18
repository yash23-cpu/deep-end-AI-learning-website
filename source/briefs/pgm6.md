## Undirected models

Some dependencies have no natural direction. Neighbouring pixels in an image tend to share a label, neighbouring atoms in a magnet tend to align, and adjacent words in a tagging task constrain each other symmetrically. A **Markov network** (Markov random field) uses an undirected graph and defines the joint distribution through non-negative **potential functions** $\phi_c$ on the graph's cliques:
$$p(x) = \frac1Z\prod_c\phi_c(x_c),\qquad Z = \sum_x\prod_c\phi_c(x_c).$$
Writing $\phi_c = e^{\theta_c}$ gives the **Gibbs distribution** $p(x) = \frac1Z\exp\big(\sum_c\theta_c(x_c)\big)$, an exponential family (DE 204) whose log-partition function $\log Z$ is convex in the parameters.

**Independence.** In a Markov network, $X$ and $Y$ are independent given $Z$ whenever every path between them passes through $Z$: plain graph separation, with no colliders. The **Hammersley–Clifford theorem** says that for strictly positive distributions, the factorisation over cliques and these separation properties are equivalent. Directed and undirected models express different families of independences: a collider ($X\to Z\leftarrow Y$) cannot be expressed by any undirected graph on the same variables, and a four-cycle of mutual influences cannot be expressed by any DAG.

:::example The Ising model
Put a spin $s_i\in\{-1, +1\}$ on each node of a grid, and let
$$p(s)\propto\exp\Big(J\sum_{(i,j)\in E}s_is_j + h\sum_is_i\Big).$$
With $J > 0$, neighbouring spins prefer to agree; the field $h$ biases them towards $+1$. Ernst Ising studied this in 1925 as a model of ferromagnetism, and on an infinite two-dimensional grid with $h = 0$ it has a **phase transition**: below a critical coupling the spins are disordered, above it they spontaneously align. The same model is a prior for image denoising and segmentation, and a Boltzmann machine is an Ising model with learned, arbitrary couplings. Even on a 3×3 grid, computing $Z$ by brute force needs $2^9 = 512$ terms; on a 30×30 grid, $2^{900}$.
:::

**Conditional random fields** (Lafferty, McCallum and Pereira, 2001) are Markov networks conditioned on the input, $p(y\mid x)$. Linear-chain CRFs were the state of the art for named-entity recognition and part-of-speech tagging before neural networks, and CRF layers on top of neural encoders remained common for sequence labelling for years afterwards.

## Inference as optimisation

The partition function is the obstacle. Computing $Z$ for a general Markov network is #P-hard, and its log-derivatives give every marginal, so exact inference is as hard. Sampling (module 3) is one escape. **Variational inference** is the other: replace an intractable integral with an optimisation problem.

From module 5, for any distribution $q$,
$$\log Z = \max_q\Big(\mathbb E_q\Big[\sum_c\theta_c(x_c)\Big] + H(q)\Big),$$
with the maximum attained at $q = p$. (The difference between $\log Z$ and the objective for a given $q$ is $D_{\mathrm{KL}}(q\,\|\,p)\ge0$.) Restricting $q$ to a tractable family gives a **lower bound** on $\log Z$ and an approximation to $p$. The bracketed objective is the ELBO again.

**Mean field** takes $q$ fully factorised, $q(x) = \prod_iq_i(x_i)$. Optimising one factor at a time gives coordinate updates in which each variable sees the *average* effect of its neighbours. For the Ising model, with $m_i = \mathbb E_q[s_i]$,
$$m_i\leftarrow\tanh\Big(h + J\sum_{j\in N(i)}m_j\Big),$$
and the bound is
$$\log Z\ge J\sum_{(i,j)\in E}m_im_j + h\sum_im_i + \sum_iH_b\Big(\frac{1 + m_i}2\Big),$$
with $H_b$ the binary entropy in nats. Each coordinate update can only increase this bound.

:::pitfall Mean field is mode-seeking and overconfident
Mean field minimises $D_{\mathrm{KL}}(q\,\|\,p)$, the reverse KL of DE 204. On a strongly coupled Ising model with $h = 0$, the true distribution is symmetric with two modes (all up, all down) and zero average magnetisation, but mean field picks one mode, reporting $m_i\approx\pm1$ depending on where it starts. It also systematically underestimates variances, because a factorised $q$ cannot represent correlations. Variational Bayesian methods in deep learning inherit this overconfidence.
:::

:::check Mean-field updates on an Ising model with $J = 0$: what do they converge to, and is the bound tight?
With no couplings, each update gives $m_i = \tanh(h)$ immediately, which is the exact marginal. The true distribution is already fully factorised, so the family contains $p$, and the bound equals $\log Z = n\log(2\cosh h)$ exactly.
:::

## The variational toolbox

Mean field is the simplest member of a large family. **Loopy belief propagation** (module 2) turns out to be fixed-point iteration on a different approximation, the Bethe free energy (Yedidia, Freeman and Weiss, 2001), which is often more accurate than mean field because it keeps pairwise correlations. **Expectation propagation** matches moments instead of minimising reverse KL. And **stochastic variational inference** scales the ELBO to large datasets by minibatch gradient descent.

The idea that made variational inference central to modern machine learning is **amortisation**: instead of optimising a separate $q$ for each data point, train a neural network to output $q(z\mid x)$ directly. Combined with the **reparameterisation trick** (writing a sample from $q$ as a deterministic function of its parameters and some independent noise, so the ELBO can be differentiated), this gives the variational autoencoder (Kingma and Welling, 2013), and diffusion models are trained with an ELBO too. You will meet both in the Abyssal zone's generative models course.

## In the lab

You will compute the exact partition function and marginals of a 3×3 Ising model by enumeration, implement mean-field updates and the mean-field bound, and check that the bound never exceeds $\log Z$, is nearly tight for weak couplings, and breaks the model's symmetry at strong coupling.
