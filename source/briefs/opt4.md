## Empirical risk and the stochastic gradient

Training minimises an average over $n$ examples:
$$F(w) = \frac1n\sum_{i=1}^n\ell_i(w).$$
A full gradient costs $n$ example-gradients. With $n = 10^9$ tokens, that's absurd for a single step. **Stochastic gradient descent** samples a minibatch $B$ of size $b$ uniformly at random and steps along
$$g_k = \frac1b\sum_{i\in B}\nabla\ell_i(w_k),\qquad w_{k+1} = w_k - \eta_k\,g_k.$$
Two facts drive everything. The estimate is **unbiased**, $\mathbb E[g_k\mid w_k] = \nabla F(w_k)$. And its **variance** scales as $\sigma^2/b$ for sampling with replacement, where $\sigma^2$ is the per-example gradient variance. Proving both is this module's proof problem, using linearity of expectation and the variance of a mean (DE 104).

So SGD is gradient descent plus zero-mean noise. A step costs $b$ example-gradients instead of $n$, and early in training, when every example agrees on roughly the right direction, a noisy step is almost as good as an exact one, at a tiny fraction of the cost.

## Convergence: why the step size must shrink

For convex $F$ with bounded gradient noise, SGD with a constant step $\eta$ doesn't converge to $w^\ast$. It converges to a *neighbourhood* whose size is proportional to $\eta\sigma^2$, where the noise kicks balance the pull toward the optimum. Two remedies exist.

- **Decreasing steps.** The **Robbins–Monro conditions** $\sum_k\eta_k = \infty$ (you can travel arbitrarily far) and $\sum_k\eta_k^2 < \infty$ (the accumulated noise variance stays finite) guarantee convergence. $\eta_k\propto1/k$ satisfies both. With them, convex SGD reaches $\mathbb E[F(\bar w_K)] - F^\ast = O(1/\sqrt K)$, and $O(1/K)$ under strong convexity. These rates are *slower* than full-batch GD per iteration, but each iteration is $n/b$ times cheaper.
- **Larger batches.** Variance falls as $1/b$, but cost rises as $b$. Up to a "critical batch size", doubling $b$ lets you roughly double $\eta$ (the **linear scaling rule**) and halve the number of steps, a free speedup on parallel hardware. Beyond it, extra batch is wasted compute.

:::check Going from batch size 32 to 512, by what factor does the standard deviation of the gradient noise change?
The variance scales as $1/b$, so the standard deviation scales as $1/\sqrt b$: $\sqrt{32/512} = 1/4$. You pay 16 times the compute for 4 times less noise. That's why batch size has diminishing returns.
:::

**Noise can help.** In nonconvex landscapes, gradient noise helps escape saddle points and sharp minima. A frequently cited (and debated) hypothesis is that small-batch SGD prefers *flatter* minima that generalise better. Whatever the mechanism, the learning-rate-to-batch-size ratio acts like a "temperature" for the training dynamics, and changing one without the other changes the result.

## Momentum in the stochastic setting

Deep-learning frameworks implement **SGD with momentum** as
$$v_{k+1} = \beta v_k + g_k,\qquad w_{k+1} = w_k - \eta\,v_{k+1},$$
with $\beta\approx0.9$. Unrolled, $v_k$ is an exponentially weighted sum of past gradients with total weight $\sum_j\beta^j = 1/(1-\beta) = 10$. So momentum both *averages noise* over about $1/(1-\beta)$ steps and *amplifies* the effective step size along consistent directions. The theoretical acceleration of module 2 mostly disappears under noise, but the averaging and the persistent progress along low-curvature valleys remain very useful.

## Adaptive methods: Adam

Different parameters see gradients of very different scales: embedding rows for rare tokens, biases, the last layer. **Adam** (Kingma and Ba, 2015) gives each coordinate its own step size, using running estimates of the gradient's first and second moments:
$$m_k = \beta_1m_{k-1} + (1-\beta_1)g_k,\qquad v_k = \beta_2v_{k-1} + (1-\beta_2)g_k^2,$$
$$\hat m_k = \frac{m_k}{1-\beta_1^k},\quad\hat v_k = \frac{v_k}{1-\beta_2^k},\qquad w_{k+1} = w_k - \eta\,\frac{\hat m_k}{\sqrt{\hat v_k} + \epsilon},$$
with defaults $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\epsilon = 10^{-8}$. All operations are elementwise.

**Why the bias correction?** $m_0 = 0$, so early averages are biased toward zero. Unrolling gives $\mathbb E[m_k] = (1 - \beta_1^k)\,\mathbb E[g]$ for stationary gradients, and dividing by $1 - \beta_1^k$ removes the bias exactly. Without it, both averages start too small, and by different amounts: $m_1 = 0.1\,g_1$ but $\sqrt{v_1} = \sqrt{0.001}\,|g_1|\approx0.032\,|g_1|$. The uncorrected first step would be about 3.2 times too large, which is exactly when the estimates are least reliable. With it, the first step is exactly $\eta\cdot\operatorname{sign}(g_1)$ per coordinate, when $|g|\gg\epsilon$.

**What Adam's update looks like.** The ratio $\hat m/\sqrt{\hat v}$ is roughly a signal-to-noise ratio for each coordinate, bounded in magnitude by about 1. So $\eta$ is close to the *maximum per-coordinate step*, whatever the gradient's scale. Adam is invariant to rescaling the loss. That's why one learning rate, such as $3\times10^{-4}$, works across wildly different models, and why Adam's $\eta$ is not comparable to SGD's.

:::example Adam's first step, by hand
$g_1 = (0.5,\ -4,\ 0.001)$ and $\eta = 0.01$. Then $m_1 = 0.1g_1$ and $\hat m_1 = g_1$, while $v_1 = 0.001g_1^2$ and $\hat v_1 = g_1^2$. So the step is $\eta\,g_1/|g_1| = 0.01\cdot(1, -1, 1)$. The coordinate with gradient 0.001 moves exactly as far as the one with gradient $-4$. That's the power of Adam and also its risk: a coordinate dominated by noise gets a full-sized step too.
:::

## Weight decay: L2 is not the same thing under Adam

With plain SGD, adding $\frac\lambda2\|w\|^2$ to the loss (L2 regularisation) is identical to multiplying the weights by $(1 - \eta\lambda)$ each step (**weight decay**). With Adam they differ. The L2 gradient $\lambda w$ enters $m$ and $v$ and gets *normalised*, so weights with large historical gradients are barely decayed and weights with small ones are decayed a lot, which is the opposite of what regularisation intends. Loshchilov and Hutter's **AdamW** (2019) *decouples* the decay:
$$w_{k+1} = w_k - \eta\Big(\frac{\hat m_k}{\sqrt{\hat v_k} + \epsilon} + \lambda w_k\Big).$$
With the gradient computed from the data loss alone, every weight now shrinks by the same factor $(1 - \eta\lambda)$. AdamW is the default optimiser for transformers. The lab shows the difference at its starkest: with zero data gradient, L2-in-Adam moves *every* weight by exactly $\eta$, whatever its size.

## Schedules, warmup and clipping

- **Warmup.** Increase $\eta$ linearly from near 0 over the first few hundred or thousand steps. Early on, Adam's $\hat v$ estimates rest on very few samples and the network sits in a region of high curvature, so full-size steps can destabilise training irreversibly.
- **Decay.** Cosine decay to about 10% of the peak, or a linear decay at the end ("warmup–stable–decay"), lets the final iterates settle into the noise floor of the constant-step regime. This is the deep-learning echo of the Robbins–Monro conditions.
- **Gradient clipping.** If $\|g\| > c$, rescale it to norm $c$. Rare enormous gradients, such as loss spikes from bad batches, are cut off without changing the direction.

> **The frontier.** Newer optimisers revisit the geometry. **Lion** uses only the sign of a momentum average. **Shampoo** and **SOAP** precondition with Kronecker-factored curvature. **Muon** orthogonalises each weight matrix's momentum update, replacing $M = U\Sigma V^\top$ with $UV^\top$, which is steepest descent under the spectral norm (DE 102's SVD again). Muon has been used to train large language models efficiently. Whether such methods beat a well-tuned AdamW at the largest scales is an active empirical question. Treat optimiser claims the way DE 201 taught you to treat any benchmark claim: tuned baselines, several seeds, intervals.
