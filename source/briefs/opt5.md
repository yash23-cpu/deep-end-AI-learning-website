## Composite objectives

Many learning problems have the form
$$\min_w\ F(w) = f(w) + g(w),$$
where $f$ is smooth (a data-fitting loss) and $g$ is convex but *nonsmooth*: the lasso penalty $\lambda\|w\|_1$, the nuclear norm $\lambda\|W\|_\ast$ (which promotes low rank), or the indicator of a constraint set ($0$ inside $C$, $+\infty$ outside). Subgradient methods handle nonsmooth $g$, but only at the slow rate $O(1/\sqrt K)$. **Proximal methods** recover the fast rates of smooth optimisation by treating $g$ exactly instead of linearising it.

## The proximal operator

$$\operatorname{prox}_{tg}(v) = \arg\min_x\Big(g(x) + \frac1{2t}\|x - v\|^2\Big).$$
It asks for a point that makes $g$ small without straying far from $v$. Three examples:

- $g = 0$: $\operatorname{prox}(v) = v$.
- $g$ = the indicator of a convex set $C$: $\operatorname{prox}(v) = \Pi_C(v)$, the Euclidean projection. Module 3's simplex projection was a prox.
- $g = \lambda|x|$ in one dimension: **soft thresholding**,
$$S_{t\lambda}(v) = \operatorname{sign}(v)\max(|v| - t\lambda,\ 0).$$
Deriving it is this module's proof problem. It shrinks every coordinate toward 0 by $t\lambda$, and sets to *exactly* 0 any coordinate within $t\lambda$ of zero. For a separable $g$ like $\|x\|_1$, the prox acts coordinate by coordinate.

:::check Compute $S_1(v)$ for $v = (2.5, -0.4, -3)$.
$(1.5, 0, -2)$. Large entries shrink by 1, and the small one snaps to zero. Ridge would have scaled every entry by the same factor and never produced an exact zero.
:::

## Proximal gradient descent (ISTA)

Take a gradient step on the smooth part, then a prox step on the nonsmooth part:
$$w_{k+1} = \operatorname{prox}_{\eta g}\big(w_k - \eta\nabla f(w_k)\big),\qquad\eta = 1/L.$$
For the lasso, $f(w) = \frac12\|y - Xw\|^2$ with $L = \|X\|_2^2$, this is the **iterative shrinkage-thresholding algorithm** (ISTA):
$$w_{k+1} = S_{\lambda/L}\Big(w_k + \tfrac1LX^\top(y - Xw_k)\Big).$$
*Why it works.* Each step minimises the $L$-smooth quadratic upper bound on $f$ from module 1, plus $g$ itself, exactly. So it inherits gradient descent's analysis: a monotone decrease and $F(w_K) - F^\ast\le\frac{L\|w_0 - w^\ast\|^2}{2K}$. Projected gradient descent is the special case where $g$ is a set indicator.

**Optimality, checkably.** $w^\ast$ solves the lasso iff $0\in X^\top(Xw^\ast - y) + \lambda\,\partial\|w^\ast\|_1$. Coordinate by coordinate, with residual $r = y - Xw^\ast$:
$$X_j^\top r = \lambda\operatorname{sign}(w_j^\ast)\ \text{ if } w_j^\ast\ne0,\qquad|X_j^\top r|\le\lambda\ \text{ if } w_j^\ast = 0.$$
A feature stays out of the model unless its correlation with the residual reaches $\lambda$. That's *why* the lasso selects features, and the lab uses these conditions as its test of correctness. For $\lambda\ge\|X^\top y\|_\infty$ the solution is exactly $w^\ast = 0$.

## Acceleration: FISTA

Beck and Teboulle (2009) brought Nesterov's momentum to the proximal setting:
$$w_{k+1} = \operatorname{prox}_{g/L}\big(z_k - \tfrac1L\nabla f(z_k)\big),\quad t_{k+1} = \frac{1 + \sqrt{1 + 4t_k^2}}2,\quad z_{k+1} = w_{k+1} + \frac{t_k - 1}{t_{k+1}}(w_{k+1} - w_k),$$
with $t_1 = 1$. FISTA achieves $O(1/K^2)$ at the same per-iteration cost. To shrink the error by another factor of 100, ISTA needs 100 times more iterations and FISTA only 10. Like Nesterov's method, it isn't monotone. On an ill-conditioned lasso problem, the lab's FISTA is ahead of ISTA by four orders of magnitude after 100 iterations.

:::example Why the lasso's geometry produces zeros
Picture the constrained form, which minimises $\|y - Xw\|^2$ subject to $\|w\|_1\le s$. The $\ell_1$ ball is a diamond (a cross-polytope in higher dimensions) whose corners lie on the axes. The elliptical level sets of the squared error usually first touch the diamond at a corner or an edge, where some coordinates are exactly zero. The $\ell_2$ ball is round, has no corners, and its tangency point generically has every coordinate nonzero. In high dimensions the diamond is "almost all corners", which is why the lasso recovers sparse signals from fewer measurements than unknowns, the basis of **compressed sensing**.
:::

## The nonconvex landscape

Now drop convexity. Training a neural network minimises a nonconvex $F$, and three questions arise.

**1. What can be guaranteed?** For $L$-smooth $F$, gradient descent finds an $\varepsilon$-stationary point ($\|\nabla F\|\le\varepsilon$) in $O(1/\varepsilon^2)$ iterations (module 2), and that is all a generic guarantee can say. A stationary point might be a saddle or a poor local minimum.

**2. Are saddles a problem?** At a strict saddle, the Hessian has a negative eigenvalue. Gradient descent with a random initialisation converges to strict saddles with probability zero (Lee et al., 2016), because the set of starting points attracted to a saddle has measure zero. Plain GD can still be slowed down near saddles for exponentially long. Small amounts of noise, as in SGD, provably escape them efficiently. In high dimensions, random-matrix intuition suggests that most critical points with high loss are saddles, and that local minima tend to have loss close to the global minimum.

**3. Why does it work so well?** One sufficient condition is the **Polyak–Łojasiewicz (PL) inequality**
$$\tfrac12\|\nabla F(w)\|^2\ge\mu\big(F(w) - F^\ast\big),$$
which says the gradient is large whenever the loss is far from optimal. It doesn't require convexity, but with the descent lemma it gives *linear* convergence of gradient descent to a global minimum. Sufficiently wide networks satisfy PL-like conditions in a neighbourhood of initialisation, which is one line of explanation for why overparameterised models train easily.

:::pitfall The edge of stability
Classical theory says to take $\eta < 2/L$. Cohen et al. (2021) observed that full-batch gradient descent on neural networks typically drives the sharpness $\lambda_{\max}(\nabla^2F)$ *up* until it reaches about $2/\eta$, then hovers there while the loss keeps decreasing, non-monotonically. The training dynamics adapt the curvature to the step size, rather than the other way round. Your quadratic intuitions are the right starting point, but the real system pushes back.
:::

## Flatness, connectivity and what remains open

Two further empirical facts shape modern thinking. Minima found by SGD in very different runs are often connected by low-loss paths (**mode connectivity**), and after accounting for neuron permutations, sometimes by straight lines. And the relation between flatness and generalisation is real but subtle: "sharpness" depends on how you parameterise the network, so it has to be measured carefully. Optimisation theory for deep learning is an active research field, and you now have the vocabulary to read it: rates, conditioning, duality, noise, curvature.
