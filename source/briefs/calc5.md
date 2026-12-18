## The Hessian and second-order Taylor

For $f:\mathbb R^n\to\mathbb R$ with continuous second derivatives, the **Hessian** $H_{ij} = \partial^2 f/\partial x_i\partial x_j$ is symmetric (the Schwarz–Clairaut theorem: mixed partials commute), and
$$f(x + h) = f(x) + \nabla f(x)^\top h + \tfrac12h^\top H(x)h + o(\|h\|^2).$$
The Hessian is the Jacobian of the gradient. It describes how the gradient changes as you move, which is to say the *curvature*.

At a critical point ($\nabla f = 0$) the quadratic term decides what you have. $H \succ 0$ gives a strict local minimum, $H \prec 0$ a strict local maximum, and eigenvalues of both signs give a saddle. If $H$ is only semidefinite, the test is inconclusive and higher-order terms decide: $x^4$ and $-x^4$ both have $f'' = 0$ at 0. If $H(x) \succeq 0$ at **every** $x$, then $f$ is convex and every critical point is a global minimum (DE 202).

:::example Classifying critical points
$f(x, y) = x^3 - 3x + y^2$ has $\nabla f = (3x^2 - 3,\ 2y)$, so the critical points are $(\pm1, 0)$. $H = \operatorname{diag}(6x, 2)$. At $(1, 0)$, $H = \operatorname{diag}(6, 2) \succ 0$: a local minimum. At $(-1, 0)$, $H = \operatorname{diag}(-6, 2)$: a saddle. There is no global minimum, since $f \to -\infty$ as $x \to -\infty$. Local information can't tell you that.
:::

## Newton's method

Minimise the local quadratic model exactly. Setting the gradient of $\nabla f^\top h + \tfrac12h^\top Hh$ to zero gives $Hh = -\nabla f$, so
$$x_{k+1} = x_k - H(x_k)^{-1}\nabla f(x_k).$$
In practice, solve $Hh = -\nabla f$ by Cholesky (which also confirms $H \succ 0$) rather than forming $H^{-1}$. This is the multivariate version of DE 101's root finder, applied to the equation $\nabla f = 0$. The same Taylor argument shows **quadratic convergence** near a minimiser with $H \succ 0$ and a Lipschitz Hessian. On a strictly convex quadratic, the model is exact and Newton lands on the minimiser in one step.

Newton is also **affine invariant**. If you reparameterise $x = Ay$ with $A$ invertible, Newton's iterates in $y$ map exactly to its iterates in $x$. Gradient descent has no such property: it uses $x_{k+1} = x_k - \eta\nabla f$, which implicitly approximates $H$ by $\tfrac1\eta I$. On a quadratic with condition number $\kappa = \lambda_{\max}/\lambda_{\min}$, the best fixed step contracts the error by $\frac{\kappa - 1}{\kappa + 1}$ per step, so it needs $O(\kappa\log(1/\varepsilon))$ iterations. Newton's rate doesn't depend on $\kappa$ at all. Rescaling your features changes how gradient descent behaves and leaves Newton untouched.

:::check On $f(x) = \tfrac12(x_1^2 + 100x_2^2)$, how many steps does gradient descent with the best fixed step need to cut the error by $10^{-6}$? And Newton?
$\kappa = 100$, so the contraction factor is $99/101 \approx 0.980$, and you need $\log(10^{-6})/\log(0.980) \approx 690$ steps. Newton needs exactly 1, because $H^{-1}\nabla f$ points straight at the minimiser.
:::

### Why not always use Newton?

- **Cost.** For a model with $n = 10^9$ parameters, the Hessian has $10^{18}$ entries, and solving with it costs $O(n^3)$.
- **Attraction to saddles.** Pure Newton seeks $\nabla f = 0$, so it heads for maxima and saddles as readily as minima. Along a negative-curvature direction, the Newton step points *uphill*.
- **No global guarantee.** Far from a minimiser, the quadratic model can be wildly wrong and the full step can overshoot.

Practical second-order methods address each of these. **Damping** uses a line search or a trust region. **Quasi-Newton** methods such as BFGS and L-BFGS build a curvature estimate from successive gradients. Structured approximations such as diagonal, K-FAC and Shampoo make curvature affordable for neural networks. **Hessian–vector products** $Hv$ come from autodiff at the cost of about two gradients, without ever forming $H$, and they power conjugate-gradient Newton methods.

### Backtracking line search

Start with step $t = 1$ along a descent direction $d$, one with $\nabla f^\top d < 0$, and shrink $t \leftarrow \beta t$ until the **Armijo condition** holds:
$$f(x + td) \le f(x) + \alpha\, t\,\nabla f(x)^\top d,$$
for example with $\alpha = 10^{-4}$ and $\beta = 0.5$. Because $d$ is a descent direction, Taylor's theorem guarantees the condition holds for all small enough $t$, so the loop terminates. It enforces *sufficient* decrease, a fixed fraction of what the linear model promised, which rules out progress so tiny that it stalls. With it, Newton's method converges globally on smooth strictly convex problems, and the unit step is eventually always accepted, recovering the quadratic rate.

## Constrained optimisation and Lagrange multipliers

To optimise $f(x)$ subject to $g(x) = 0$: at a constrained optimum, moving along the constraint surface can't improve $f$ to first order. The directions along the surface are exactly those orthogonal to $\nabla g$. So $\nabla f$ must have no component along the surface, which means it is parallel to $\nabla g$:
$$\nabla f(x^\ast) = \lambda\nabla g(x^\ast),$$
provided $\nabla g(x^\ast) \ne 0$. Equivalently, find stationary points of the **Lagrangian** $\mathcal L(x, \lambda) = f(x) - \lambda g(x)$: setting $\partial\mathcal L/\partial\lambda = 0$ recovers the constraint.

:::example The Rayleigh quotient, again
Maximise $x^\top Sx$ subject to $x^\top x = 1$ for symmetric $S$. The condition $\nabla_x\mathcal L = 2Sx - 2\lambda x = 0$ gives $Sx = \lambda x$: every critical point is an eigenvector. The objective there equals $x^\top Sx = \lambda$, so the maximum is $\lambda_{\max}$. That's the result PCA was built on in DE 102, now derived as a constrained optimisation.
:::

The multiplier has a meaning. If the constraint is relaxed to $g(x) = c$, the optimal value $f^\ast(c)$ changes at rate $df^\ast/dc = \lambda$. Economists call this the **shadow price** of the constraint. Inequality constraints $g(x) \le 0$ lead to the Karush–Kuhn–Tucker conditions and duality (DE 202), which in turn give support vector machines and the KL-constrained policy updates of TRPO and PPO.

:::check Use a Lagrange multiplier to find the maximum-entropy distribution on $\{1, \ldots, n\}$, where entropy is $H(p) = -\sum_i p_i\log p_i$ and the only constraint is $\sum_ip_i = 1$.
$\partial/\partial p_i\big[-\sum p\log p - \lambda(\sum p - 1)\big] = -\log p_i - 1 - \lambda = 0$, so every $p_i$ equals the same constant $e^{-1-\lambda}$. The answer is the uniform distribution. Add a constraint on the mean, $\sum_ip_ix_i = \mu$, and the same calculation gives $p_i \propto e^{\beta x_i}$: a softmax. That's one of the deepest reasons softmax appears everywhere.
:::
