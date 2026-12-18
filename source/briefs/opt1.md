## Why convexity is the dividing line

Optimisation problems come in two kinds: those where a local search provably finds the global answer, and the rest. The dividing line is **convexity**. For a convex problem, every local minimum is global, first-order conditions are sufficient as well as necessary, and there are algorithms with guaranteed, problem-independent rates. Deep learning is nonconvex. But every analysis of SGD, Adam, step-size schedules and regularisation starts from the convex case, because it's the only place where clean theorems exist, and the convex intuitions turn out to be surprisingly predictive for real networks.

## Convex sets

A set $C\subseteq\mathbb R^n$ is **convex** if the segment between any two of its points stays inside it: $x, y\in C$ and $\theta\in[0,1]$ imply $\theta x + (1-\theta)y\in C$. Examples include hyperplanes $\{a^\top x = b\}$, halfspaces $\{a^\top x\le b\}$, norm balls $\{\|x\|\le r\}$ in any norm, the probability simplex $\{x\ge0, \mathbf 1^\top x = 1\}$, and the cone of positive semidefinite matrices. **Intersections** of convex sets are convex, so a polyhedron $\{Ax \le b\}$ is convex because it is an intersection of halfspaces. Unions generally aren't.

:::check Is $\{x\in\mathbb R^2 : \|x\|_2 \ge 1\}$ convex?
No. $(1, 0)$ and $(-1, 0)$ are both in the set, but their midpoint $(0, 0)$ is not. A set with a hole is never convex.
:::

## Convex functions

$f:\mathbb R^n\to\mathbb R$ is **convex** if its domain is convex and
$$f(\theta x + (1-\theta)y)\le\theta f(x) + (1-\theta)f(y)\qquad\text{for all } x, y,\ \theta\in[0,1]:$$
the chord lies above the graph. Equivalently, the region above the graph (the **epigraph**) is a convex set. For differentiable functions there are two more useful tests.

- **First-order condition:** $f(y)\ge f(x) + \nabla f(x)^\top(y - x)$ for all $x, y$. Every tangent plane is a *global* under-estimator. This is the single most important inequality in optimisation. Local information (the gradient at $x$) gives a *global* lower bound on $f$.
- **Second-order condition:** $\nabla^2 f(x)\succeq0$ everywhere, so the curvature is nonnegative in every direction (DE 102 module 5).

**Jensen's inequality**, $f(\mathbb EX)\le\mathbb Ef(X)$ for convex $f$, is the convexity definition with expectations in place of two-point averages. You've already seen it give $\mathbb E[X^2] \ge (\mathbb EX)^2$, and it will give the ELBO and the non-negativity of KL divergence.

## The theorem that makes convexity worth it

**Theorem.** If $f$ is convex, every local minimum is a global minimum. If $f$ is also differentiable, then $\nabla f(x^\ast) = 0$ is *sufficient* for $x^\ast$ to be a global minimiser.

The first claim is this module's proof problem. The second is immediate from the first-order condition: with $\nabla f(x^\ast) = 0$, $f(y)\ge f(x^\ast) + 0$ for every $y$. For nonconvex functions, a zero gradient tells you only that you are at *some* critical point, which might be a saddle, a local maximum or a poor local minimum.

## A calculus of convexity

You rarely check convexity from the definition. Instead, build functions from known convex pieces using operations that preserve it:

- **nonnegative weighted sums**: $\sum_i w_if_i$ with $w_i\ge0$. Regularised empirical risk, a loss averaged over data plus $\lambda\|w\|^2$, is convex when each loss term is;
- **composition with an affine map**: $f(Ax + b)$ is convex if $f$ is. So the logistic loss $\log(1 + e^{-y\,w^\top x})$ is convex in $w$, because $t\mapsto\log(1 + e^{-t})$ is convex and $t = y\,w^\top x$ is linear in $w$;
- **pointwise maximum**: $\max_i f_i(x)$. The hinge loss $\max(0, 1 - y\,w^\top x)$ and the largest eigenvalue $\lambda_{\max}(X) = \max_{\|v\|=1}v^\top Xv$ are convex this way;
- **partial minimisation** over a convex set: $g(x) = \inf_{y\in C}f(x, y)$ for jointly convex $f$. The distance to a convex set is convex.

:::example Is log-sum-exp convex?
$f(z) = \log\sum_ie^{z_i}$ has Hessian $\operatorname{diag}(p) - pp^\top$ with $p = \operatorname{softmax}(z)$: the softmax Jacobian from DE 103. For any $v$,
$$v^\top(\operatorname{diag}(p) - pp^\top)v = \sum_ip_iv_i^2 - \Big(\sum_ip_iv_i\Big)^2 = \operatorname{Var}_{i\sim p}(v_i)\ \ge 0.$$
So LSE is convex. Therefore softmax cross-entropy, which is $\operatorname{LSE}(Wx) - (Wx)_y$, is convex in the weights of a linear classifier. Multinomial logistic regression has no bad local minima.
:::

## Smoothness and strong convexity

Two constants control how fast first-order methods converge.

- $f$ is **$L$-smooth** if $\nabla f$ is $L$-Lipschitz: $\|\nabla f(x) - \nabla f(y)\|\le L\|x - y\|$. For twice-differentiable $f$, that means $\nabla^2f\preceq LI$, so curvature is at most $L$. Then $f$ lies *below* a quadratic upper bound:
$$f(y)\le f(x) + \nabla f(x)^\top(y - x) + \frac L2\|y - x\|^2.$$
- $f$ is **$\mu$-strongly convex** if $\nabla^2 f\succeq\mu I$ with $\mu > 0$, so curvature is at least $\mu$. Then $f$ lies *above* a quadratic lower bound:
$$f(y)\ge f(x) + \nabla f(x)^\top(y - x) + \frac\mu2\|y - x\|^2.$$

The ratio $\kappa = L/\mu$ is the **condition number** of the problem. On the quadratic $f(x) = \tfrac12x^\top Ax$, $L = \lambda_{\max}(A)$ and $\mu = \lambda_{\min}(A)$, which ties this back to DE 102. Module 2 shows that gradient descent needs $O(\kappa\log(1/\varepsilon))$ iterations and accelerated methods need $O(\sqrt\kappa\log(1/\varepsilon))$.

:::check Least squares $f(w) = \frac1{2n}\|Xw - y\|^2$: what are $L$ and $\mu$? When is $f$ strongly convex?
$\nabla^2f = \frac1nX^\top X$, so $L = \sigma_{\max}(X)^2/n$ and $\mu = \sigma_{\min}(X)^2/n$. It is strongly convex iff $X$ has full column rank. With $p > n$ it never is, and adding ridge $\frac\lambda2\|w\|^2$ makes $\mu\ge\lambda$. That's one more reason regularisation helps optimisation as well as generalisation.
:::

## Convex problems in standard form

A **convex optimisation problem** minimises a convex $f_0(x)$ subject to convex inequality constraints $f_i(x)\le0$ and affine equality constraints $Ax = b$. The feasible set is then convex. Important classes, in increasing generality:

| Class | Objective | Constraints | ML example |
|---|---|---|---|
| LP | linear | linear | $\ell_1$ regression, optimal transport |
| QP | convex quadratic | linear | SVM, lasso, portfolio optimisation |
| SOCP | linear | second-order cones | robust regression |
| SDP | linear | matrix $\succeq 0$ | max-cut relaxations, verifying networks |

Software such as CVXPY lets you write these declaratively, and it checks convexity for you by following the composition rules above.

> **The nonconvex reality.** A neural network's loss is nonconvex in its weights: permuting hidden units alone creates exponentially many equivalent minima, with a ridge of worse points between them. Yet SGD reliably finds good solutions. Part of the explanation, developed in module 5, is that heavily overparameterised networks behave in some regimes like convex problems (the neural tangent kernel and the Polyak–Łojasiewicz condition), and that most critical points in high dimensions are saddles rather than bad minima. Convex theory is the lens through which those results are even stated.
