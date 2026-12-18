## The Lagrangian and the dual function

Consider a problem in standard form:
$$\min_x\ f_0(x)\quad\text{subject to}\quad f_i(x)\le0\ (i = 1..m),\quad h_j(x) = 0\ (j = 1..p),$$
with optimal value $p^\ast$. Instead of enforcing the constraints strictly, *price* them. The **Lagrangian** is
$$\mathcal L(x, \lambda, \nu) = f_0(x) + \sum_i\lambda_if_i(x) + \sum_j\nu_jh_j(x),\qquad\lambda\ge0.$$
Each $\lambda_i$ is a penalty per unit of violating constraint $i$. The **dual function** $g(\lambda, \nu) = \inf_x\mathcal L(x, \lambda, \nu)$ is the best you can do when constraints are allowed but charged for.

Two facts hold with **no assumptions at all**, not even convexity.

1. **$g$ is concave**, because it is a pointwise infimum of functions that are affine in $(\lambda, \nu)$.
2. **Weak duality:** $g(\lambda, \nu)\le p^\ast$ for every $\lambda\ge0$ and every $\nu$. Proving it is this module's proof problem, and it takes two lines: evaluate $\mathcal L$ at any feasible $x$ and look at the signs.

So the **dual problem**, maximise $g(\lambda, \nu)$ subject to $\lambda\ge0$, always gives a lower bound $d^\ast\le p^\ast$, and it is always a convex problem, even when the primal isn't. That's why duality is used to bound hard combinatorial problems: the dual of max-cut gives the SDP relaxation behind the Goemans–Williamson approximation algorithm.

## Strong duality and Slater's condition

The **duality gap** is $p^\ast - d^\ast\ge0$. When it is zero, we have **strong duality**. For convex problems it holds under mild conditions. The standard one is **Slater's condition**: some point is strictly feasible, with $f_i(x) < 0$ for every inequality and the equalities satisfied. Then $d^\ast = p^\ast$, and the dual optimum is attained.

Strong duality is what makes the dual *useful* rather than merely a bound. You can solve whichever problem is easier: the dual of an SVM has one variable per training example rather than per feature, and the dual of a problem with many simple constraints often separates into independent pieces.

## The KKT conditions

Suppose strong duality holds, with $x^\ast$ optimal for the primal and $(\lambda^\ast,\nu^\ast)$ for the dual. Then
$$f_0(x^\ast) = g(\lambda^\ast, \nu^\ast) = \inf_x\mathcal L(x, \lambda^\ast, \nu^\ast)\le\mathcal L(x^\ast,\lambda^\ast,\nu^\ast) = f_0(x^\ast) + \sum_i\lambda_i^\ast f_i(x^\ast)\le f_0(x^\ast),$$
so both inequalities are equalities. Reading off what that forces gives the **Karush–Kuhn–Tucker (KKT) conditions**:

1. **Primal feasibility:** $f_i(x^\ast)\le0$ and $h_j(x^\ast) = 0$.
2. **Dual feasibility:** $\lambda^\ast\ge0$.
3. **Complementary slackness:** $\lambda_i^\ast f_i(x^\ast) = 0$ for each $i$. A constraint that isn't tight carries zero price, and a positive price means the constraint is tight.
4. **Stationarity:** $\nabla f_0(x^\ast) + \sum_i\lambda_i^\ast\nabla f_i(x^\ast) + \sum_j\nu_j^\ast\nabla h_j(x^\ast) = 0$.

For convex problems satisfying Slater, the KKT conditions are **necessary and sufficient** for optimality. They turn "is this point optimal?" into a checkable certificate. The lab implements exactly that check.

:::example A one-dimensional problem, fully worked
Minimise $x^2$ subject to $x\ge1$, that is, $f_1(x) = 1 - x\le0$. The Lagrangian is $x^2 + \lambda(1 - x)$. Minimising over $x$ gives $x = \lambda/2$, so $g(\lambda) = \lambda - \lambda^2/4$. Maximising over $\lambda\ge0$ gives $\lambda^\ast = 2$ and $d^\ast = 1 = p^\ast$. Check KKT at $x^\ast = 1$: it's feasible, $\lambda^\ast = 2\ge0$, the constraint is tight so complementary slackness holds, and stationarity reads $2x^\ast - \lambda^\ast = 0$. ✓

The multiplier has a meaning. If the constraint becomes $x\ge1 + \delta$, the optimal value becomes $(1+\delta)^2\approx1 + 2\delta$. The rate of change is $\lambda^\ast = 2$, the **shadow price** of the constraint.
:::

## Projection onto the simplex

Projecting a vector onto the probability simplex is a workhorse of constrained learning: mixture weights, attention-like allocations and policy updates all need it. Minimise $\tfrac12\|x - v\|^2$ subject to $x\ge0$ and $\mathbf 1^\top x = 1$. The KKT conditions give $x_i - v_i - \lambda_i + \nu = 0$, with $\lambda_i\ge0$ and $\lambda_ix_i = 0$. So either $x_i > 0$ and $x_i = v_i - \nu$, or $x_i = 0$ and $v_i - \nu\le0$. Together:
$$x_i = \max(v_i - \tau,\ 0),$$
with a single threshold $\tau$ chosen so that the entries sum to 1. Sort $v$ in decreasing order and find the largest $r$ with $v_{(r)} - \frac1r\big(\sum_{j\le r}v_{(j)} - 1\big) > 0$. That gives $\tau$ in $O(n\log n)$. The KKT conditions *derived the algorithm*.

:::check Project $v = (1, 0.5, 0.2)$ onto the simplex.
Sorted, $v = (1, 0.5, 0.2)$. For $r = 1$, $\tau = 0$ and $1 > 0$. For $r = 2$, $\tau = 0.25$ and $0.5 > 0.25$. For $r = 3$, $\tau = 0.7/3\approx0.233$, but $0.2 < 0.233$, so the condition fails. So $r = 2$ and $\tau = 0.25$, giving $x = (0.75, 0.25, 0)$. The smallest entry is clipped to zero, which is complementary slackness at work.
:::

## Duality in machine learning

**Support vector machines.** The soft-margin SVM minimises $\frac12\|w\|^2 + C\sum_i\xi_i$ subject to $y_i(w^\top x_i + b)\ge1 - \xi_i$ and $\xi_i\ge0$. Its dual is a QP in $\alpha\in\mathbb R^n$ with $0\le\alpha_i\le C$ and $\sum_i\alpha_iy_i = 0$, and stationarity gives $w = \sum_i\alpha_iy_ix_i$. Complementary slackness says that $\alpha_i > 0$ only for points on or inside the margin: the **support vectors**. And the data enter the dual only through inner products $x_i^\top x_j$, which can be replaced by any positive-definite kernel $k(x_i, x_j)$. That's the **kernel trick**, and it falls out of duality.

**Maximum entropy and exponential families.** Maximise entropy subject to matching feature expectations, $\mathbb E_p[\phi(x)] = \mu$. The Lagrangian stationarity condition forces $p(x)\propto\exp(\theta^\top\phi(x))$, with $\theta$ the multipliers. Exponential families *are* maximum-entropy distributions, and fitting them by maximum likelihood is the dual problem.

**KL-regularised policy optimisation.** RLHF fine-tunes a language model to maximise reward while staying close to a reference model:
$$\max_\pi\ \mathbb E_{y\sim\pi}[r(y)] - \beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}}).$$
Add a multiplier for $\sum_y\pi(y) = 1$ and set the derivative with respect to $\pi(y)$ to zero: $r(y) - \beta(\log\frac{\pi(y)}{\pi_{\text{ref}}(y)} + 1) - \nu = 0$. So
$$\pi^\ast(y) = \frac{1}{Z}\,\pi_{\text{ref}}(y)\,e^{r(y)/\beta}.$$
The optimal policy reweights the reference by exponentiated reward. Inverting this relation, $r(y) = \beta\log\frac{\pi^\ast(y)}{\pi_{\text{ref}}(y)} + \beta\log Z$, is the key step of **Direct Preference Optimization** (DPO, 2023), which trains on preferences without ever fitting a reward model. A Lagrange multiplier calculation sits at the heart of how modern chat models are aligned. The lab verifies the closed form numerically.

:::pitfall Duality needs the right conditions
Without convexity, the gap can be positive and the KKT conditions are only necessary, and only under constraint qualifications. Slater can also fail for convex problems: minimise $x$ subject to $x^2\le0$. The only feasible point is $x = 0$, no point is strictly feasible, and stationarity $1 + 2\lambda x = 0$ has no solution at $x = 0$. Always check that a constraint qualification holds before trusting a KKT-based argument.
:::
