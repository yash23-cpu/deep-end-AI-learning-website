DE.course({
id:"opt",code:"DE 202",zone:2,order:2,title:"Optimization",
tagline:"Convexity, gradient methods and their rates, duality, stochastic and adaptive optimisers, and the nonconvex landscape of deep learning.",
modeled:[["Stanford EE364a Convex Optimization (Stephen Boyd)","https://web.stanford.edu/class/ee364a/"],["CMU 10-725 Convex Optimization (Ryan Tibshirani)","https://www.stat.cmu.edu/~ryantibs/convexopt/"]],
texts:[["Boyd and Vandenberghe, Convex Optimization (free PDF)","https://web.stanford.edu/~boyd/cvxbook/"],["Sébastien Bubeck, Convex Optimization: Algorithms and Complexity (free)","https://arxiv.org/abs/1405.4980"],["Nocedal and Wright, Numerical Optimization, 2nd ed. (Springer)","https://link.springer.com/book/10.1007/978-0-387-40065-5"]],
prereq:["la","calc"],
intro:md`Every model in this curriculum is trained by an optimiser, and most of the folklore of deep learning (learning-rate warmup, why Adam needs decoupled weight decay, why momentum helps, why the loss spikes) is optimisation theory in disguise. This course gives you that theory properly: what convexity buys, exactly how fast gradient methods converge and why the condition number sets the price, how Lagrangian duality turns constraints into prices and yields SVMs, maximum-entropy models and the closed form behind DPO, how stochastic and adaptive methods behave, and what is known (and not known) about nonconvex landscapes.

It follows Stanford's EE364a for convexity and duality and the first-order-methods literature (Nesterov, Bubeck, Bottou–Curtis–Nocedal) for algorithms. Every rate you prove, you also measure.

**Format.** Five modules. Four labs implement and race the algorithms: gradient descent against heavy ball and Nesterov, projection and KKT certificates, SGD against Adam and AdamW, ISTA against FISTA on the lasso.`,
modules:[
{id:"opt1",title:"Convex sets, convex functions and why convexity matters",
brief:md`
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
`,
read:[
{min:300,t:"Boyd and Vandenberghe, Convex Optimization, ch. 2 (sections 2.1–2.3) and ch. 3 (sections 3.1–3.2)",u:"https://web.stanford.edu/~boyd/cvxbook/",req:true,note:"Convex sets, convex functions, and the operations that preserve convexity. Do exercises 3.1, 3.16 and 3.18."},
{min:240,t:"Stanford EE364a lectures 1–4 (Boyd, video and slides)",u:"https://web.stanford.edu/class/ee364a/",req:true},
{min:90,t:"Bubeck, Convex Optimization: Algorithms and Complexity, ch. 1",u:"https://arxiv.org/abs/1405.4980",req:false,note:"A compact, modern introduction aimed at machine learning."},
{min:240,t:"Nesterov, Lectures on Convex Optimization, 2nd ed., section 2.1 (smooth convex functions)",u:"https://link.springer.com/book/10.1007/978-3-319-91578-4",req:false,note:"The definitive treatment of L-smooth and strongly convex function classes."}],
ex:[
{t:"multi",q:md`Which functions are convex on the stated domain? Select all that apply.`,o:[md`$e^{x}$ on $\mathbb R$`,md`$\log x$ on $x > 0$`,md`$\max(0, 1 - x)$ on $\mathbb R$`,md`$x^3$ on $\mathbb R$`,md`$\|Ax - b\|_2$ on $\mathbb R^n$`],a:[0,2,4],why:md`$\log$ is concave. $x^3$ has $f'' = 6x < 0$ for $x < 0$. The hinge is a pointwise max of affine functions, and a norm composed with an affine map is convex.`},
{t:"num",q:md`$f(x) = \tfrac12x^\top Ax$ with $A = \begin{pmatrix}3 & 1\\1 & 3\end{pmatrix}$. What is the condition number $\kappa = L/\mu$?`,a:2,tol:1e-9,why:md`The eigenvalues of $A$ are $4$ and $2$, so $L = 4$, $\mu = 2$ and $\kappa = 2$.`},
{t:"mc",q:md`$f$ is convex and differentiable, and $\nabla f(x^\ast) = 0$. What can you conclude?`,o:[md`$x^\ast$ is a global minimiser of $f$`,md`$x^\ast$ is a local minimiser, but perhaps not global`,md`$x^\ast$ may be a saddle point`,md`Nothing without second-order information`],a:0,why:md`The first-order condition gives $f(y)\ge f(x^\ast) + \nabla f(x^\ast)^\top(y - x^\ast) = f(x^\ast)$ for every $y$.`},
{t:"num",q:md`$X$ takes the values 0 and 2 with probability $\tfrac12$ each. Compute the Jensen gap $\mathbb E[e^X] - e^{\mathbb E X}$ to 4 decimal places.`,a:1.4762,tol:2e-4,why:md`$\mathbb E[e^X] = (1 + e^2)/2\approx4.1945$ and $e^{\mathbb EX} = e\approx2.7183$, a gap of about $1.4762 > 0$, as Jensen requires for convex $e^x$.`},
{t:"mc",q:md`A twice-differentiable $f$ is $L$-smooth. Which statement is equivalent?`,o:[md`$\nabla^2 f(x)\preceq LI$ for all $x$ (for convex $f$: all Hessian eigenvalues lie in $[0, L]$)`,md`$\nabla^2 f(x)\succeq LI$ for all $x$`,md`$|f(x)|\le L$ for all $x$`,md`$\|\nabla f(x)\|\le L$ for all $x$`],a:0,why:md`Smoothness bounds the curvature from above: the gradient changes by at most $L$ per unit of distance. Bounding $\|\nabla f\|$ is Lipschitz continuity of $f$ itself, a different condition.`},
{t:"proof",q:md`Let $f:\mathbb R^n\to\mathbb R$ be convex. Prove that every local minimum of $f$ is a global minimum.`,sol:md`Let $x^\ast$ be a local minimum: there is $r > 0$ with $f(x^\ast)\le f(z)$ whenever $\|z - x^\ast\| < r$. Suppose for contradiction that some $y$ has $f(y) < f(x^\ast)$. For $\theta\in(0, 1]$, let $z_\theta = (1-\theta)x^\ast + \theta y$. By convexity,
$$f(z_\theta)\le(1-\theta)f(x^\ast) + \theta f(y) < f(x^\ast).$$
But $\|z_\theta - x^\ast\| = \theta\|y - x^\ast\| < r$ once $\theta$ is small enough, so $z_\theta$ lies in the neighbourhood where $f\ge f(x^\ast)$. That's a contradiction, so no such $y$ exists. ∎`}
]},
{id:"opt2",title:"Gradient descent, rates and acceleration",
brief:md`
## Gradient descent and the descent lemma

Gradient descent iterates
$$x_{k+1} = x_k - \eta\,\nabla f(x_k).$$
Why does it decrease $f$, and by how much? Apply the $L$-smoothness upper bound from module 1 with $y = x - \eta\nabla f(x)$:
$$f(x_{k+1})\le f(x_k) - \eta\|\nabla f(x_k)\|^2 + \frac{L\eta^2}2\|\nabla f(x_k)\|^2 = f(x_k) - \eta\Big(1 - \frac{L\eta}2\Big)\|\nabla f(x_k)\|^2.$$
Any step $\eta < 2/L$ strictly decreases $f$ unless the gradient is zero. The bound is tightest at $\eta = 1/L$, which gives the **descent lemma**:
$$f\big(x - \tfrac1L\nabla f(x)\big)\le f(x) - \frac1{2L}\|\nabla f(x)\|^2.$$
That's this module's proof problem. Note what it does *not* assume: convexity. It holds for any $L$-smooth function, including a neural network's loss where it is smooth.

**Nonconvex consequence.** Sum the descent lemma over $k = 0, \ldots, K-1$. The left sides telescope:
$$\frac1{2L}\sum_{k<K}\|\nabla f(x_k)\|^2\le f(x_0) - f(x_K)\le f(x_0) - f^\ast,$$
so $\min_{k<K}\|\nabla f(x_k)\|^2\le 2L(f(x_0) - f^\ast)/K$. Gradient descent finds an approximately stationary point at rate $O(1/K)$ in squared gradient norm. Without convexity, that's all you can promise.

## Rates for convex and strongly convex functions

**Convex and $L$-smooth.** With $\eta = 1/L$,
$$f(x_K) - f^\ast\le\frac{L\|x_0 - x^\ast\|^2}{2K}.$$
*Proof idea.* Convexity gives $f(x_k) - f^\ast\le\nabla f(x_k)^\top(x_k - x^\ast)$. Combine it with the descent lemma and expand $\|x_{k+1} - x^\ast\|^2$. Each step's suboptimality is bounded by the *decrease* in squared distance to the optimum, $\frac L2(\|x_k - x^\ast\|^2 - \|x_{k+1} - x^\ast\|^2)$, which telescopes. Since $f(x_k)$ is non-increasing, the last iterate is at least as good as the average. This is the **sublinear** $O(1/K)$ rate: halving the error doubles the work.

**$\mu$-strongly convex and $L$-smooth.** Now the error contracts geometrically:
$$\|x_K - x^\ast\|^2\le\Big(1 - \frac\mu L\Big)^K\|x_0 - x^\ast\|^2 = \Big(1 - \frac1\kappa\Big)^K\|x_0 - x^\ast\|^2.$$
This is **linear convergence**. Reaching accuracy $\varepsilon$ takes $O(\kappa\log(1/\varepsilon))$ iterations, so the condition number is the price of everything.

:::example Seeing $\kappa$ on a quadratic
For $f(x) = \tfrac12x^\top Ax$ with $A = \operatorname{diag}(1, 100)$, gradient descent is $x_{k+1} = (I - \eta A)x_k$, which acts on each coordinate separately. With $\eta = 1/L = 0.01$, coordinate 2 is wiped out in one step ($1 - 0.01\cdot100 = 0$) while coordinate 1 shrinks by only $0.99$ per step. After 300 steps it still holds $0.99^{300}\approx 0.049$ of its original value. Increase $\eta$ to speed up coordinate 1, and coordinate 2 starts oscillating; past $\eta = 2/L$ it diverges. The best compromise, $\eta = 2/(L + \mu)$, gives the contraction $(\kappa - 1)/(\kappa + 1)\approx 0.980$ for both. You can't do better with a fixed step, because one step size must serve both curvatures.
:::

:::check Your loss has $L = 50$. What happens with $\eta = 0.05$? With $\eta = 0.03$?
$2/L = 0.04$. With $\eta = 0.05$, the direction of highest curvature has multiplier $|1 - 0.05\cdot50| = 1.5$ and diverges. With $\eta = 0.03$, the multiplier is $|1 - 1.5| = 0.5$: it oscillates but converges. A learning rate "too high by 25%" is the difference between training and blowing up. The "edge of stability" in module 5 lives exactly at this boundary.
:::

## Momentum and acceleration

Is $O(\kappa)$ unavoidable? No. **Polyak's heavy-ball method** adds a fraction of the previous step:
$$v_{k+1} = \beta v_k - \eta\nabla f(x_k),\qquad x_{k+1} = x_k + v_{k+1}.$$
Picture a heavy ball rolling down the valley of the ill-conditioned quadratic. Its accumulated velocity carries it *along* the shallow floor, while oscillations *across* the steep walls partly cancel from step to step. On quadratics, with $\eta = 4/(\sqrt L + \sqrt\mu)^2$ and $\beta = \big(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\big)^2$, the contraction per step improves to about $1 - 2/\sqrt\kappa$. For $\kappa = 100$ that's $0.82$ instead of $0.98$: the accuracy gradient descent reaches in 300 steps takes heavy ball about 30. Heavy ball can fail to converge on general smooth convex functions, though.

**Nesterov's accelerated gradient** (1983) fixes that by evaluating the gradient at a look-ahead point:
$$x_{k+1} = y_k - \tfrac1L\nabla f(y_k),\qquad y_{k+1} = x_{k+1} + \beta_k(x_{k+1} - x_k).$$
It achieves $f(x_K) - f^\ast = O(L\|x_0 - x^\ast\|^2/K^2)$ for smooth convex $f$, and $O\big((1 - 1/\sqrt\kappa)^K\big)$ with $\beta = \frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}$ for strongly convex $f$. So $\sqrt\kappa$ replaces $\kappa$.

**These rates are optimal.** Nemirovski and Yudin, and Nesterov, constructed quadratic functions on which *any* method that only combines gradients must need $\Omega(\sqrt\kappa\log(1/\varepsilon))$ iterations, or $\Omega(1/\sqrt\varepsilon)$ in the merely convex case. Acceleration closes the gap exactly. This is one of the cleanest results in the theory of algorithms: a provably optimal algorithm, together with the proof that nothing better exists.

:::pitfall Acceleration is not free
Nesterov's method is not monotone: $f(x_k)$ can increase for a while, and with a misestimated $\mu$ it can oscillate badly. Momentum also *amplifies noise*, which matters with stochastic gradients (module 4). Practical fixes include adaptive restart (reset the momentum whenever $f$ increases) and, in deep learning, momentum coefficients around 0.9 with tuned learning rates rather than theoretical values.
:::

## Choosing the step size in practice

$L$ is rarely known. There are three common answers. A **backtracking line search** (DE 103) finds a step satisfying the Armijo condition, which is cheap when $f$ is cheap to evaluate. **Polyak's step** $\eta_k = (f(x_k) - f^\ast)/\|\nabla f(x_k)\|^2$ works when $f^\ast$ is known, for example 0 for an interpolating model. In deep learning, **sweep the learning rate on a log grid**: train briefly at $10^{-5}, 10^{-4.5}, \ldots, 10^{-1}$ and pick something just below where training becomes unstable. The lab makes every claim in this briefing measurable.
`,
read:[
{min:150,t:"Boyd and Vandenberghe, Convex Optimization, sections 9.1–9.3 (unconstrained minimisation, descent methods, gradient descent)",u:"https://web.stanford.edu/~boyd/cvxbook/",req:true},
{min:180,t:"Bubeck, Convex Optimization: Algorithms and Complexity, sections 3.1–3.2 and 3.6–3.7",u:"https://arxiv.org/abs/1405.4980",req:true,note:"Gradient descent for smooth and strongly convex functions, the lower bounds, and Nesterov's method, with complete proofs."},
{min:60,t:"Gabriel Goh, Why Momentum Really Works, Distill (2017)",u:"https://distill.pub/2017/momentum/",req:false,note:"Interactive analysis of momentum on quadratics. Play with every slider."},
{min:240,t:"Nocedal and Wright, Numerical Optimization, ch. 3 (line search methods)",u:"https://link.springer.com/book/10.1007/978-0-387-40065-5",req:false}],
ex:[
{t:"num",q:md`Gradient descent on a convex quadratic with $L = 10$. What is the supremum of fixed step sizes for which it converges from every starting point?`,a:0.2,tol:1e-9,why:md`Along the top eigenvector, the error is multiplied by $1 - \eta L$ each step, which needs $|1 - \eta L| < 1$, so $\eta < 2/L = 0.2$.`},
{t:"num",q:md`For a quadratic with $\kappa = 100$, what is the per-step contraction factor of gradient descent with the best fixed step $\eta = 2/(L + \mu)$? (4 decimal places)`,a:0.980198,tol:1e-4,why:md`$(\kappa - 1)/(\kappa + 1) = 99/101\approx0.9802$.`},
{t:"num",q:md`Gradient descent with $\eta = 0.01$ on $f(x) = \tfrac12(x_1^2 + 100x_2^2)$ from $x_0 = (1, 1)$. What is $x_1$ after 100 steps? (4 decimal places)`,a:0.366032,tol:1e-4,why:md`Coordinate 1 is multiplied by $1 - 0.01 = 0.99$ each step, so $0.99^{100}\approx0.3660$. Coordinate 2 is zeroed in one step.`},
{t:"mc",q:md`For $\mu$-strongly convex, $L$-smooth $f$, how many iterations does Nesterov's accelerated method need to reach accuracy $\varepsilon$?`,o:[md`$O(\sqrt\kappa\log(1/\varepsilon))$`,md`$O(\kappa\log(1/\varepsilon))$`,md`$O(1/\varepsilon^2)$`,md`$O(\log\kappa\log(1/\varepsilon))$`],a:0,why:md`Acceleration replaces $\kappa$ with $\sqrt\kappa$, and that matches the lower bound for first-order methods.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The descent lemma requires f to be convex","Tuned heavy-ball momentum converges at the accelerated rate on strongly convex quadratics","Nesterov's method decreases f at every iteration",md`No first-order method can beat $\Omega(\sqrt\kappa\log(1/\varepsilon))$ iterations on the worst-case smooth strongly convex function`],a:[1,3],why:md`The descent lemma needs only $L$-smoothness. Nesterov's method is not monotone. The lower bound is the Nemirovski–Yudin–Nesterov result.`},
{t:"proof",q:md`Let $f$ be $L$-smooth, so that $f(y)\le f(x) + \nabla f(x)^\top(y - x) + \frac L2\|y - x\|^2$ for all $x, y$. Prove the descent lemma: $f\big(x - \tfrac1L\nabla f(x)\big)\le f(x) - \frac1{2L}\|\nabla f(x)\|^2$. Then show that gradient descent with $\eta = 1/L$ satisfies $\min_{k<K}\|\nabla f(x_k)\|^2\le\frac{2L(f(x_0) - f^\ast)}{K}$.`,sol:md`Put $y = x - \frac1L\nabla f(x)$, so $y - x = -\frac1L\nabla f(x)$. The smoothness bound gives
$$f(y)\le f(x) - \frac1L\|\nabla f(x)\|^2 + \frac L2\cdot\frac1{L^2}\|\nabla f(x)\|^2 = f(x) - \frac1{2L}\|\nabla f(x)\|^2.$$
For the second claim, apply this at each iterate: $\frac1{2L}\|\nabla f(x_k)\|^2\le f(x_k) - f(x_{k+1})$. Summing over $k = 0..K-1$, the right side telescopes to $f(x_0) - f(x_K)\le f(x_0) - f^\ast$. The minimum of $K$ numbers is at most their average, so $\min_k\|\nabla f(x_k)\|^2\le\frac{2L(f(x_0) - f^\ast)}{K}$. ∎`}
],
lab:{title:"Lab: racing gradient descent, heavy ball and Nesterov",pkgs:["numpy"],
prompt:md`Implement, returning **every iterate** including $x_0$ as an array of shape \`(iters + 1, n)\`:

1. \`gd(grad, x0, lr, iters)\`: plain gradient descent.
2. \`heavy_ball(grad, x0, lr, beta, iters)\`: $v \leftarrow \beta v - \eta\nabla f(x)$, then $x \leftarrow x + v$, starting from $v = 0$.
3. \`nesterov(grad, x0, L, mu, iters)\`: the constant-momentum strongly convex version: $x_{k+1} = y_k - \nabla f(y_k)/L$, $y_{k+1} = x_{k+1} + \beta(x_{k+1} - x_k)$ with $\beta = \frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}$ and $y_0 = x_0$.
4. \`logistic(w, X, y)\`: return \`(loss, grad)\` for the mean logistic loss with labels in $\{0, 1\}$. Use \`np.logaddexp\` for stability.

The tests run all three methods on $f(x) = \tfrac12(x_1^2 + 100x_2^2)$ and check the rates from the briefing, then check that step $1/L$ with $L = \|X\|_2^2/(4n)$ decreases the logistic loss monotonically.`,
starter:md`import numpy as np

def gd(grad, x0, lr, iters):
    pass

def heavy_ball(grad, x0, lr, beta, iters):
    pass

def nesterov(grad, x0, L, mu, iters):
    pass

def logistic(w, X, y):
    pass
`,
tests:md`import numpy as np
A = np.diag([1.0, 100.0])
grad = lambda x: A @ x
f = lambda x: 0.5 * x @ A @ x
x0 = np.array([1.0, 1.0])
xs = gd(grad, x0, 0.01, 300)
assert xs.shape == (301, 2), "return all iterates, including x0"
fs = [f(x) for x in xs]
assert all(b <= a + 1e-15 for a, b in zip(fs, fs[1:])), "with step 1/L the objective never increases"
assert abs(xs[-1][0] - 0.99 ** 300) < 1e-12, "the slow coordinate contracts by (1 - mu/L) per step"
blow = gd(grad, x0, 2.2 / 100, 100)
assert np.linalg.norm(blow[-1]) > 1e3, "a step above 2/L must diverge"
xn = nesterov(grad, x0, 100.0, 1.0, 300)
assert np.linalg.norm(xn[-1]) < 1e-9, f"Nesterov should be far ahead: {np.linalg.norm(xn[-1]):.2e}"
k = 100.0
lr_hb = 4 / (np.sqrt(100) + 1) ** 2
beta_hb = ((np.sqrt(k) - 1) / (np.sqrt(k) + 1)) ** 2
xh = heavy_ball(grad, x0, lr_hb, beta_hb, 300)
assert np.linalg.norm(xh[-1]) < 1e-9, "tuned heavy ball converges at the accelerated rate on a quadratic"
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5)); w_true = rng.normal(size=5)
y = (rng.random(200) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
w = rng.normal(size=5)
l, g = logistic(w, X, y)
h = 1e-6
num = np.array([(logistic(w + h * e, X, y)[0] - logistic(w - h * e, X, y)[0]) / (2 * h) for e in np.eye(5)])
assert np.allclose(g, num, atol=1e-7), "logistic gradient fails the gradient check"
L = np.linalg.norm(X, 2) ** 2 / (4 * len(y))
ws = gd(lambda w: logistic(w, X, y)[1], np.zeros(5), 1 / L, 300)
ls = [logistic(w, X, y)[0] for w in ws]
assert all(b <= a + 1e-12 for a, b in zip(ls, ls[1:])), "logistic loss should decrease monotonically with step 1/L"
print(f"after 300 steps: GD {np.linalg.norm(xs[-1]):.2e}, Nesterov {np.linalg.norm(xn[-1]):.2e}, heavy ball {np.linalg.norm(xh[-1]):.2e}")
print("all good")
`,
solution:md`import numpy as np

def gd(grad, x0, lr, iters):
    x = np.array(x0, dtype=float)
    xs = [x.copy()]
    for _ in range(iters):
        x = x - lr * grad(x)
        xs.append(x.copy())
    return np.array(xs)

def heavy_ball(grad, x0, lr, beta, iters):
    x = np.array(x0, dtype=float)
    v = np.zeros_like(x)
    xs = [x.copy()]
    for _ in range(iters):
        v = beta * v - lr * grad(x)
        x = x + v
        xs.append(x.copy())
    return np.array(xs)

def nesterov(grad, x0, L, mu, iters):
    kappa = L / mu
    beta = (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)
    x = np.array(x0, dtype=float)
    y = x.copy()
    xs = [x.copy()]
    for _ in range(iters):
        x_new = y - grad(y) / L
        y = x_new + beta * (x_new - x)
        x = x_new
        xs.append(x.copy())
    return np.array(xs)

def logistic(w, X, y):
    z = X @ w
    loss = np.mean(np.logaddexp(0, z) - y * z)
    p = 1 / (1 + np.exp(-z))
    return loss, X.T @ (p - y) / len(y)
`}},
{id:"opt3",title:"Duality, KKT conditions and constraints as prices",
brief:md`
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
`,
read:[
{min:300,t:"Boyd and Vandenberghe, Convex Optimization, ch. 5, sections 5.1–5.5 (duality, optimality conditions)",u:"https://web.stanford.edu/~boyd/cvxbook/",req:true,note:"Read 5.5.3 on KKT twice. Do exercises 5.1 and 5.13."},
{min:150,t:"Stanford EE364a lectures on duality (Boyd, lectures 8–9)",u:"https://web.stanford.edu/class/ee364a/",req:true},
{min:120,t:"Christopher Burges, A Tutorial on Support Vector Machines for Pattern Recognition (1998)",u:"https://www.microsoft.com/en-us/research/publication/a-tutorial-on-support-vector-machines-for-pattern-recognition/",req:false,note:"The SVM dual and the kernel trick derived from KKT."},
{min:60,t:"Rafailov et al., Direct Preference Optimization (NeurIPS 2023), sections 4–5",u:"https://arxiv.org/abs/2305.18290",req:false,note:"The closed-form KL-regularised policy from this briefing, turned into a training objective."}],
ex:[
{t:"num",q:md`Minimise $(x - 3)^2$ subject to $x\le1$. What is the optimal Lagrange multiplier $\lambda^\ast$?`,a:4,tol:1e-9,why:md`$\mathcal L = (x-3)^2 + \lambda(x - 1)$. The constraint is active at $x^\ast = 1$, and stationarity gives $2(1 - 3) + \lambda = 0$, so $\lambda^\ast = 4\ge0$.`},
{t:"num",q:md`Project $v = (1.2, 0.4, -0.5)$ onto the probability simplex. What is the first coordinate of the projection?`,a:0.9,tol:1e-9,why:md`With threshold $\tau = 0.3$ (from $r = 2$: $(1.6 - 1)/2$), the projection is $(0.9, 0.1, 0)$.`},
{t:"mc",q:md`At an optimum satisfying the KKT conditions, an inequality constraint is **not** tight: $f_i(x^\ast) < 0$. What does complementary slackness say?`,o:[md`Its multiplier is zero: $\lambda_i^\ast = 0$`,md`Its multiplier is positive`,md`The problem has no strong duality`,md`The constraint must be removed for the solution to be optimal`],a:0,why:md`$\lambda_i^\ast f_i(x^\ast) = 0$ with $f_i(x^\ast)\ne0$ forces $\lambda_i^\ast = 0$. A slack constraint has zero shadow price.`},
{t:"multi",q:md`Which hold for **every** optimisation problem, convex or not? Select all that apply.`,o:["The dual function is concave","Weak duality: the dual optimum is at most the primal optimum","Strong duality: the gap is zero","The KKT conditions are sufficient for optimality"],a:[0,1],why:md`Concavity of $g$ and weak duality need no assumptions. Strong duality and sufficiency of KKT need convexity plus a constraint qualification such as Slater's.`},
{t:"num",q:md`A reference policy is uniform over two responses with rewards $r = (1, 0)$. With KL coefficient $\beta = 0.5$, what probability does the optimal KL-regularised policy give response 1? (4 decimal places)`,a:0.880797,tol:1e-4,why:md`$\pi^\ast\propto\pi_{\text{ref}}e^{r/\beta} = (0.5e^2, 0.5)$, so $\pi^\ast(1) = e^2/(e^2 + 1)\approx0.8808$.`},
{t:"proof",q:md`For the problem $\min f_0(x)$ subject to $f_i(x)\le0$ and $h_j(x) = 0$, with Lagrangian $\mathcal L(x,\lambda,\nu) = f_0(x) + \sum_i\lambda_if_i(x) + \sum_j\nu_jh_j(x)$ and dual function $g(\lambda,\nu) = \inf_x\mathcal L(x,\lambda,\nu)$, prove weak duality: $g(\lambda,\nu)\le p^\ast$ for every $\lambda\ge0$ and every $\nu$. Prove also that $g$ is concave.`,sol:md`Let $\tilde x$ be any feasible point. Then $f_i(\tilde x)\le0$ and $\lambda_i\ge0$ give $\sum_i\lambda_if_i(\tilde x)\le0$, and $h_j(\tilde x) = 0$ gives $\sum_j\nu_jh_j(\tilde x) = 0$. Hence
$$g(\lambda,\nu) = \inf_x\mathcal L(x,\lambda,\nu)\le\mathcal L(\tilde x,\lambda,\nu)\le f_0(\tilde x).$$
Taking the infimum over feasible $\tilde x$ gives $g(\lambda,\nu)\le p^\ast$.

Concavity: for each fixed $x$, the map $(\lambda,\nu)\mapsto\mathcal L(x,\lambda,\nu)$ is affine. A pointwise infimum of affine functions is concave, because $\inf_x(a_x\theta + b_x)$ satisfies the reverse of the convexity inequality: the infimum of a sum is at least the sum of the infima. No convexity of $f_0$ or $f_i$ was used. ∎`}
],
lab:{title:"Lab: projections, KKT certificates and the KL-regularised policy",pkgs:["numpy"],
prompt:md`1. \`project_simplex(v)\`: the Euclidean projection onto $\{x\ge0, \sum_ix_i = 1\}$ by the sort-and-threshold algorithm from the briefing.
2. \`simplex_lsq(A, b, iters=5000)\`: minimise $\tfrac12\|Ax - b\|^2$ over the simplex by projected gradient descent with step $1/\|A\|_2^2$, starting from the uniform point.
3. \`kkt_gap(g, x, tol=1e-9)\`: given the gradient $g$ of the objective at a simplex point $x$, return the largest violation of the KKT conditions. On the support ($x_i > $ tol) all $g_i$ must equal a common value $-\nu$ (estimate it as the negative mean of $g$ on the support). Off the support, $g_i + \nu\ge0$. Return the maximum of $|g_i + \nu|$ on the support and $\max(0, -(g_i + \nu))$ off it.
4. \`kl_regularized_policy(ref, r, beta)\`: the maximiser of $\mathbb E_\pi[r] - \beta\,\mathrm{KL}(\pi\|\text{ref})$ over distributions, computed stably in log space.`,
starter:md`import numpy as np

def project_simplex(v):
    pass

def simplex_lsq(A, b, iters=5000):
    pass

def kkt_gap(g, x, tol=1e-9):
    pass

def kl_regularized_policy(ref, r, beta):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
p = project_simplex([1.0, 0.5, 0.2])
assert np.allclose(p, [0.75, 0.25, 0.0]), f"projection of (1, 0.5, 0.2) should be (0.75, 0.25, 0), got {p}"
for _ in range(200):
    v = rng.normal(size=6) * 2
    p = project_simplex(v)
    assert abs(p.sum() - 1) < 1e-12 and (p >= 0).all(), "the projection must lie on the simplex"
    for _ in range(20):
        q = rng.dirichlet(np.ones(6))
        assert np.sum((v - p) ** 2) <= np.sum((v - q) ** 2) + 1e-12, "some simplex point is closer than your projection"
assert np.allclose(project_simplex([0.2, 0.3, 0.5]), [0.2, 0.3, 0.5]), "points already on the simplex stay put"
A = rng.normal(size=(30, 8)); x_true = np.array([0.5, 0.3, 0.2, 0, 0, 0, 0, 0])
b = A @ x_true + 0.3 * rng.normal(size=30)
x = simplex_lsq(A, b)
g = A.T @ (A @ x - b)
assert abs(x.sum() - 1) < 1e-9 and (x >= 0).all()
gap = kkt_gap(g, x, tol=1e-8)
assert gap < 1e-6, f"KKT conditions should hold at the solution, gap = {gap:.2e}"
assert kkt_gap(g, np.full(8, 1 / 8)) > 1e-2, "the uniform point is not optimal, so the gap should be large"
ref = np.array([0.5, 0.3, 0.2]); r = np.array([1.0, 2.0, 0.0])
for beta in [0.1, 1.0, 10.0]:
    pi = kl_regularized_policy(ref, r, beta)
    J = lambda q: q @ r - beta * np.sum(q * np.log(q / ref))
    for _ in range(300):
        q = rng.dirichlet(np.ones(3))
        assert J(pi) >= J(q) - 1e-12, "the closed form should maximise E[r] - beta * KL(q || ref)"
assert np.allclose(kl_regularized_policy(ref, r, 1e6), ref, atol=1e-5), "huge beta keeps the reference policy"
assert kl_regularized_policy(ref, np.array([1000.0, 0, 0]), 0.01).max() <= 1.0, "must be numerically stable"
print("projection, KKT check and KL-regularised policy all verified")
print("all good")
`,
solution:md`import numpy as np

def project_simplex(v):
    v = np.asarray(v, dtype=float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    k = np.arange(1, len(v) + 1)
    r = k[u - (css - 1) / k > 0][-1]
    tau = (css[r - 1] - 1) / r
    return np.maximum(v - tau, 0.0)

def simplex_lsq(A, b, iters=5000):
    n = A.shape[1]
    L = np.linalg.norm(A, 2) ** 2
    x = np.full(n, 1.0 / n)
    for _ in range(iters):
        x = project_simplex(x - A.T @ (A @ x - b) / L)
    return x

def kkt_gap(g, x, tol=1e-9):
    g, x = np.asarray(g, float), np.asarray(x, float)
    on = x > tol
    nu = -np.mean(g[on])
    stat = np.max(np.abs(g[on] + nu))
    off = np.max(np.maximum(0.0, -(g[~on] + nu))) if (~on).any() else 0.0
    return float(max(stat, off))

def kl_regularized_policy(ref, r, beta):
    logits = np.log(np.asarray(ref, float)) + np.asarray(r, float) / beta
    logits -= logits.max()
    p = np.exp(logits)
    return p / p.sum()
`}},
{id:"opt4",title:"Stochastic optimisation: SGD, momentum, Adam and AdamW",
brief:md`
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
`,
read:[
{min:240,t:"Bottou, Curtis and Nocedal, Optimization Methods for Large-Scale Machine Learning, SIAM Review 60(2), 2018, sections 1–4",u:"https://arxiv.org/abs/1606.04838",req:true,note:"Why SGD beats batch methods for learning, and its convergence theory with fixed and diminishing steps."},
{min:60,t:"Kingma and Ba, Adam: A Method for Stochastic Optimization (ICLR 2015)",u:"https://arxiv.org/abs/1412.6980",req:true,note:"Read sections 1–3, including the bias-correction derivation."},
{min:45,t:"Loshchilov and Hutter, Decoupled Weight Decay Regularization (ICLR 2019)",u:"https://arxiv.org/abs/1711.05101",req:false,note:"The AdamW paper."},
{min:150,t:"Goodfellow, Bengio and Courville, Deep Learning, ch. 8 (optimisation for training deep models)",u:"https://www.deeplearningbook.org/contents/optimization.html",req:false}],
ex:[
{t:"num",q:md`Adam with $\eta = 0.003$, default $\beta_1$, $\beta_2$ and negligible $\epsilon$ takes its first step from a nonzero gradient. What is the magnitude of the change in each coordinate?`,a:0.003,tol:1e-9,why:md`After bias correction $\hat m_1 = g_1$ and $\hat v_1 = g_1^2$, so each coordinate moves by $\eta\,|g_1|/|g_1| = \eta$.`},
{t:"num",q:md`The batch size increases from 32 to 512. By what factor does the standard deviation of the minibatch gradient noise change?`,a:0.25,tol:1e-9,why:md`The variance scales as $1/b$, so the standard deviation scales as $\sqrt{32/512} = 1/4$.`},
{t:"mc",q:md`What is the difference between Adam with L2 regularisation and AdamW?`,o:["AdamW applies weight decay directly to the weights, outside the adaptive normalisation; Adam + L2 adds the penalty gradient, which then gets normalised per coordinate","They are identical; AdamW is just a different name","AdamW removes the second-moment estimate","AdamW decays the learning rate instead of the weights"],a:0,why:md`With L2 in the gradient, Adam divides $\lambda w$ by $\sqrt{\hat v}$, so weights with large gradient history are hardly decayed. AdamW shrinks every weight by the same factor $(1 - \eta\lambda)$.`},
{t:"mc",q:md`Which step-size schedule satisfies the Robbins–Monro conditions $\sum_k\eta_k = \infty$ and $\sum_k\eta_k^2 < \infty$?`,o:[md`$\eta_k = 1/k$`,md`$\eta_k = 0.01$ (constant)`,md`$\eta_k = 1/k^2$`,md`$\eta_k = 1/\sqrt k$`],a:0,why:md`$\sum 1/k$ diverges and $\sum 1/k^2$ converges. A constant step fails the second condition, $1/k^2$ fails the first, and $1/\sqrt k$ fails the second.`},
{t:"num",q:md`SGD with momentum $v \leftarrow \beta v + g$ uses $\beta = 0.95$. If the gradient were constant, what multiple of the plain-SGD step would the velocity eventually produce?`,a:20,tol:1e-9,why:md`The fixed point of $v = \beta v + g$ is $v = g/(1-\beta) = 20g$.`},
{t:"proof",q:md`$F(w) = \frac1n\sum_{i=1}^n\ell_i(w)$. A minibatch of $b$ indices $i_1, \ldots, i_b$ is drawn independently and uniformly with replacement, and $g = \frac1b\sum_{j=1}^b\nabla\ell_{i_j}(w)$. Prove that $\mathbb E[g] = \nabla F(w)$ and that $\mathbb E\|g - \nabla F(w)\|^2 = \sigma^2/b$, where $\sigma^2 = \frac1n\sum_i\|\nabla\ell_i(w) - \nabla F(w)\|^2$.`,sol:md`Each term $G_j = \nabla\ell_{i_j}(w)$ has $\mathbb E[G_j] = \frac1n\sum_i\nabla\ell_i(w) = \nabla F(w)$, so by linearity $\mathbb E[g] = \nabla F(w)$.

Let $D_j = G_j - \nabla F(w)$. These are i.i.d. with mean zero and $\mathbb E\|D_j\|^2 = \sigma^2$. Then
$$\mathbb E\|g - \nabla F\|^2 = \frac1{b^2}\,\mathbb E\Big\|\sum_jD_j\Big\|^2 = \frac1{b^2}\Big(\sum_j\mathbb E\|D_j\|^2 + \sum_{j\ne k}\mathbb E[D_j]^\top\mathbb E[D_k]\Big) = \frac{b\sigma^2}{b^2} = \frac{\sigma^2}{b},$$
since the cross terms vanish by independence and zero mean. ∎`}
],
lab:{title:"Lab: SGD, momentum, Adam and AdamW from scratch",pkgs:["numpy"],
prompt:md`Each optimiser step takes the current weights \`w\`, a gradient \`g\` and a mutable \`state\` dict (empty on the first call), and returns the new weights.

1. \`momentum_step(w, g, state, lr, beta=0.9)\`: PyTorch-style $v\leftarrow\beta v + g$, $w\leftarrow w - \eta v$.
2. \`adam_step(w, g, state, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, decoupled=False)\`: Adam with bias correction. If \`wd > 0\` and not \`decoupled\`, add \`wd * w\` to the gradient (L2). If \`decoupled\`, subtract \`lr * wd * w\` from the weights in addition to the Adam step (AdamW), both computed from the old \`w\`.
3. \`logistic_loss_grad(w, X, y)\` returns \`(loss, grad)\` for the mean logistic loss.
4. \`train_logreg(X, y, method, lr, epochs, batch, rng)\`: minibatch training from \`w = 0\` with \`method\` in \`"sgd"\`, \`"momentum"\`, \`"adam"\`, shuffling with \`rng.permutation\` each epoch. Return \`(w, full_training_loss)\`.

The tests check Adam's first step and scale invariance, the momentum fixed point, the AdamW versus L2 difference, and that all three train a badly scaled logistic regression.`,
starter:md`import numpy as np

def momentum_step(w, g, state, lr, beta=0.9):
    pass

def adam_step(w, g, state, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, decoupled=False):
    pass

def logistic_loss_grad(w, X, y):
    pass

def train_logreg(X, y, method, lr, epochs, batch, rng):
    pass
`,
tests:md`import numpy as np
w = np.array([1.0, -2.0, 3.0]); g = np.array([0.5, -4.0, 1e-3])
s = {}
w1 = adam_step(w, g, s, lr=0.01)
assert np.allclose(w1, w - 0.01 * np.sign(g), atol=1e-6), "with bias correction, Adam's first step is lr * sign(g) per coordinate"
s2 = {}
assert np.allclose(adam_step(w, 1000 * g, s2, lr=0.01), w1, atol=1e-6), "Adam is invariant to rescaling the gradient"
s = {}
for _ in range(500):
    wm = momentum_step(np.zeros(1), np.ones(1), s, lr=1.0)
assert abs(s["v"][0] - 10.0) < 1e-6, "with constant gradient the velocity tends to 1/(1 - beta)"
z = np.zeros(3)
sd, sc = {}, {}
wd_ = adam_step(w, z, sd, lr=0.1, wd=0.5, decoupled=True)
assert np.allclose(wd_, w * (1 - 0.1 * 0.5)), "decoupled decay with zero gradient shrinks w by (1 - lr * wd)"
wc = adam_step(w, z, sc, lr=0.1, wd=0.5, decoupled=False)
assert np.allclose(wc, w - 0.1 * np.sign(w), atol=1e-6), "L2-in-the-gradient is normalised away by Adam: every weight moves by lr"
rng = np.random.default_rng(0)
n, d = 2000, 10
X = rng.normal(size=(n, d)) * np.linspace(0.1, 3, d)
w_true = rng.normal(size=d)
y = (rng.random(n) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
_, l_adam = train_logreg(X, y, "adam", 0.05, 10, 32, np.random.default_rng(1))
_, l_mom = train_logreg(X, y, "momentum", 0.01, 10, 32, np.random.default_rng(1))
_, l_sgd = train_logreg(X, y, "sgd", 0.01, 10, 32, np.random.default_rng(1))
l0 = np.log(2)
assert l_adam < 0.5 * l0 and l_mom < 0.6 * l0, f"training should reduce the loss well below log 2: adam {l_adam:.3f}, momentum {l_mom:.3f}"
print(f"final loss after 10 epochs: SGD {l_sgd:.4f}, momentum {l_mom:.4f}, Adam {l_adam:.4f}")
print("all good")
`,
solution:md`import numpy as np

def momentum_step(w, g, state, lr, beta=0.9):
    v = beta * state.get("v", np.zeros_like(w)) + g
    state["v"] = v
    return w - lr * v

def adam_step(w, g, state, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, decoupled=False):
    if wd and not decoupled:
        g = g + wd * w
    t = state.get("t", 0) + 1
    m = b1 * state.get("m", np.zeros_like(w)) + (1 - b1) * g
    v = b2 * state.get("v", np.zeros_like(w)) + (1 - b2) * g * g
    state.update(t=t, m=m, v=v)
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    step = lr * m_hat / (np.sqrt(v_hat) + eps)
    if wd and decoupled:
        step = step + lr * wd * w
    return w - step

def logistic_loss_grad(w, X, y):
    z = X @ w
    loss = np.mean(np.logaddexp(0, z) - y * z)
    return loss, X.T @ (1 / (1 + np.exp(-z)) - y) / len(y)

def train_logreg(X, y, method, lr, epochs, batch, rng):
    w = np.zeros(X.shape[1])
    state = {}
    n = len(y)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch):
            b = idx[s:s + batch]
            _, g = logistic_loss_grad(w, X[b], y[b])
            if method == "sgd":
                w = w - lr * g
            elif method == "momentum":
                w = momentum_step(w, g, state, lr)
            elif method == "adam":
                w = adam_step(w, g, state, lr)
            else:
                raise ValueError(method)
    return w, logistic_loss_grad(w, X, y)[0]
`}},
{id:"opt5",title:"Proximal methods, sparsity and the nonconvex landscape",
brief:md`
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
`,
read:[
{min:180,t:"Parikh and Boyd, Proximal Algorithms, Foundations and Trends in Optimization (2014), ch. 1–4",u:"https://web.stanford.edu/~boyd/papers/prox_algs.html",req:true,note:"Proximal operators, their properties, and proximal gradient methods."},
{min:90,t:"Beck and Teboulle, A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems, SIAM J. Imaging Sciences 2(1), 2009",u:"https://epubs.siam.org/doi/10.1137/080716542",req:true,note:"The FISTA paper. Read sections 1–4."},
{min:60,t:"Cohen et al., Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability (ICLR 2021)",u:"https://arxiv.org/abs/2103.00065",req:false},
{min:60,t:"Lee, Simchowitz, Jordan and Recht, Gradient Descent Only Converges to Minimizers (COLT 2016)",u:"https://arxiv.org/abs/1602.04915",req:false}],
ex:[
{t:"num",q:md`Compute the soft-thresholding value $S_{0.5}(-1.7)$.`,a:-1.2,tol:1e-9,why:md`$\operatorname{sign}(-1.7)\max(1.7 - 0.5, 0) = -1.2$.`},
{t:"num",q:md`For the lasso $\frac12\|y - Xw\|^2 + \lambda\|w\|_1$ with $X^\top y = (3, -5, 2)$, what is the smallest $\lambda$ for which $w^\ast = 0$?`,a:5,tol:1e-9,why:md`At $w = 0$ the residual is $y$, and the KKT condition for an all-zero solution is $|X_j^\top y|\le\lambda$ for every $j$. So $\lambda\ge\|X^\top y\|_\infty = 5$.`},
{t:"mc",q:md`Why does $\ell_1$ regularisation produce exact zeros while $\ell_2$ regularisation doesn't?`,o:[md`The $\ell_1$ ball has corners on the coordinate axes, and its prox (soft thresholding) maps a whole interval around 0 to exactly 0`,md`$\ell_1$ is not convex`,md`$\ell_1$ penalises large weights more heavily than $\ell_2$`,md`$\ell_2$ regularisation only works with gradient descent`],a:0,why:md`The $\ell_2$ prox is a uniform rescaling $v/(1 + \eta\lambda)$, which is never exactly zero for $v\ne0$.`},
{t:"num",q:md`ISTA's error decays like $C/K$ and FISTA's like $C'/K^2$. To cut the error by a further factor of 10,000, by what factor must FISTA's iteration count grow?`,a:100,tol:1e-9,why:md`$K^2$ must grow by $10^4$, so $K$ grows by $100$. ISTA would need $10^4$ times as many iterations.`},
{t:"mc",q:md`Cohen et al. (2021) observed the "edge of stability" in full-batch gradient descent on neural networks. What is it?`,o:[md`The sharpness $\lambda_{\max}$ of the Hessian rises until it hovers near $2/\eta$, while the loss keeps decreasing non-monotonically`,"Training always diverges for large learning rates","The loss decreases monotonically whenever the step is below 2/L","Gradient descent converges to saddle points"],a:0,why:md`Classical theory treats the curvature as fixed and asks for $\eta < 2/L$. In practice, the dynamics adapt the curvature to the step size.`},
{t:"proof",q:md`Derive the proximal operator of $g(x) = \lambda|x|$ on $\mathbb R$ with step $t > 0$: show that $\arg\min_x\big(\lambda|x| + \frac1{2t}(x - v)^2\big) = \operatorname{sign}(v)\max(|v| - t\lambda, 0)$.`,sol:md`The objective $h(x)$ is strictly convex, so it has a unique minimiser, characterised by $0\in\partial h(x)$, that is, $0\in\lambda\,\partial|x| + \frac1t(x - v)$.

If $x > 0$: $\lambda + (x - v)/t = 0$, so $x = v - t\lambda$, which is consistent iff $v > t\lambda$.

If $x < 0$: $-\lambda + (x - v)/t = 0$, so $x = v + t\lambda$, which is consistent iff $v < -t\lambda$.

If $x = 0$: we need $0\in[-\lambda, \lambda] - v/t$, that is, $|v|\le t\lambda$.

These three cases cover every $v$ exactly once, and together they say $x^\ast = \operatorname{sign}(v)\max(|v| - t\lambda, 0)$. ∎`}
],
lab:{title:"Lab: ISTA and FISTA for the lasso",pkgs:["numpy"],
prompt:md`The lasso objective here is $\frac12\|y - Xw\|^2 + \lambda\|w\|_1$ (no $1/n$).

1. \`soft_threshold(x, t)\`: elementwise $\operatorname{sign}(x)\max(|x| - t, 0)$.
2. \`lasso_obj(X, y, w, lam)\`: the objective value.
3. \`ista(X, y, lam, iters)\`: proximal gradient from $w = 0$ with step $1/L$, $L = \|X\|_2^2$. Return \`(w, history)\`, where \`history\` holds the objective at every iterate including the start (length \`iters + 1\`).
4. \`fista(X, y, lam, iters)\`: Beck–Teboulle acceleration with $t_1 = 1$, same return format.

The tests build an ill-conditioned sparse-recovery problem, check that ISTA is monotone, that both methods reach the same optimum, that the solution satisfies the lasso KKT conditions and recovers the true support, and that FISTA is far ahead after 100 iterations.`,
starter:md`import numpy as np

def soft_threshold(x, t):
    pass

def lasso_obj(X, y, w, lam):
    pass

def ista(X, y, lam, iters):
    pass

def fista(X, y, lam, iters):
    pass
`,
tests:md`import numpy as np
assert np.allclose(soft_threshold(np.array([2.5, -0.4, -3.0, 1.0]), 1.0), [1.5, 0.0, -2.0, 0.0])
rng = np.random.default_rng(0)
n, d = 60, 100
X = rng.normal(size=(n, d))
X[:, 1] = X[:, 0] + 0.05 * rng.normal(size=n)       # a nearly duplicated column makes it ill-conditioned
w_true = np.zeros(d); w_true[[3, 17, 42, 71, 90]] = [3, -2, 2.5, -3, 1.5]
y = X @ w_true + 0.1 * rng.normal(size=n)
lam = 2.0
wi, hi = ista(X, y, lam, 3000)
assert len(hi) == 3001, "history should include the starting objective"
assert all(b <= a + 1e-9 for a, b in zip(hi, hi[1:])), "ISTA's objective must never increase"
wf, hf = fista(X, y, lam, 3000)
assert abs(hf[-1] - hi[-1]) < 1e-6 * hi[-1], "ISTA and FISTA should reach the same optimum"
r = X.T @ (y - X @ wf)
nz = np.abs(wf) > 1e-6
assert np.allclose(r[nz], lam * np.sign(wf[nz]), atol=1e-3), "KKT: on the support, X_j^T r = lam * sign(w_j)"
assert np.all(np.abs(r[~nz]) <= lam + 1e-3), "KKT: off the support, |X_j^T r| <= lam"
assert set(np.flatnonzero(nz)) >= {3, 17, 42, 71, 90}, "the true support should be recovered"
assert nz.sum() <= 15, f"lasso should be sparse, got {nz.sum()} nonzeros"
f_star = hf[-1]
assert hf[100] - f_star < 0.2 * (hi[100] - f_star), "after 100 iterations FISTA should be much closer to optimal than ISTA"
print(f"nonzeros: {nz.sum()}; gap after 100 its: ISTA {hi[100] - f_star:.3e}, FISTA {hf[100] - f_star:.3e}")
print("all good")
`,
solution:md`import numpy as np

def soft_threshold(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)

def lasso_obj(X, y, w, lam):
    r = y - X @ w
    return 0.5 * r @ r + lam * np.abs(w).sum()

def ista(X, y, lam, iters):
    L = np.linalg.norm(X, 2) ** 2
    w = np.zeros(X.shape[1])
    hist = [lasso_obj(X, y, w, lam)]
    for _ in range(iters):
        w = soft_threshold(w - X.T @ (X @ w - y) / L, lam / L)
        hist.append(lasso_obj(X, y, w, lam))
    return w, np.array(hist)

def fista(X, y, lam, iters):
    L = np.linalg.norm(X, 2) ** 2
    w = np.zeros(X.shape[1]); z = w.copy(); t = 1.0
    hist = [lasso_obj(X, y, w, lam)]
    for _ in range(iters):
        w_new = soft_threshold(z - X.T @ (X @ z - y) / L, lam / L)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = w_new + (t - 1) / t_new * (w_new - w)
        w, t = w_new, t_new
        hist.append(lasso_obj(X, y, w, lam))
    return w, np.array(hist)
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`A smooth convex function has $L = 4$. Gradient descent with the classical step $1/L$ uses what step size?`,a:0.25,tol:1e-9,why:md`$1/L = 0.25$. Steps up to $2/L = 0.5$ still decrease $f$, but $1/L$ maximises the guaranteed decrease.`},
{t:"num",q:md`For $\mu = 1$ and $L = 16$, what is Nesterov's constant momentum coefficient $\beta = \frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}$?`,a:0.6,tol:1e-9,why:md`$\kappa = 16$ and $\sqrt\kappa = 4$, so $\beta = 3/5$.`},
{t:"mc",q:md`What does Slater's condition require for a convex problem with inequality constraints $f_i(x)\le0$?`,o:["Some point satisfies every inequality strictly and every equality exactly","Every feasible point satisfies the inequalities strictly","The objective is strongly convex","The dual problem is unconstrained"],a:0,why:md`A single strictly feasible point guarantees strong duality, and that the dual optimum is attained, for convex problems.`},
{t:"num",q:md`Compute $S_2(5)$, the soft-thresholding of 5 at level 2.`,a:3,tol:1e-9,why:md`$\operatorname{sign}(5)\max(5 - 2, 0) = 3$.`},
{t:"multi",q:md`Which functions are convex on the stated domain? Select all that apply.`,o:[md`$\|x\|_1$ on $\mathbb R^n$`,md`$\log\det X$ on positive-definite matrices`,md`$-\log x$ on $x > 0$`,md`$\sin x$ on $\mathbb R$`],a:[0,2],why:md`$\log\det$ is concave on the positive-definite cone, and $\sin$ is neither convex nor concave.`},
{t:"num",q:md`In Adam with $\beta_2 = 0.999$, by what factor does bias correction scale the raw second-moment estimate $v_1$ at the first step?`,a:1000,tol:1e-9,why:md`$\hat v_1 = v_1/(1 - 0.999) = 1000\,v_1$.`},
{t:"num",q:md`Minimise $x^2$ subject to $x\ge2$. What is the optimal value of the dual problem?`,a:4,tol:1e-9,why:md`$g(\lambda) = \inf_x x^2 + \lambda(2 - x) = 2\lambda - \lambda^2/4$, maximised at $\lambda = 4$ with value $4 = p^\ast$. Strong duality holds by Slater.`},
{t:"proof",q:md`Let $f(x) = \tfrac12x^\top Ax$ with $A\succ0$ having eigenvalues $\mu = \lambda_1\le\cdots\le\lambda_n = L$. Show that gradient descent with fixed step $\eta$ gives $x_k = (I - \eta A)^kx_0$, that $\|x_k\|\le\rho^k\|x_0\|$ with $\rho = \max_i|1 - \eta\lambda_i|$, and that the choice $\eta = 2/(L + \mu)$ minimises $\rho$, giving $\rho = \frac{\kappa - 1}{\kappa + 1}$.`,sol:md`$\nabla f(x) = Ax$, so $x_{k+1} = x_k - \eta Ax_k = (I - \eta A)x_k$, and by induction $x_k = (I - \eta A)^kx_0$.

$I - \eta A$ is symmetric with eigenvalues $1 - \eta\lambda_i$, so its spectral norm is $\rho = \max_i|1 - \eta\lambda_i|$ and $\|x_k\|\le\rho^k\|x_0\|$.

The function $\lambda\mapsto|1 - \eta\lambda|$ is convex in $\lambda$, so its maximum over $[\mu, L]$ is attained at an endpoint: $\rho(\eta) = \max(|1 - \eta\mu|, |1 - \eta L|)$. The first term decreases in $\eta$ (for $\eta\le1/\mu$) and the second increases (for $\eta\ge1/L$), so the minimum over $\eta$ is where they are equal: $1 - \eta\mu = \eta L - 1$, giving $\eta = 2/(L + \mu)$. Then
$$\rho = 1 - \frac{2\mu}{L + \mu} = \frac{L - \mu}{L + \mu} = \frac{\kappa - 1}{\kappa + 1}.$$ ∎`}
]},
project:{hours:12,title:"An optimiser bake-off on a real network",
brief:md`Run a careful empirical comparison of optimisers on a small but real deep-learning task, and connect what you see to the theory in this course.

**Task.** Train a small convolutional network or MLP on Fashion-MNIST (or CIFAR-10 if you have a GPU), in PyTorch or JAX.

**Requirements**

1. Compare SGD, SGD with momentum (0.9), Adam and AdamW. For **each** optimiser, sweep the learning rate on a log grid (at least seven values spanning three orders of magnitude) and report the best. An untuned baseline is not a baseline.
2. Use the same budget of steps for every method, with linear warmup followed by cosine decay. Run one ablation without warmup for Adam at its best learning rate, and report what happens.
3. Run every final configuration with at least three seeds, and report test accuracy as mean ± standard deviation, with a bootstrap interval for the best-versus-second-best difference (DE 201).
4. Compare Adam + L2 against AdamW at matched regularisation strength across three strengths, and explain the difference using the briefing for module 4.
5. Track an estimate of the sharpness $\lambda_{\max}$ of the training-loss Hessian (power iteration on Hessian–vector products, DE 102 and DE 103) every few hundred steps for full-batch or large-batch gradient descent at two learning rates. Plot it against $2/\eta$ and say whether you see edge-of-stability behaviour.
6. Plot training loss against steps on a log scale for all methods, and loss against learning rate (the sweep) for each.

**Write-up (three pages):** methods, a results table with uncertainty, the plots, and a discussion of which observations the course's theory predicts, which it doesn't, and why.`,
rubric:["Every optimiser given a fair learning-rate sweep on a log grid","Warmup and cosine schedule used, with a no-warmup ablation","At least three seeds per final configuration, with intervals","Adam + L2 versus AdamW compared at matched strengths and explained","Sharpness tracked with Hessian–vector products and compared with 2/η","Write-up separates what theory predicts from what it doesn't"]}
});
