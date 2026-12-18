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
