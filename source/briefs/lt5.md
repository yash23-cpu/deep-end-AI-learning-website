## What classical theory promises

Optimisation theory for machine learning rests on two assumptions. **Smoothness**: the gradient is $L$-Lipschitz, equivalently the Hessian's eigenvalues are at most $L$. **Convexity**, or the stronger $\mu$-strong convexity. Under both, gradient descent with step $1/L$ contracts the error by a factor $1 - \mu/L$ per step, so reaching accuracy $\epsilon$ takes about $\kappa\ln(1/\epsilon)$ steps with condition number $\kappa = L/\mu$. On a quadratic everything is explicit: along the Hessian eigenvector with eigenvalue $\lambda$ the error is multiplied by $1 - \eta\lambda$, so gradient descent converges if and only if $\eta < 2/\lambda_{\max}$.

Neural network losses are not convex. Yet gradient descent reliably drives over-parameterised networks to zero training loss. This module looks at weaker conditions that suffice, at how momentum changes the picture, and at an empirical phenomenon that the classical theory does not predict at all.

## Polyak–Łojasiewicz

The **Polyak–Łojasiewicz (PL) condition** requires the gradient to be large wherever the loss is far from optimal:
$$\tfrac12\lVert\nabla f(x)\rVert^2\ge\mu\big(f(x) - f^*\big).$$
It implies that every stationary point is a global minimum, but it does not imply convexity: $x^2 + 3\sin^2x$ has regions of negative curvature and still satisfies it with $\mu = 1/32$. The proof in this module shows that PL and smoothness alone give the same linear rate, $1 - \mu/L$, as strong convexity. Karimi, Nutini and Schmidt showed that PL is weaker than most of the conditions previously used to prove linear convergence.

Liu, Zhu and Belkin connected this to networks. A wide network's loss satisfies a PL-type condition, which they call PL$^*$, in a ball around initialisation, with $\mu$ set by the smallest eigenvalue of the tangent kernel of the previous modules. Gradient descent never leaves the ball, so it converges linearly. The theory explains why over-parameterisation makes optimisation easy, not just possible: more parameters make the tangent kernel better conditioned.

## Momentum

Heavy-ball momentum adds a fraction of the previous step: $x_{t+1} = x_t - \eta\nabla f(x_t) + \beta(x_t - x_{t-1})$. On a quadratic, Polyak's choice of $\eta$ and $\beta$ makes the contraction factor $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$, so the iteration count drops from $O(\kappa)$ to $O(\sqrt\kappa)$. Nesterov's accelerated gradient achieves the same for all smooth strongly convex functions, and Nemirovski and Yudin's lower bounds show this is optimal for first-order methods. The mechanism is that of a damped oscillator, as Goh's interactive article shows: momentum lets the iterate build speed along shallow directions while damping oscillation along steep ones, and the optimal $\beta$ corresponds to **critical damping**.

:::example Why stochastic gradients limit acceleration
With noisy gradients, momentum also accumulates noise. For stochastic gradient descent the benefit of momentum mostly disappears at small learning rates, where it is equivalent to a rescaled learning rate, and acceleration matters only in the large-batch regime where noise is small. Adam's first moment is momentum in this sense.
:::

## The Hessian, cheaply

The Hessian of a network with a billion parameters cannot be formed, but its product with a vector can: $Hv$ is the directional derivative of the gradient, computable by central differences of two gradients or exactly by automatic differentiation in the cost of about two backward passes. Power iteration on Hessian–vector products finds the top eigenvalue, the **sharpness**; Lanczos iteration gives the whole spectral density. Ghorbani et al. found that network Hessians have a bulk near zero and a few large outliers, whose number roughly matches the number of classes.

## The edge of stability

Classical theory says that a learning rate above $2/\lambda_{\max}$ diverges. Cohen et al. (2021) measured sharpness during full-batch gradient descent on standard architectures and found a two-phase pattern. During **progressive sharpening**, sharpness grows steadily. Once it reaches $2/\eta$, it stops and hovers there: the **edge of stability**. In this regime the loss oscillates from step to step but continues to decrease over longer horizons, behaviour impossible for a quadratic. Gradient descent seems to regulate its own curvature, moving towards regions sharp enough to be on the threshold of instability but no sharper. Damian, Nichani and Lee (2022) gave a mechanism, self-stabilisation: when the iterate oscillates along the top eigenvector, the third-order term of the loss pushes it towards lower sharpness.

:::pitfall Learning rate theory from quadratics
Rules such as "the learning rate must be below 2/L" assume $L$ is fixed. In networks, the learning rate influences which regions training visits and hence the curvature it encounters. Warm-up schedules, for instance, may work partly by letting sharpness adapt before the learning rate gets large.
:::

## The lab

You will verify the $2/\lambda_{\max}$ threshold and the $1 - \mu/L$ rate on quadratics, implement heavy-ball momentum with Polyak's parameters and measure its speed-up, compute the PL constant of a non-convex function and confirm the linear rate, and build Hessian–vector products and power iteration, checking them against an explicitly computed Hessian.
