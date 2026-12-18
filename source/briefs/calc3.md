## Partial derivatives and the gradient

For $f:\mathbb R^n\to\mathbb R$, the partial derivative $\partial f/\partial x_i$ differentiates with respect to $x_i$ while the other coordinates are held fixed. The **gradient** collects all of them: $\nabla f(x) = (\partial_1 f, \dots, \partial_n f)^\top$. The right definition of differentiability is, once again, linear approximation:
$$f(x + h) = f(x) + \nabla f(x)^\top h + o(\|h\|).$$
Mere existence of the partial derivatives is not enough. $f(x, y) = xy/(x^2+y^2)$, with $f(0,0) = 0$, has both partials equal to 0 at the origin, yet along the line $y = x$ it equals $\tfrac12$ everywhere except the origin, so it isn't even continuous there. The partials only look along the axes. The good news: if the partials exist *and are continuous* near $x$, then $f$ is differentiable at $x$. That covers every function you will meet in practice, apart from deliberate kinks like ReLU.

### Steepest ascent

The **directional derivative** in a unit direction $u$ is
$$D_uf(x) = \lim_{t\to0}\frac{f(x + tu) - f(x)}{t} = \nabla f(x)^\top u,$$
which you get by substituting $h = tu$ into the linear approximation. By Cauchy–Schwarz, $\nabla f^\top u \le \|\nabla f\|$, with equality exactly when $u = \nabla f/\|\nabla f\|$. So **the gradient points in the direction of steepest ascent, and its length is the rate of ascent.** Gradient descent steps along $-\nabla f$. Directions orthogonal to $\nabla f$ have zero directional derivative, which is why the gradient is perpendicular to the level sets of $f$. Proving that properly is this module's proof problem.

:::pitfall Steepest depends on how you measure distance
"Steepest" means "per unit of Euclidean length". If you measure steps in a different norm, say $\|h\|_A^2 = h^\top Ah$, the steepest direction becomes $A^{-1}\nabla f$. Newton's method, natural gradient and Adam's per-coordinate scaling are all steepest descent under a different geometry. The raw gradient is not sacred. It's the steepest direction under one particular, often poor, choice of metric.
:::

## The Jacobian

For $f:\mathbb R^n\to\mathbb R^m$, the derivative at $x$ is the $m\times n$ **Jacobian** matrix $J_{ij} = \partial f_i/\partial x_j$, and
$$f(x + h) = f(x) + J(x)\,h + o(\|h\|).$$
Row $i$ is the transposed gradient of the output $f_i$. Column $j$ says how every output responds to a nudge in input $j$. The building blocks of neural networks have simple Jacobians:

| Map | Jacobian |
|---|---|
| linear layer $f(x) = Wx + b$ | $W$ |
| elementwise $\sigma(x)$ | $\operatorname{diag}(\sigma'(x_1), \ldots, \sigma'(x_n))$ |
| softmax $s(z)$ | $\operatorname{diag}(s) - ss^\top$ |
| $f(x) = \|x\|^2$ (a gradient, $1\times n$) | $2x^\top$ |

The softmax entry deserves a derivation. For $s_i = e^{z_i}/\sum_k e^{z_k}$, the quotient rule gives $\partial s_i/\partial z_j = s_i\delta_{ij} - s_is_j$. It is symmetric, and each row sums to zero, because the outputs always sum to 1, so no input change can alter that total.

:::example Linearising a function of two variables
$f(x, y) = e^{x}\sin y$ at $(0, \pi/2)$: $f = 1$, $\partial_x f = e^x\sin y = 1$ and $\partial_y f = e^x\cos y = 0$. So $f(0.1, \pi/2 + 0.2) \approx 1 + 0.1 = 1.1$. The true value is $e^{0.1}\cos(0.2) \approx 1.0831$. The error, about $0.017$, is second order: it comes from $\tfrac12(0.1)^2$ in $x$ and $-\tfrac12(0.2)^2$ in $y$, and those are exactly the Hessian terms of module 5.
:::

## The multivariable chain rule

If $g:\mathbb R^n\to\mathbb R^k$ and $f:\mathbb R^k \to \mathbb R^m$ are differentiable, then
$$J_{f\circ g}(x) = J_f(g(x))\,J_g(x).$$
The proof is the one-variable argument with matrices: substitute one linear approximation into the other. Linear approximations compose by multiplication.

In index form, for $z = f(y)$ with $y = g(x)$:
$$\frac{\partial z}{\partial x_j} = \sum_k\frac{\partial z}{\partial y_k}\frac{\partial y_k}{\partial x_j}.$$
**Sum over every path** from $x_j$ to $z$. When a variable feeds into several downstream computations, its total derivative is the sum of the contributions along each path. That's why backpropagation *accumulates* (`+=`) gradients into any node with more than one consumer.

:::example A path sum
$z = xy + \sin x$, with $x = t^2$ and $y = e^t$. Paths from $t$: through $x$ into $xy$, through $y$ into $xy$, and through $x$ into $\sin x$. So $\frac{dz}{dt} = (y + \cos x)\cdot2t + x\cdot e^t$. At $t = 0$ this gives $0$. At $t = 1$: $(e + \cos1)\cdot2 + e \approx 9.235$.
:::

### Order matters: forward and reverse

For a deep network $L = \ell(f_L(\cdots f_1(x)))$ with a scalar loss,
$$\nabla_x L^\top = \underbrace{\nabla\ell^\top}_{1\times m}\,J_{f_L}\cdots J_{f_1}.$$
Matrix multiplication is associative, so the order of evaluation is ours to choose. Multiplying **left to right**, starting from the $1\times m$ row vector, keeps every intermediate result a row vector, so each step is a cheap **vector–Jacobian product**. That's reverse-mode differentiation, also called backpropagation. Multiplying right to left would build full Jacobian matrices, or one column at a time, which is forward mode. With $10^9$ parameters and one scalar loss, reverse mode costs a small constant multiple of one forward pass, while forward mode would cost $10^9$ passes. Module 6 makes this precise.

:::check A layer maps $\mathbb R^{1000}\to\mathbb R^{1000}$ and feeds a scalar loss. In reverse mode, do you ever need to form the $1000\times1000$ Jacobian of the layer?
No. You only need the vector–Jacobian product $g^\top J$. For an elementwise nonlinearity that's $g \odot \sigma'(x)$, which is $O(n)$. For a linear layer it's $W^\top g$. Frameworks never materialise full Jacobians unless you explicitly ask for them.
:::

## Change of variables

For an invertible, differentiable $T:\mathbb R^n\to\mathbb R^n$,
$$\int_{T(U)} f(y)\,dy = \int_U f(T(x))\,|\det J_T(x)|\,dx.$$
Locally, $T$ acts like its Jacobian, and a linear map scales volumes by $|\det|$ (module 4 of DE 102). So a small box of volume $dx$ maps to a region of volume $|\det J_T|\,dx$. Polar coordinates are the case $(r, \theta)\mapsto(r\cos\theta, r\sin\theta)$, with $|\det J| = r$.

For densities, if $X$ has density $p_X$ and $Y = T(X)$, then
$$p_Y(y) = p_X(x)\,\big|\det J_T(x)\big|^{-1},\qquad x = T^{-1}(y).$$
Probability mass is conserved, so the density thins out where $T$ stretches space and piles up where it compresses. This formula is the whole mathematical content of **normalising flows**, which build $T$ from layers whose Jacobian determinants are cheap: triangular Jacobians have determinant equal to the product of the diagonal.

:::check $X \sim \mathcal U(0, 1)$ and $Y = -\log X$. What is the density of $Y$?
$T(x) = -\log x$ maps $(0,1)$ to $(0, \infty)$, with $x = e^{-y}$ and $|T'(x)| = 1/x$. So $p_Y(y) = 1 \cdot x = e^{-y}$: an Exponential(1) random variable. This is **inverse-transform sampling**, and it's how many random number generators produce non-uniform draws.
:::
