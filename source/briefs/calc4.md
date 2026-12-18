## Gradients with respect to vectors and matrices

For a scalar function of a matrix, $f:\mathbb R^{m\times n}\to\mathbb R$, the gradient $\nabla_W f$ is the $m\times n$ matrix of partials $\partial f/\partial W_{ij}$. **It always has the shape of $W$.** You could compute it entry by entry, but that drowns in indices. The clean method is the **differential**, the approach of Edelman and Johnson's MIT notes:

1. Perturb the input and expand: $df = f(W + dW) - f(W)$, keeping only first-order terms.
2. Use the rules $d(AB) = dA\,B + A\,dB$, $d(A^\top) = (dA)^\top$ and $d(\text{constant}) = 0$.
3. Rearrange into the form $df = \operatorname{tr}(G^\top dW) = \sum_{ij}G_{ij}\,dW_{ij}$, the Frobenius inner product $\langle G, dW\rangle$.
4. Read off $\nabla_W f = G$.

The tool that makes step 3 work is the **trace trick**: a scalar equals its own trace, and the trace is invariant under cyclic shifts, $\operatorname{tr}(ABC) = \operatorname{tr}(CAB) = \operatorname{tr}(BCA)$. So whatever expression multiplies $dW$ can be rotated round to sit in front of it.

## Identities to derive, not memorise

1. $f(x) = a^\top x$: $df = a^\top dx$, so $\nabla f = a$.
2. $f(x) = x^\top Ax$: $df = dx^\top Ax + x^\top A\,dx = x^\top(A + A^\top)\,dx$, using the fact that a scalar equals its transpose. So $\nabla f = (A + A^\top)x$, which is $2Ax$ for symmetric $A$.
3. $f(x) = \|Ax - b\|^2 = r^\top r$ with $r = Ax - b$: $df = 2r^\top dr = 2r^\top A\,dx$, so $\nabla f = 2A^\top(Ax - b)$. That's the gradient behind least squares, linear regression and the normal equations.
4. $f(W) = \|Wx - y\|^2$: $df = 2(Wx - y)^\top dW\,x = \operatorname{tr}\big(x(Wx-y)^\top dW\big)$ by the cyclic rule, so
$$\nabla_W f = 2(Wx - y)\,x^\top,$$
an **outer product** of the output error with the input. Every weight gradient of a linear layer has this shape: (upstream gradient) $\times$ (input)$^\top$. With a batch $X \in \mathbb R^{B\times n}$ stacked as rows, the outer products sum to $G^\top X$, which is one matrix multiply.
5. $f(x) = \|x\|_2 = (x^\top x)^{1/2}$: $df = \tfrac12(x^\top x)^{-1/2}\cdot2x^\top dx$, so $\nabla f = x/\|x\|$ for $x \ne 0$. It isn't differentiable at 0, which is why the gradient of a norm needs care near the origin.
6. $f(X) = \log\det X$ for $X \succ 0$: $df = \operatorname{tr}(X^{-1}dX)$, so $\nabla f = X^{-1}$. This one appears in every Gaussian likelihood.

:::example A two-layer network, end to end
$h = \operatorname{ReLU}(W_1x)$, $\hat y = W_2h$ and $L = \tfrac12\|\hat y - y\|^2$. Work backwards, carrying the upstream gradient:
- $g_{\hat y} = \hat y - y$;
- $\nabla_{W_2}L = g_{\hat y}\,h^\top$ (identity 4), and $g_h = W_2^\top g_{\hat y}$ (the transpose rule);
- through the ReLU, $g_{a} = g_h \odot \mathbb 1[W_1x > 0]$, an elementwise mask;
- $\nabla_{W_1}L = g_a\,x^\top$.

Check the shapes. With $W_1 \in \mathbb R^{k\times n}$ and $W_2 \in \mathbb R^{m\times k}$, $g_{\hat y}h^\top$ is $m\times k$ and $g_ax^\top$ is $k\times n$, matching the weights. That's backpropagation, derived by hand. The lab automates the checking.
:::

## Softmax and cross-entropy

The softmax $p = \operatorname{softmax}(z)$, with $p_i = e^{z_i}/\sum_j e^{z_j}$, has Jacobian
$$\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j), \qquad J = \operatorname{diag}(p) - pp^\top.$$
The cross-entropy loss for true class $k$ (one-hot target $y = e_k$) is $L = -\log p_k = -z_k + \log\sum_je^{z_j}$. Its gradient is strikingly simple:
$$\nabla_z L = p - y,$$
the prediction minus the target. Proving it is this module's proof problem. The same form appears in logistic regression, Poisson regression and every generalised linear model with its canonical link. It's also why "log-softmax plus negative log-likelihood" is implemented as one fused, numerically stable operation: the composite gradient is far better behaved than either piece on its own.

:::check With logits $z = (2, 0, 0)$ and true class 2, what is $\nabla_z L$, and which way does a gradient step move each logit?
$p = (e^2, 1, 1)/(e^2 + 2) \approx (0.787, 0.107, 0.107)$, so $\nabla_z L = p - e_2 \approx (0.787, -0.893, 0.107)$. A step along $-\nabla$ lowers logit 1 a lot, raises logit 2 (the correct class) the most, and lowers logit 3 slightly. The total change is zero, because the components of $p - y$ always sum to 0.
:::

## Layouts and shapes

There are two conventions for $\partial y/\partial x$ when both are vectors. Numerator layout gives the $m\times n$ Jacobian. Denominator layout gives its transpose. Papers mix them freely, sometimes within one equation. Your defence is **shape checking**:

- the gradient of a scalar with respect to a tensor has the shape of that tensor;
- every factor in a chain-rule product must have compatible dimensions;
- if you find yourself writing $\nabla_W = x\,g^\top$ when $W$ is $m\times n$ and $g \in \mathbb R^m$, the shape is $n \times m$, and the formula is transposed.

If the shapes don't work, the formula is wrong. If they do work, the formula may still be wrong, which is why you check numerically.

## Gradient checking

Every analytic gradient you derive should be checked numerically. For each coordinate $i$, compare $g_a = \partial_i f$ with
$$g_n = \frac{f(x + he_i) - f(x - he_i)}{2h}$$
and report the **relative error** $\dfrac{|g_a - g_n|}{\max(|g_a|, |g_n|, \epsilon)}$. Relative, because an absolute error of $10^{-6}$ is excellent for a gradient of size $10^3$ and terrible for one of size $10^{-6}$.

What the numbers mean in double precision with $h \approx 10^{-5}$ (DE 101 module 2 explains why that $h$): around $10^{-9}$ or below is clean. $10^{-6}$ or so is acceptable near kinks or with float32. $10^{-2}$ or above is a bug.

:::pitfall Checks that lie
Run checks in float64. Float32 rounding alone produces relative errors around $10^{-3}$. Avoid the kinks of ReLU and max: if $x_i$ lies within $h$ of a kink, the finite difference straddles it and disagrees with any subgradient. Turn off randomness such as dropout, or fix its seed, so $f$ is the same function on every call. And test with random, non-symmetric inputs: $x = 0$ and $W = I$ hide transposition bugs, because $A = A^\top$ there.
:::
