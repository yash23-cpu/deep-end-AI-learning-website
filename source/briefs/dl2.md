## Gradients are the whole game

Training a network means minimising a loss over millions or billions of parameters by gradient descent, so everything depends on computing the gradient $\nabla_\theta L$ exactly and cheaply. There are three ways to differentiate a program:

- **Symbolic differentiation** manipulates expressions and suffers from expression swell: the derivative of a deep composition, written out, is exponentially large.
- **Numerical differentiation** by finite differences costs one or two evaluations per parameter and loses half the significant digits to cancellation. Useless for training, invaluable for checking.
- **Automatic differentiation** (AD) applies the chain rule to the actual sequence of elementary operations the program performs, giving exact derivatives (up to floating point) at a cost proportional to evaluating the program.

## The computational graph and the chain rule

Any computation built from elementary operations forms a directed acyclic graph: inputs at the leaves, each node a primitive such as $+$, $\times$, $\exp$ or matrix multiplication. Each primitive knows its **local derivatives**. For a scalar output $L$, define the **adjoint** of each node $v$ as $\bar v = \partial L/\partial v$. The multivariate chain rule says
$$\bar v = \sum_{u\in\text{children}(v)}\bar u\,\frac{\partial u}{\partial v},$$
so adjoints can be computed from the output backwards: $\bar L = 1$, then each node, in reverse topological order, passes $\bar u\cdot\partial u/\partial v$ to each parent. When a value feeds several children, the contributions **add**. This is **reverse-mode AD**, and backpropagation (Rumelhart, Hinton and Williams, 1986, with roots in Linnainmaa's 1970 thesis) is reverse-mode AD applied to a loss.

:::check In $f = (xy + z)^2$ with $x = 2$, $y = 3$, $z = -4$, trace the adjoints.
Let $a = xy = 6$, $s = a + z = 2$, $f = s^2 = 4$. Backwards: $\bar f = 1$; $\bar s = 2s = 4$; $\bar a = \bar z = \bar s = 4$ (addition routes the gradient unchanged); $\bar x = \bar a\cdot y = 12$ and $\bar y = \bar a\cdot x = 8$ (multiplication swaps the inputs).
:::

## Forward versus reverse mode

**Forward mode** propagates derivatives alongside values from inputs to outputs, computing one directional derivative (a Jacobian–vector product) per pass. **Reverse mode** computes one row of the Jacobian (a vector–Jacobian product) per pass. For $f:\mathbb R^n\to\mathbb R^m$, forward mode needs $n$ passes for the full Jacobian and reverse mode needs $m$. A loss has $m = 1$ and $n$ in the billions, so reverse mode wins by a factor of $n$: the **cheap gradient principle** says that the full gradient costs a small constant multiple (at most about 4 to 5) of one function evaluation, however many parameters there are.

The price is **memory**. The backward pass needs the intermediate values of the forward pass, so reverse mode stores every activation. For a large transformer, activations, not parameters, often dominate memory during training. **Gradient checkpointing** (Chen et al., 2016) stores only some activations and recomputes the rest during the backward pass, cutting memory from $O(L)$ to $O(\sqrt L)$ layers at the cost of roughly one extra forward pass.

:::pitfall Accumulate, don't assign
In a scalar autodiff engine, a node that is used twice, as in $u\cdot u$ or a weight shared across time steps, must **add** each incoming contribution to its gradient. Writing `grad = ...` instead of `grad += ...` gives silently wrong gradients that still often decrease the loss. Likewise, every gradient must be reset to zero before each backward pass, which is why every framework has a `zero_grad`.
:::

## Vectorised backpropagation

Scalar graphs are for learning; real frameworks operate on tensors. Each layer implements a forward function and a backward function that maps the upstream gradient to gradients for its inputs and parameters. For a linear layer $Y = XW + b$ on a batch,
$$\frac{\partial L}{\partial X} = GW^\top,\qquad\frac{\partial L}{\partial W} = X^\top G,\qquad\frac{\partial L}{\partial b} = \textstyle\sum_iG_{i,:},$$
where $G = \partial L/\partial Y$. A reliable trick: each gradient has the shape of its variable, and there is usually only one way to multiply the available matrices to get that shape. For an elementwise nonlinearity, the backward pass multiplies elementwise by the derivative; for ReLU that is a mask of where the input was positive.

For **softmax followed by cross-entropy**, the composite gradient with respect to the logits is beautifully simple: $p - y$, the predicted probabilities minus the one-hot label (divided by the batch size for a mean). Frameworks fuse the two operations both for this simplicity and for numerical stability.

:::example Gradient checking
Before trusting any hand-written backward pass, compare it with central differences, $(L(\theta + he_i) - L(\theta - he_i))/2h$, at a few random coordinates. In double precision with $h\approx10^{-5}$, the relative error should be about $10^{-7}$ or better. Kinks (ReLU at exactly 0, max pooling with ties) can cause spurious mismatches, so test at random points. Every lab in this course from here on includes such a check.
:::

## Autodiff today

PyTorch builds the graph dynamically as Python executes (define-by-run), which is what your `Value` class does. JAX traces a function into an intermediate representation and transforms it, offering `grad`, `jvp`, `vjp` and `vmap` as composable function transformations and compiling the result with XLA. Both support higher-order derivatives: Hessian–vector products cost about two gradient evaluations, which makes second-order methods and influence functions practical.

## In the lab

You will build `micrograd`-style scalar reverse-mode AD with an iterative topological sort, a numerical gradient checker, and the vectorised backward passes of a linear layer and softmax cross-entropy. The tests check derivatives of compound expressions, a 5,000-node chain, gradient accumulation, and finally train a small network on XOR using nothing but your engine.
