## From linear models to networks

Every model in DE 303 was linear in some fixed features $\phi(x)$: you chose the features, and the learning was convex. A **neural network** learns the features too. A fully connected network, or **multilayer perceptron**, alternates affine maps and elementwise nonlinearities:
$$h_0 = x,\qquad h_\ell = \sigma(W_\ell h_{\ell-1} + b_\ell)\ \ (\ell = 1, \ldots, L - 1),\qquad f(x) = W_Lh_{L-1} + b_L.$$
The last layer is the linear model of DE 303, applied to the learned representation $h_{L-1}$. The price of learning features is that the loss is no longer convex in the parameters, and every guarantee you relied on is gone. Remarkably, gradient descent works anyway, and understanding why is still an active research question.

The nonlinearity is essential: a composition of affine maps is affine, so without $\sigma$ a hundred-layer network is just a linear model with extra steps. The **rectified linear unit** $\operatorname{relu}(z) = \max(0, z)$ has been the default since about 2011 (Glorot, Bordes and Bengio). It doesn't saturate for positive inputs, so gradients flow, and it is cheap. Transformers mostly use smooth variants such as **GELU**, $z\,\Phi(z)$, and gated forms such as **SwiGLU**.

## ReLU networks are piecewise linear

Each ReLU unit is linear on either side of a hyperplane. So a ReLU network is a **continuous piecewise-linear function**: input space is cut into convex polytopes, the **linear regions**, and on each one the network is exactly affine. This picture, developed beautifully in Prince's chapters 3 and 4, makes expressivity concrete.

With one input and one hidden layer of $m$ units, each unit contributes one breakpoint, so the network has at most $m + 1$ pieces. Depth changes this dramatically. Consider the **tent map** $T(x) = 2\operatorname{relu}(x) - 4\operatorname{relu}(x - \tfrac12)$, which goes up and back down on $[0, 1]$. Composing it with itself doubles the number of pieces each time: $T^{\circ k}$ is a sawtooth with $2^k$ pieces, computed by $k$ layers of 2 units. A one-hidden-layer network needs at least $2^k - 1$ units to match it.

:::check Why does composing the tent map double the number of pieces?
$T$ maps each of its two halves, $[0, \tfrac12]$ and $[\tfrac12, 1]$, onto all of $[0, 1]$. So if $T^{\circ(k-1)}$ has $2^{k-1}$ pieces on $[0, 1]$, then $T^{\circ k} = T^{\circ(k-1)}\circ T$ traces all of them on each half: $2\cdot2^{k-1} = 2^k$ pieces.
:::

**Telgarsky (2016)** turned this into a theorem: there are functions computed by networks of depth $O(k^3)$ and constant width that any network of depth $O(k)$ can approximate only with exponentially many units ($\Omega(2^k)$). Depth buys exponential expressivity for some functions. Montúfar et al. (2014) showed that the maximum number of linear regions grows exponentially with depth in general, though trained networks use far fewer than the maximum.

:::pitfall Expressivity is not learnability
That a deep network *can* represent a sawtooth with $2^{20}$ pieces doesn't mean gradient descent will find it: try training a randomly initialised 20-layer network on that target and it will almost certainly fail. Representational arguments set what is possible; optimisation and data decide what is learned. Keep the two questions apart.
:::

## Universal approximation

The **universal approximation theorem** (Cybenko, 1989; Hornik, Stinchcombe and White, 1989; Leshno et al., 1993 for any non-polynomial activation) says that a network with one hidden layer can approximate any continuous function on a compact set to any accuracy, given enough units.

For ReLU on an interval, the proof is constructive and you will do it in the lab. The piecewise-linear interpolant of $f$ at knots $x_0 < x_1 < \cdots < x_n$ can be written exactly as
$$g(x) = f(x_0) + \sum_{i=0}^{n-1}c_i\operatorname{relu}(x - x_i),$$
where $c_0$ is the first slope and each later $c_i$ is the change in slope at $x_i$. For twice-differentiable $f$ with knot spacing $h$, the error is at most $h^2\max|f''|/8$: halving the spacing quarters the error.

:::example What the theorem doesn't say
In $d$ dimensions, the same grid-based construction needs about $(1/h)^d$ units. Approximating a generic smooth function to accuracy $\varepsilon$ can need a number of units exponential in $d$: the **curse of dimensionality**. Universal approximation tells you the hypothesis class is rich enough; it doesn't tell you it is small enough to learn from data, or that the functions we care about (images, language) are generic. They are not, which is one reason deep learning works.
:::

## Width, depth and parameter counts

A layer from $n$ to $m$ units has $nm + m$ parameters, so parameter counts are dominated by the widest layers. A 784–256–128–10 network for MNIST has about 235,000 parameters; GPT-3 has 175 billion, almost all in matrices of size $12{,}288\times49{,}152$ inside its MLP blocks. Module 7 asks how performance scales with that count.

In practice, depth helps up to a point, after which networks become hard to train: signals and gradients vanish or explode, and the loss landscape turns chaotic. Module 4 covers the techniques (careful initialisation, normalisation and residual connections) that pushed the practical limit from about 10 layers to over 1,000.

## In the lab

You will implement an MLP forward pass, construct the tent map and its $k$-fold composition as explicit ReLU networks, build a constructive universal approximator, and write a robust counter of linear pieces. The tests confirm that $k$ layers of width 2 produce exactly $2^k$ pieces, that random shallow networks of width 8 never exceed 9, and that interpolation error falls like $1/n^2$.
