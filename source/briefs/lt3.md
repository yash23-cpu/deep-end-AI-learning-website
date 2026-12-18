## Taking width to infinity

A sum of many independent random terms is approximately Gaussian. Neal observed in 1994 that this makes an infinitely wide one-hidden-layer network with random weights a **Gaussian process**: the output $f(x) = \frac1{\sqrt m}\sum_ja_j\phi(w_j^\top x)$ is a sum of $m$ independent terms, so as $m\to\infty$ the vector of outputs at any finite set of inputs is jointly Gaussian with covariance
$$K(x, y) = E_w\big[\phi(w^\top x)\phi(w^\top y)\big].$$
This is the **NNGP kernel**. Lee et al. (2018) extended it to any depth by a recursion layer by layer. For ReLU and standard-normal weights the expectation has a closed form, the arc-cosine kernel of Cho and Saul: with $\theta$ the angle between $x$ and $y$,
$$k_1(x, y) = \frac{\lVert x\rVert\lVert y\rVert}{2\pi}\big(\sin\theta + (\pi - \theta)\cos\theta\big),\qquad k_0(x, y) = \frac{\pi - \theta}{2\pi}.$$
$k_0$ is the probability that a random half-space contains both points, the kernel of the ReLU's derivative.

## The neural tangent kernel

A Gaussian process at initialisation says nothing about training. Jacot, Gabriel and Hongler (2018) asked what gradient descent does. For any model, gradient flow on squared loss moves the outputs by
$$\frac{d f(x)}{dt} = -\sum_i\Theta_t(x, x_i)\,(f(x_i) - y_i),\qquad\Theta_t(x, y) = \nabla_\theta f(x)^\top\nabla_\theta f(y).$$
$\Theta_t$ is the **neural tangent kernel**. In general it changes during training. Their discovery was that in the infinite-width limit, under the scaling $1/\sqrt m$ above, it converges at initialisation to a deterministic kernel and stays constant throughout training. The network then trains exactly like kernel regression with $\Theta$, and the dynamics can be solved: the proof in this module shows the training residual evolves as $e^{-\Theta t}r(0)$. For the two-layer ReLU network, differentiating with respect to the output weights gives $k_1$, and with respect to the hidden weights gives $(x^\top y)k_0$, so $\Theta = k_1 + (x^\top y)k_0$.

Lee et al. (2019) showed that wide networks of any depth evolve as their **linearisation** around initialisation, $f(\theta)\approx f(\theta_0) + J(\theta - \theta_0)$, with the error vanishing as width grows. This gave the first proofs that gradient descent finds global minima of over-parameterised networks (Du et al., 2018; Allen-Zhu et al., 2019): the kernel is positive definite, so the residual decays exponentially.

:::example Why the weights barely move
Fitting the data requires the outputs to move by $O(1)$. Each output depends on $m$ hidden units, each contributing $O(1/\sqrt m)$, so each weight need only move by $O(1/\sqrt m)$. The total relative change of the weight matrix is $O(1/\sqrt m)$, and so is the change of the kernel, which depends on the weights smoothly. The lab measures both shrinking with width.
:::

## Lazy training and what it misses

Chizat, Oyallon and Bach (2019) showed that this behaviour is not tied to width. Multiply any model's output by a large factor $\alpha$ and divide the learning rate by $\alpha^2$: the outputs move at the same speed while the parameters move $\alpha$ times less, and the model is pinned to its linearisation. They called it **lazy training**. It is a regime of the scaling, not of the architecture.

Lazy models do not learn features. The kernel, and hence the representation, is fixed at initialisation; all that training does is find coefficients in that fixed feature space. Real networks do learn features, and that is a large part of why they beat kernels. Exact infinite-width NTK and NNGP kernels reach about 77% on CIFAR-10 (Arora et al., 2019), respectable for a kernel and far below a trained ResNet. Yang and Hu (2021) showed that the choice of parameterisation determines which infinite-width limit you get, and identified the **maximal update parameterisation** (μP), under which every layer's features change by $\Theta(1)$ even at infinite width. μP also makes the optimal learning rate approximately independent of width, which is how hyperparameters tuned on small models transfer to large ones (μTransfer).

:::pitfall The NTK is a theory of a regime
NTK results are theorems about networks trained in the lazy regime, not about networks in general. Standard practice, with finite width, large learning rates, and adaptive optimisers, typically lies outside it. Use the NTK to understand convergence, spectral bias and wide-network limits, not as a description of what a trained transformer does.
:::

## Spectral bias

Constant-kernel dynamics fit the components of the target along the kernel's top eigenvectors first. For networks on the sphere the NTK's eigenfunctions are spherical harmonics, with eigenvalues that decay with frequency, so networks learn low-frequency functions first and high-frequency details later. This **spectral bias** (Rahaman et al., 2019) is a form of implicit regularisation, and it is the reason Fourier-feature input encodings help networks fit sharp detail in images and scenes. The idea parallels **Tikhonov regularisation** in inverse problems, where early stopping of iterative solvers suppresses the small-eigenvalue components that amplify noise.

## The lab

You will implement the arc-cosine kernels and the analytic NTK, check them against random features and the empirical tangent kernel of a width-20,000 network, train narrow and wide networks by gradient descent, and compare them with the predictions of their linearisations. The wide network's weights move about ten times less, and it tracks its linear model.
