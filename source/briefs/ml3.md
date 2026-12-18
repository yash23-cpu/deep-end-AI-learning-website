## The widest street

Suppose two classes can be separated by a hyperplane. Infinitely many hyperplanes do the job; which one generalises best? Vapnik's answer is the one with the **largest margin**: the widest empty street between the classes. Intuitively, a wide margin means small perturbations of the data don't change any prediction; formally, margin bounds on generalisation don't depend on the dimension of the space, which is what makes the next step possible.

For labels $y_i\in\{-1, +1\}$ and classifier $\operatorname{sign}(w^\top x + b)$, rescale $(w, b)$ so that the closest points satisfy $y_i(w^\top x_i + b) = 1$. The distance from the hyperplane to those points is then $1/\|w\|$, and the **hard-margin SVM** is
$$\min_{w, b}\ \tfrac12\|w\|^2\quad\text{subject to}\quad y_i(w^\top x_i + b)\ge1\text{ for all }i.$$
Real data are rarely separable, so the **soft-margin SVM** allows violations at a price:
$$\min_{w, b}\ \tfrac12\|w\|^2 + C\sum_i\max\big(0, 1 - y_i(w^\top x_i + b)\big).$$
The second term is the **hinge loss**, a convex upper bound on the 0–1 loss. Dividing by $Cn$ shows this is regularised ERM with $\lambda = 1/(Cn)$: large $C$ means little regularisation.

:::check A point with label $+1$ has score $0.3$. Is it misclassified, and what is its hinge loss?
It is classified correctly (positive score) but lies inside the margin, so its hinge loss is $1 - 0.3 = 0.7$. Points with $y\cdot\text{score}\ge1$ pay nothing, which is why the solution depends only on a subset of the data.
:::

## The dual and support vectors

Introduce a multiplier $\alpha_i\ge0$ for each constraint and apply the Lagrangian duality of DE 202. Eliminating $w$ and $b$ gives the **dual problem**
$$\max_\alpha\ \sum_i\alpha_i - \tfrac12\sum_{i, j}\alpha_i\alpha_jy_iy_jx_i^\top x_j\quad\text{subject to}\quad0\le\alpha_i\le C,\ \sum_i\alpha_iy_i = 0,$$
with $w = \sum_i\alpha_iy_ix_i$. The **KKT conditions** sort the training points into three groups:

- $\alpha_i = 0$: the point is outside the margin and doesn't affect the solution;
- $0 < \alpha_i < C$: the point is exactly on the margin, $y_i(w^\top x_i + b) = 1$;
- $\alpha_i = C$: the point violates the margin.

Points with $\alpha_i > 0$ are the **support vectors**. Strong duality holds (the problem is convex and strictly feasible), so the primal and dual optima are equal, and the gap between a primal value and a dual value certifies how close to optimal you are.

## The kernel trick

The dual touches the data only through inner products $x_i^\top x_j$, and so does prediction: $w^\top x = \sum_i\alpha_iy_ix_i^\top x$. Replace every inner product with a **kernel** $k(x, z) = \phi(x)^\top\phi(z)$ and you have trained a linear classifier in the feature space of $\phi$, without ever computing $\phi$. For $x\in\mathbb R^d$, the polynomial kernel $(x^\top z + 1)^p$ corresponds to all monomials up to degree $p$, about $d^p$ features, at a cost of $O(d)$ per evaluation. The **RBF kernel** $k(x, z) = \exp(-\gamma\|x - z\|^2)$ corresponds to an infinite-dimensional feature space.

**Mercer's condition** says which functions are kernels: $k$ is a valid kernel exactly when every Gram matrix $K_{ij} = k(x_i, x_j)$ is symmetric positive semidefinite. Sums, products and positive multiples of kernels are kernels. The tempting "sigmoid kernel" $\tanh(ax^\top z + c)$ is not PSD in general, which the lab demonstrates.

:::pitfall Kernels don't scale
An exact kernel method stores the $n\times n$ Gram matrix and typically solves an $n\times n$ system: quadratic memory and roughly cubic time. At $n = 10^6$ that's about 8 terabytes. **Random Fourier features** (Rahimi and Recht, 2007) approximate the RBF kernel with an explicit feature map of a few thousand dimensions, turning a kernel machine back into a linear one.
:::

## Kernel ridge regression and the representer theorem

Any regularised objective of the form $\sum_i\ell(y_i, f(x_i)) + \lambda\|f\|^2$ over a reproducing-kernel Hilbert space has a minimiser $f = \sum_i\alpha_ik(x_i, \cdot)$: the **representer theorem**. For squared loss this gives **kernel ridge regression**, $\alpha = (K + \lambda I)^{-1}y$. With the linear kernel $K = XX^\top$, the identity $X^\top(XX^\top + \lambda I)^{-1} = (X^\top X + \lambda I)^{-1}X^\top$ shows that it reproduces primal ridge exactly, which the lab tests. Gaussian process regression (DE 302's Gaussian machinery) has the same posterior mean.

## Two ways to train an SVM

- **Pegasos** (Shalev-Shwartz et al., 2011) runs stochastic subgradient descent on the primal with step size $1/(\lambda t)$, one random example per step. It needs about $O(1/(\lambda\varepsilon))$ steps for accuracy $\varepsilon$, independent of $n$.
- **Dual coordinate ascent** (Hsieh et al., 2008, the algorithm in LIBLINEAR) optimises one $\alpha_i$ at a time in closed form, clipped to $[0, C]$, while maintaining $w$. Each update costs $O(d)$, and it converges fast to high accuracy.

:::example Where kernels went
From the late 1990s to about 2012, SVMs with hand-designed kernels were the state of the art in text classification, bioinformatics and much of vision. Deep networks won by *learning* the feature map instead of fixing it. But the ideas came back: in the infinite-width limit, training a neural network by gradient descent is kernel regression with the **neural tangent kernel** (Jacot et al., 2018), and attention in a transformer (DE 404) can be read as a kernel smoother over the tokens.
:::

## In the lab

You will implement a vectorised RBF kernel, a positive-semidefiniteness check, kernel ridge regression (tested against primal ridge through the representer theorem), Pegasos, and dual coordinate ascent. The tests check the KKT conditions, require a duality gap below 0.1%, and require Pegasos to come within 2% of the dual solution's objective.
