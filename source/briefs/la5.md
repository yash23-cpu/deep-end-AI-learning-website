## The spectral theorem

Real symmetric matrices ($S = S^\top$) are the best-behaved matrices in mathematics. The **spectral theorem** says:

1. all eigenvalues of $S$ are real;
2. eigenvectors for distinct eigenvalues are orthogonal, and an orthonormal eigenbasis can always be chosen, even when eigenvalues repeat;
3. hence $S = Q\Lambda Q^\top$ with $Q$ orthogonal, or equivalently
$$S = \sum_{i=1}^n \lambda_i\, q_iq_i^\top,$$
a weighted sum of rank-one projections onto mutually orthogonal directions.

Parts 1 and 2 are this module's proof problem. Part 3 needs one more idea: if $q$ is a unit eigenvector, then $S$ maps the orthogonal complement $q^\perp$ into itself, because $x \perp q$ implies $q^\top Sx = (Sq)^\top x = \lambda q^\top x = 0$. Restrict $S$ to $q^\perp$ and repeat, by induction on the dimension. Compare this with a general matrix, where eigenvectors can be far from orthogonal and $X^{-1}$ can be badly conditioned. Symmetric matrices never have that problem.

Covariance matrices, Hessians, Gram matrices $X^\top X$, kernel matrices and graph Laplacians are all symmetric. That's why this theorem underlies PCA, second-order optimisation, Gaussian processes, kernel methods and spectral clustering.

## Quadratic forms

A symmetric $S$ defines the **quadratic form** $f(x) = x^\top S x = \sum_{i,j}S_{ij}x_ix_j$. Rotate into the eigenbasis with $y = Q^\top x$:
$$x^\top S x = x^\top Q\Lambda Q^\top x = y^\top \Lambda y = \sum_i \lambda_i y_i^2.$$
The cross terms disappear. In eigen-coordinates a quadratic form is a weighted sum of squares, and its shape can be read off the eigenvalues. If all $\lambda_i > 0$, the level sets $x^\top Sx = 1$ are ellipsoids with axes along the eigenvectors and semi-axis lengths $1/\sqrt{\lambda_i}$. If the signs are mixed, the level sets are hyperboloids and the graph is a saddle.

Since $\|y\| = \|x\|$, the same computation gives the **Rayleigh quotient** bounds
$$\lambda_{\min} \le \frac{x^\top S x}{x^\top x} \le \lambda_{\max},$$
because $\sum\lambda_i y_i^2$ is a weighted average of the $\lambda_i$ with weights $y_i^2/\|y\|^2$. Equality holds at the corresponding eigenvectors. More generally, the **Courant–Fischer theorem** says that $\lambda_k$ is the maximum of the Rayleigh quotient over vectors orthogonal to the top $k-1$ eigenvectors. Maximising variance in PCA is exactly maximising a Rayleigh quotient.

:::example Reading a quadratic form
$f(x) = 5x_1^2 + 4x_1x_2 + 2x_2^2 = x^\top\begin{pmatrix}5 & 2\\2&2\end{pmatrix}x$. The off-diagonal entry is *half* the cross coefficient. The trace is 7 and the determinant is 6, so the eigenvalues are $6$, along $(2,1)/\sqrt5$, and $1$, along $(1,-2)/\sqrt5$. On the unit circle $f$ ranges between 1 and 6. The level set $f = 1$ is an ellipse whose long axis, of semi-length 1, points along $(1, -2)$, and whose short axis, of semi-length $1/\sqrt6$, points along $(2, 1)$.
:::

## Positive definiteness

$S$ is **positive definite**, written $S \succ 0$, if $x^\top S x > 0$ for every $x \ne 0$, and **positive semidefinite** ($S \succeq 0$) if $x^\top Sx \ge 0$. For symmetric $S$ the following tests for $S \succ 0$ are equivalent:

- all eigenvalues are positive (immediate from $\sum\lambda_iy_i^2$);
- all pivots in elimination without row exchanges are positive;
- all leading principal minors, the determinants of the upper-left $k\times k$ blocks, are positive (**Sylvester's criterion**);
- $S = R^\top R$ for some $R$ with independent columns. In particular, the **Cholesky factorisation** $S = LL^\top$ exists, with $L$ lower triangular and a positive diagonal.

The pivots and the minors are linked: the $k$-th pivot is $D_k/D_{k-1}$, the ratio of consecutive leading minors. In practice, **attempting a Cholesky factorisation is the test**. It costs $\tfrac13n^3$ flops, half of LU, because symmetry means only one triangle is computed. It succeeds if and only if $S \succ 0$, and it fails at the first non-positive pivot.

:::example Cholesky by hand
For $S = \begin{pmatrix}4&2\\2&3\end{pmatrix}$, match $LL^\top$ entry by entry: $\ell_{11}^2 = 4$ gives $\ell_{11} = 2$; then $\ell_{21}\ell_{11} = 2$ gives $\ell_{21} = 1$; then $\ell_{21}^2 + \ell_{22}^2 = 3$ gives $\ell_{22} = \sqrt2$. All diagonal entries are positive, so $S \succ 0$. For $\begin{pmatrix}1 & 2\\2&1\end{pmatrix}$ the same steps require $\ell_{22}^2 = 1 - 4 < 0$, so the matrix is indefinite.
:::

Every Gram matrix $X^\top X$ is PSD, since $x^\top X^\top Xx = \|Xx\|^2 \ge 0$, and it is PD if and only if $X$ has independent columns. Every covariance matrix is PSD for the same reason: $u^\top\Sigma u = \operatorname{Var}(u^\top x) \ge 0$. Sampling from $\mathcal N(\mu, \Sigma)$ uses Cholesky: if $z \sim \mathcal N(0, I)$ then $\mu + Lz$ has covariance $LL^\top = \Sigma$.

:::check Is $\Sigma = \begin{pmatrix}1 & 0.9 & 0.9\\0.9 & 1 & -0.9\\0.9&-0.9&1\end{pmatrix}$ a valid correlation matrix?
No. Its determinant is $1 - 3(0.81) - 2(0.729) = -2.888 < 0$, so some eigenvalue is negative and $\Sigma \not\succeq 0$. Intuitively, if variable 1 is strongly positively correlated with both 2 and 3, then 2 and 3 can't be strongly *negatively* correlated with each other. Hand-built covariance matrices fail this test more often than you would expect.
:::

## Why optimisation cares

Near a critical point $x^\ast$ of a smooth function $f$, where $\nabla f(x^\ast) = 0$, Taylor's theorem gives
$$f(x^\ast + h) = f(x^\ast) + \tfrac12 h^\top H h + o(\|h\|^2),$$
where $H$ is the symmetric Hessian. If $H \succ 0$, then $x^\ast$ is a strict local minimum. If $H$ has eigenvalues of both signs, it's a **saddle**: $f$ goes up along some eigenvectors and down along others. If $H$ is only semidefinite, the second-order test is inconclusive. In high-dimensional loss landscapes, saddles vastly outnumber local minima, because a random symmetric matrix is unlikely to have every one of its millions of eigenvalues positive.

For the quadratic $f(x) = \tfrac12x^\top Sx$, gradient descent with step $\eta$ gives $x_{k+1} = (I - \eta S)x_k$. Along eigenvector $q_i$ the error is multiplied by $1 - \eta\lambda_i$ each step. Stability needs $\eta < 2/\lambda_{\max}$, and with the best fixed step the slowest direction contracts by a factor of only about $1 - 2/\kappa$ per step, where $\kappa = \lambda_{\max}/\lambda_{\min}$. Narrow valleys (large $\kappa$) make gradient descent zig-zag across the valley while creeping along it. That one calculation motivates momentum, Adam, preconditioning and Newton's method in DE 202.
