## Projection onto a line

Given a vector $b$ and a line through the origin in direction $a$, which point $p = \hat x a$ on the line is closest to $b$? The answer is the one whose error $e = b - \hat x a$ is **orthogonal** to $a$:
$$a^\top(b - \hat x a) = 0 \;\Longrightarrow\; \hat x = \frac{a^\top b}{a^\top a}, \qquad p = \frac{aa^\top}{a^\top a}\,b.$$
Why does orthogonality give the *closest* point? For any other point $ta$ on the line, $b - ta = e + (\hat x - t)a$, and since $e \perp a$, Pythagoras gives $\|b - ta\|^2 = \|e\|^2 + (\hat x - t)^2\|a\|^2 \ge \|e\|^2$, with equality only at $t = \hat x$.

The matrix $P = \frac{aa^\top}{a^\top a}$ is a **projection matrix**: $P^2 = P$, because projecting twice changes nothing, and $P^\top = P$. It has rank 1. Its column space is the line, and $I - P$ projects onto the orthogonal complement.

## Projection onto a subspace and the normal equations

Now project $b \in \mathbb R^m$ onto the column space of $A \in \mathbb R^{m \times n}$, assuming its columns are independent. The projection is $p = A\hat x$, and the error $b - A\hat x$ must be orthogonal to *every* column of $A$. Stacking those $n$ conditions gives $A^\top(b - A\hat x) = 0$:
$$\boxed{A^\top A\,\hat x = A^\top b}, \qquad P = A(A^\top A)^{-1}A^\top.$$
These are the **normal equations**, and the Pythagoras argument above shows that $A\hat x$ is the closest point of $C(A)$ to $b$. The error $e = b - p$ lies in the left null space $N(A^\top)$. Every $b$ therefore splits uniquely as $b = p + e$, with $p \in C(A)$ and $e \in N(A^\top)$: that is the orthogonal decomposition of $\mathbb R^m$ from module 2, made concrete.

**Lemma.** $A^\top A$ is invertible if and only if the columns of $A$ are independent.

*Proof.* $N(A^\top A) = N(A)$. If $Ax = 0$ then $A^\top A x = 0$. Conversely, if $A^\top Ax = 0$, then $0 = x^\top A^\top A x = \|Ax\|^2$, so $Ax = 0$. The square matrix $A^\top A$ is therefore invertible iff $N(A) = \{0\}$. $\blacksquare$

The trick in that proof, multiplying by $x^\top$ to turn a vector equation into a squared norm, comes up constantly.

## Least squares

When $Ax = b$ has no solution, typically because there are more equations than unknowns and the data are noisy, we choose $\hat x$ to minimise $\|Ax - b\|^2$. Calculus gives the same normal equations as geometry: **least squares is orthogonal projection**.

:::example Fitting a line
Fit $y = c + dt$ to the points $(0, 0), (1, 2), (2, 1)$. The design matrix has rows $(1, t_i)$:
$$A = \begin{pmatrix}1&0\\1&1\\1&2\end{pmatrix},\ b = \begin{pmatrix}0\\2\\1\end{pmatrix},\ A^\top A = \begin{pmatrix}3 & 3\\ 3 & 5\end{pmatrix},\ A^\top b = \begin{pmatrix}3\\4\end{pmatrix}.$$
Solving gives $\hat c = \hat d = \tfrac12$. The fitted values are $p = (0.5, 1, 1.5)$ and the residuals are $e = (-0.5, 1, -0.5)$. Check that $e$ is orthogonal to both columns: $-0.5 + 1 - 0.5 = 0$ and $0 + 1 - 1 = 0$. The first condition says the residuals sum to zero, which is true of every least-squares fit that includes an intercept.
:::

Linear regression with $d$ features uses the design matrix $X \in \mathbb R^{n\times d}$ and gives $\hat w = (X^\top X)^{-1}X^\top y$, at least on paper. The next section explains why you should almost never compute it that way.

:::check In the example, what is the squared error $\|e\|^2$, and can any other line do better?
$0.25 + 1 + 0.25 = 1.5$. No: the error is orthogonal to the column space, so by Pythagoras any other choice $Ax$ gives $\|b - Ax\|^2 = 1.5 + \|A(\hat x - x)\|^2 \ge 1.5$.
:::

## Orthonormal bases and QR

Vectors $q_1,\dots,q_n$ are **orthonormal** if $q_i^\top q_j = \delta_{ij}$ (1 if $i = j$ and 0 otherwise). Stacked as the columns of $Q$, this says $Q^\top Q = I$. Projections then become trivial: $\hat x = Q^\top b$ and $P = QQ^\top$, with no matrix to invert. A *square* $Q$ with orthonormal columns is an **orthogonal matrix**. It satisfies $Q^{-1} = Q^\top$ and preserves lengths and angles, since $\|Qx\|^2 = x^\top Q^\top Q x = \|x\|^2$. Geometrically it is a rotation, a reflection, or a combination of the two.

**Gram–Schmidt** turns independent vectors $a_1, \dots, a_n$ into orthonormal $q_1, \dots, q_n$ with the same nested spans. For each $j$, remove the components of $a_j$ along the earlier $q$'s, then normalise:
$$v_j = a_j - \sum_{i<j}(q_i^\top a_j)\,q_i,\qquad q_j = v_j/\|v_j\|.$$
Since each $a_j$ is a combination of $q_1, \dots, q_j$, we get $A = QR$, with $R$ upper triangular, $r_{ij} = q_i^\top a_j$ and $r_{jj} = \|v_j\|$. Least squares then becomes $QR\hat x \approx b$. Multiply by $Q^\top$ to get $R\hat x = Q^\top b$, a triangular system solved by back substitution.

:::pitfall Classical versus modified Gram–Schmidt
The formula above (classical Gram–Schmidt) computes every coefficient $q_i^\top a_j$ from the *original* $a_j$. In floating point, the computed $q$'s can lose orthogonality badly when the columns are nearly dependent. **Modified** Gram–Schmidt subtracts each projection as soon as it is computed, and uses the partially orthogonalised vector for the next coefficient. It is the same in exact arithmetic and far better in practice. Householder reflections are better still, and they're what `np.linalg.qr` uses.
:::

## Why not just solve the normal equations?

The **condition number** of a matrix with independent columns is $\kappa(A) = \sigma_{\max}/\sigma_{\min}$, the ratio of its largest to smallest singular value (module 6). Roughly, you lose $\log_{10}\kappa$ significant digits when solving a problem involving $A$. Since $A^\top A$ has singular values $\sigma_i^2$,
$$\kappa(A^\top A) = \kappa(A)^2.$$
If $\kappa(A) = 10^6$, forming $A^\top A$ gives $\kappa = 10^{12}$ and leaves only about 4 trustworthy digits out of 16. QR works with $A$ directly, so its error depends on $\kappa(A)$ instead. Library least-squares solvers (`np.linalg.lstsq`, `scipy.linalg.lstsq`) use QR or the SVD, never the normal equations.

:::check Polynomial regression uses columns $1, t, t^2, \ldots, t^{10}$ for $t \in [0, 1]$. Why is this numerically risky, and what is the fix?
The high powers are nearly parallel: $t^9$ and $t^{10}$ look alike on $[0, 1]$. The columns are nearly dependent, $\kappa(A)$ is huge, and squaring it in $A^\top A$ is catastrophic. Use QR, rescale the inputs, or switch to an orthogonal polynomial basis such as Legendre or Chebyshev polynomials.
:::

> **ML lens.** Ordinary least squares is the maximum-likelihood estimator under Gaussian noise (DE 201). Ridge regression replaces $A^\top A$ with $A^\top A + \lambda I$, which shrinks the weights and also improves the conditioning, since every eigenvalue moves up by $\lambda$. The last layer of many networks is a least-squares problem in disguise. Orthogonality returns in orthogonal weight initialisation, and in optimisers such as Muon that orthogonalise gradient updates.
