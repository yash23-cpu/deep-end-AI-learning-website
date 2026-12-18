## Every matrix has an SVD

Eigendecomposition needs a square matrix, and even then it may not exist or may be badly conditioned. The **singular value decomposition** always exists, for every matrix of every shape. For any $A \in \mathbb R^{m\times n}$ of rank $r$ there are orthonormal vectors $v_1,\dots,v_r \in \mathbb R^n$, orthonormal vectors $u_1,\dots,u_r \in \mathbb R^m$ and numbers $\sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_r > 0$ with
$$Av_i = \sigma_i u_i, \qquad A = U\Sigma V^\top = \sum_{i=1}^r \sigma_i\, u_i v_i^\top.$$

**Where it comes from.** $A^\top A$ is symmetric and PSD, so by the spectral theorem it has orthonormal eigenvectors $v_i$ with eigenvalues $\lambda_i \ge 0$. Exactly $r$ of them are positive, since $N(A^\top A) = N(A)$. Set $\sigma_i = \sqrt{\lambda_i}$ and $u_i = Av_i/\sigma_i$. The $u_i$ are orthonormal:
$$u_i^\top u_j = \frac{v_i^\top A^\top A v_j}{\sigma_i\sigma_j} = \frac{\lambda_j\, v_i^\top v_j}{\sigma_i\sigma_j} = \delta_{ij}.$$
Since $A$ agrees with $\sum_i\sigma_iu_iv_i^\top$ on every $v_i$ (both give $\sigma_iu_i$) and on the null space (both give 0), the two are equal. The $u_i$ are likewise eigenvectors of $AA^\top$ with the same eigenvalues $\sigma_i^2$.

**Geometry.** Every linear map is a rotation ($V^\top$), followed by an axis-aligned stretch ($\Sigma$), followed by another rotation ($U$), where "rotation" may include a reflection. The unit sphere maps to an ellipsoid with semi-axes $\sigma_iu_i$. The SVD also gives orthonormal bases for all four fundamental subspaces at once: $v_1..v_r$ span the row space, $u_1..u_r$ span the column space, and the remaining columns of the full $V$ and $U$ span the two null spaces.

:::example An SVD by hand
$A = \begin{pmatrix}3 & 0\\4 & 5\end{pmatrix}$. $A^\top A = \begin{pmatrix}25 & 20\\20&25\end{pmatrix}$ has eigenvalues $45$ and $5$, with eigenvectors $(1,1)/\sqrt2$ and $(1,-1)/\sqrt2$. So $\sigma_1 = \sqrt{45} = 3\sqrt5$ and $\sigma_2 = \sqrt5$. Then $u_1 = Av_1/\sigma_1 = (3, 9)/(\sqrt2\cdot3\sqrt5) = (1,3)/\sqrt{10}$, and $u_2 = (3, -1)/\sqrt{10}$. Check: $\sigma_1\sigma_2 = 15 = |\det A|$, as it must be for a square matrix.
:::

## Norms, conditioning and the pseudoinverse

The SVD makes the key matrix quantities explicit.

- **Spectral norm:** $\|A\|_2 = \max_{\|x\|=1}\|Ax\| = \sigma_1$, the maximum stretch.
- **Frobenius norm:** $\|A\|_F^2 = \sum_{ij}A_{ij}^2 = \sum_i\sigma_i^2$, because orthogonal factors don't change it.
- **Condition number:** for full-rank square $A$, $\kappa(A) = \sigma_1/\sigma_n$. A relative perturbation of $b$ in $Ax = b$ can be amplified by up to $\kappa$ in $x$. That's the precise meaning of "lose $\log_{10}\kappa$ digits".
- **Pseudoinverse:** $A^+ = V_r\Sigma_r^{-1}U_r^\top$, which inverts only the nonzero singular values. $x^+ = A^+b$ is the **minimum-norm least-squares solution**. It minimises $\|Ax - b\|$, and among all minimisers it has the smallest $\|x\|$, because it has no null-space component.

:::pitfall Tiny singular values
If $\sigma_n = 10^{-12}$, then $A^+$ multiplies noise in $b$ along $u_n$ by $10^{12}$. Practical solvers **truncate**, treating $\sigma_i < \text{rcond}\cdot\sigma_1$ as zero, or **regularise**. Ridge regression replaces $1/\sigma_i$ with the filter $\sigma_i/(\sigma_i^2 + \lambda)$, which is about $1/\sigma_i$ for large $\sigma_i$ and about $\sigma_i/\lambda$, close to 0, for small ones. Seeing ridge as a smooth spectral filter is one of the most useful insights in applied linear algebra.
:::

## Eckart–Young: the best low-rank approximation

Truncate the sum to get $A_k = \sum_{i=1}^k \sigma_i u_i v_i^\top$. The **Eckart–Young–Mirsky theorem** says that $A_k$ is the best rank-$k$ approximation of $A$ in both the spectral and the Frobenius norm:
$$\min_{\operatorname{rank} B \le k}\|A - B\|_2 = \sigma_{k+1}, \qquad \min_{\operatorname{rank} B \le k}\|A - B\|_F = \sqrt{\textstyle\sum_{i > k}\sigma_i^2}.$$

*Proof for the spectral norm.* $A - A_k = \sum_{i>k}\sigma_iu_iv_i^\top$ has norm $\sigma_{k+1}$, so the minimum is at most that. Now take any $B$ of rank at most $k$. Its null space has dimension at least $n - k$, and $\operatorname{span}(v_1,\dots,v_{k+1})$ has dimension $k+1$, so the two subspaces share a unit vector $w$, because $(n-k) + (k+1) > n$. Then
$$\|(A-B)w\| = \|Aw\| = \Big(\sum_{i\le k+1}\sigma_i^2 (v_i^\top w)^2\Big)^{1/2} \ge \sigma_{k+1}.$$
So $\|A - B\|_2 \ge \sigma_{k+1}$. $\blacksquare$

This one theorem justifies image compression by SVD, latent semantic analysis, collaborative filtering with low-rank matrix factorisation, and the observation behind LoRA, which is that fine-tuning updates are approximately low rank. Storing $A_k$ takes $k(m + n + 1)$ numbers instead of $mn$.

:::check A $1000\times1000$ matrix has singular values $\sigma_i = 1/i$. What fraction of $\|A\|_F^2$ does the rank-10 approximation capture?
$\sum_{i\le10}1/i^2 \approx 1.5498$ out of $\sum_{i\le1000}1/i^2 \approx 1.6439$, which is about $94\%$, using 2% of the storage. Fast-decaying spectra are why low-rank methods work so well on real data.
:::

## Principal component analysis

Given data $x_1,\dots,x_N \in \mathbb R^d$, centre it by subtracting the mean, and stack the rows into $X \in \mathbb R^{N\times d}$. The sample covariance is $C = \frac{1}{N-1}X^\top X$. PCA looks for orthonormal directions of maximal variance. The variance of the data projected onto a unit vector $w$ is $w^\top C w$. The first principal component maximises this Rayleigh quotient, so it is the top eigenvector of $C$. Each later component maximises variance subject to being orthogonal to the earlier ones, which gives the next eigenvectors (Courant–Fischer).

Compute PCA from the SVD of $X$ itself, never by forming $C$:
$$X = U\Sigma V^\top \implies C = V\,\frac{\Sigma^2}{N-1}\,V^\top.$$
So the principal directions are the columns of $V$, the variances are $\sigma_i^2/(N-1)$, and the **explained-variance ratio** of component $i$ is $\sigma_i^2/\sum_j\sigma_j^2$. The projected coordinates (scores) are $XV_k = U_k\Sigma_k$. Avoiding $X^\top X$ avoids squaring the condition number, exactly as in least squares.

There are two equivalent views. PCA keeps the most variance, and PCA minimises reconstruction error. For a $k$-dimensional subspace with orthonormal basis $W$, the reconstruction error $\|X - XWW^\top\|_F^2$ equals $\|X\|_F^2 - \|XW\|_F^2$, so maximising the variance kept is the same as minimising the error. By Eckart–Young, the top $k$ components achieve error $\sum_{i>k}\sigma_i^2$, and no $k$-dimensional subspace does better.

> **Caveats a serious practitioner knows.** PCA is not scale-invariant, so standardise features measured in different units. It finds only *linear* structure. The sign of each component is arbitrary, so normalise it before comparing runs. Components with tiny variance may be noise, or may be exactly the signal you care about. And principal components of trained network weights, activations and embeddings are a workhorse of interpretability research, from finding "truth directions" to steering vectors.
