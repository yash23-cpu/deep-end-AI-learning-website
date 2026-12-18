## Determinants as signed volume

The determinant of $A \in \mathbb R^{n\times n}$ is the signed volume of the parallelepiped spanned by its columns. Equivalently, it is the factor by which the map $x \mapsto Ax$ scales volumes, and its sign records whether the map flips orientation. It is completely characterised by three properties:

1. $\det I = 1$;
2. swapping two rows flips the sign;
3. it is linear in each row separately, with the other rows held fixed.

Everything else follows from these. Two equal rows force $\det = 0$, because swapping them changes nothing yet must flip the sign. Subtracting a multiple of one row from another leaves $\det$ unchanged, by linearity plus the equal-rows rule. So elimination doesn't change the determinant except through row swaps, and for a triangular matrix it's the product of the diagonal. That gives the practical formula
$$\det A = (\pm 1)\prod_i U_{ii}\quad\text{from } PA = LU,$$
with the sign set by the parity of the permutation. It costs $O(n^3)$. The cofactor expansion, with $n!$ terms, is for theory only: at $n = 25$ it would take longer than the age of the universe.

Further consequences: $\det(AB) = \det A\det B$, $\det A^\top = \det A$, $\det A^{-1} = 1/\det A$, and $\det A = 0$ exactly when $A$ is singular, because the volume collapses.

:::pitfall Determinants are terrible at measuring near-singularity
$\det(0.1\,I_{100}) = 10^{-100}$, yet $0.1\,I$ is perfectly conditioned. $\det$ scales like $c^n$ under $A \mapsto cA$, so its size says nothing about how close to singular a matrix is. Use the condition number or the smallest singular value (module 6). In machine learning, determinants appear as **log-determinants**: Gaussian likelihoods, and the change-of-variables term in normalising flows. Those are computed as $\sum_i\log|U_{ii}|$, or $2\sum_i \log L_{ii}$ from a Cholesky factor, never by forming $\det$ and then taking the log.
:::

## Eigenvalues and eigenvectors

A nonzero $v$ with $Av = \lambda v$ is an **eigenvector**: a direction that $A$ only stretches, by the factor $\lambda$. Rearranging, $(A - \lambda I)v = 0$ with $v \ne 0$, so $A - \lambda I$ must be singular. The eigenvalues are therefore the roots of the **characteristic polynomial**
$$p(\lambda) = \det(A - \lambda I),$$
a polynomial of degree $n$, which has $n$ roots counted with multiplicity, possibly complex. Comparing coefficients of $p(\lambda) = (-1)^n\prod_i(\lambda - \lambda_i)$ gives two invariants worth memorising:
$$\operatorname{tr} A = \sum_i \lambda_i, \qquad \det A = \prod_i \lambda_i.$$

:::example A $2 \times 2$ in under a minute
$A = \begin{pmatrix}4 & 1\\ 2 & 3\end{pmatrix}$ has trace 7 and determinant 10. The eigenvalues solve $\lambda^2 - 7\lambda + 10 = 0$, so they are $5$ and $2$. For $\lambda = 5$: $A - 5I = \begin{pmatrix}-1&1\\2&-2\end{pmatrix}$, whose null space is spanned by $(1, 1)$. For $\lambda = 2$: $\begin{pmatrix}2&1\\2&1\end{pmatrix}$ gives $(1, -2)$. Check: $A(1,-2)^\top = (2, -4)^\top$.
:::

## Diagonalisation and dynamics

If $A$ has $n$ independent eigenvectors, collected as the columns of $X$, then $AX = X\Lambda$, so $A$ is **diagonalisable**:
$$A = X\Lambda X^{-1}, \qquad A^k = X\Lambda^k X^{-1}.$$
The middle factors cancel in $A^k = (X\Lambda X^{-1})(X\Lambda X^{-1})\cdots$. Now consider any linear recurrence $u_{k+1} = Au_k$. Expand the start in the eigenbasis, $u_0 = \sum_i c_i x_i$. Then
$$u_k = A^k u_0 = \sum_i c_i \lambda_i^k x_i.$$
Each eigen-component evolves independently: components with $|\lambda| > 1$ explode, components with $|\lambda| < 1$ decay, and the one with the largest $|\lambda|$ eventually dominates.

:::example Fibonacci, in closed form
$(F_{k+1}, F_k) = A(F_k, F_{k-1})$ with $A = \begin{pmatrix}1&1\\1&0\end{pmatrix}$, which has eigenvalues $\varphi = \frac{1+\sqrt5}{2}$ and $\psi = \frac{1-\sqrt5}{2}$. Expanding gives **Binet's formula**, $F_k = (\varphi^k - \psi^k)/\sqrt5$. Since $|\psi| < 1$, $F_k$ is the nearest integer to $\varphi^k/\sqrt5$. That's the growth rate you saw in naive recursive Fibonacci in DE 101.
:::

Not every matrix is diagonalisable: $\begin{pmatrix}0&1\\0&0\end{pmatrix}$ has the repeated eigenvalue 0 with only a one-dimensional eigenspace. Real matrices can also have complex eigenvalues: a rotation by $\theta$ has eigenvalues $e^{\pm i\theta}$, because no real direction is left unrotated. Eigenvectors for *distinct* eigenvalues are always independent, so a matrix with $n$ distinct eigenvalues is always diagonalisable.

> **ML lens.** Training a linear recurrent network multiplies a hidden state by the same matrix $W$ at every step. Back-propagating through $T$ steps multiplies gradients by $W^\top$ $T$ times. If the largest $|\lambda| > 1$ gradients explode, and if it's below 1 they vanish. That one observation explains why plain RNNs struggled, and why LSTMs, careful initialisation and modern state-space models like S4 and Mamba control the spectrum explicitly.

:::check The recurrence $u_{k+1} = Au_k$ has eigenvalues $1.0$ and $0.5$. What does $u_k$ converge to?
To $c_1 x_1$, the component of $u_0$ along the eigenvector for $\lambda = 1$. The other component shrinks like $0.5^k$. This is exactly how a Markov chain approaches its stationary distribution.
:::

## Markov chains and PageRank

A **column-stochastic** matrix $M$ has nonnegative entries and columns summing to 1. It moves a probability distribution forward one step: $\pi_{k+1} = M\pi_k$. Since $\mathbf 1^\top M = \mathbf 1^\top$, the vector $\mathbf 1$ is an eigenvector of $M^\top$ with eigenvalue 1, so $M$ also has eigenvalue 1. Every eigenvalue satisfies $|\lambda| \le 1$, because $M$ preserves the 1-norm of nonnegative vectors. When every entry of $M$ is positive, the **Perron–Frobenius theorem** guarantees a unique stationary distribution $\pi = M\pi$ with positive entries, and every other eigenvalue has $|\lambda| < 1$, so $\pi_k \to \pi$ from any start.

**PageRank** (Brin and Page, 1998) models a random surfer who follows a random outgoing link with probability $d$, typically $0.85$, and otherwise teleports to a page chosen uniformly at random:
$$G = dM + \frac{1-d}{n}\mathbf 1\mathbf 1^\top.$$
$G$ has all positive entries, so its stationary vector exists, is unique, and gives the ranking. Pages with no outlinks ("dangling" pages) would make a column of $M$ zero, so they are treated as linking to every page.

## Power iteration

Repeatedly multiply and normalise: $v_{k+1} = Av_k / \|Av_k\|$. If $|\lambda_1| > |\lambda_2| \ge \cdots$ and $v_0$ has a nonzero component along $x_1$, the expansion above gives
$$A^k v_0 = \lambda_1^k\Big(c_1x_1 + \sum_{i\ge2} c_i (\lambda_i/\lambda_1)^k x_i\Big),$$
so the direction converges to $x_1$ with error $O(|\lambda_2/\lambda_1|^k)$. The ratio $|\lambda_2/\lambda_1|$, called the **spectral gap** ratio, sets the speed. With eigenvalues 10 and 9 you gain only $\log_{10}(10/9) \approx 0.046$ digits per iteration. The eigenvalue estimate is the **Rayleigh quotient** $v_k^\top A v_k$ for unit $v_k$. For symmetric $A$ its error is $O(|\lambda_2/\lambda_1|^{2k})$, twice as many digits as the vector.

Power iteration needs only matrix–vector products, so it works on sparse matrices with billions of rows. That's how PageRank was computed at web scale. For PageRank one can show $|\lambda_2(G)| \le d$, so the damping factor controls the convergence rate: about $\log(10^{-8})/\log(0.85) \approx 113$ iterations reach $10^{-8}$ accuracy, whatever the size of the web.

:::check Why must $v_0$ be chosen randomly rather than, say, as $e_1$?
If $v_0$ happens to have no component along the dominant eigenvector ($c_1 = 0$), the iteration can never find it in exact arithmetic. A random start has $c_1 \ne 0$ with probability 1.
:::
