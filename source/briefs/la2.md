## Gaussian elimination is a factorisation

Elimination subtracts multiples of pivot rows to make $A$ upper triangular. At step $k$, the **multiplier** $\ell_{ik} = a_{ik}/a_{kk}$ for row $i > k$ is the amount of pivot row $k$ to subtract so that entry $(i,k)$ becomes 0. Each step is multiplication on the left by an elementary matrix $E_{ik} = I - \ell_{ik}e_ie_k^\top$, and its inverse is simply $I + \ell_{ik}e_ie_k^\top$: to undo a subtraction, add it back. Multiplying the inverses in reverse order places the multipliers in their positions without any interaction, which gives the factorisation
$$PA = LU.$$
Here $P$ is a permutation matrix recording the row exchanges, $L$ is unit lower triangular and holds the multipliers, and $U$ is upper triangular and holds the pivots on its diagonal.

:::example Elimination by hand
$A = \begin{pmatrix} 2 & 1 & 1 \\ 4 & -6 & 0 \\ -2 & 7 & 2\end{pmatrix}$. Step 1: $\ell_{21} = 2$, $\ell_{31} = -1$, giving rows $(0, -8, -2)$ and $(0, 8, 3)$. Step 2: $\ell_{32} = 8/(-8) = -1$, and row 3 becomes $(0, 0, 1)$. So
$$L = \begin{pmatrix} 1&0&0\\2&1&0\\-1&-1&1\end{pmatrix},\quad U = \begin{pmatrix}2&1&1\\0&-8&-2\\0&0&1\end{pmatrix},$$
and you should multiply $LU$ to check that it gives back $A$. The pivots are $2, -8, 1$, so $\det A = 2\cdot(-8)\cdot 1 = -16$.
:::

**Cost.** At step $k$ the remaining $(n-k)\times(n-k)$ block is updated, which takes about $2(n-k)^2$ flops. Summing gives $\sum_k 2(n-k)^2 \approx \tfrac23 n^3$ flops. Solving $Ax = b$ afterwards takes one forward substitution ($Lc = Pb$) and one back substitution ($Ux = c$), each $O(n^2)$. Factor once, then solve cheaply for many right-hand sides. That's why you should never compute $A^{-1}$ explicitly just to solve a system: it costs about three times as much and is less accurate.

### Pivoting

Without row exchanges, elimination fails when a pivot is zero, and it is numerically disastrous when a pivot is tiny. Take
$$A = \begin{pmatrix} 10^{-20} & 1 \\ 1 & 1 \end{pmatrix}.$$
The multiplier is $10^{20}$, so the $(2,2)$ entry becomes $1 - 10^{20}$, which rounds to $-10^{20}$. The original 1 is lost entirely, and back substitution returns $x_1 = 0$ instead of the correct $x_1 \approx 1$. **Partial pivoting** swaps in the row with the largest available pivot in absolute value. All multipliers are then at most 1 in magnitude, and elimination is backward stable for essentially every matrix met in practice.

:::check Why can't $P$ be skipped for $A = \begin{pmatrix}0 & 1\\1 & 1\end{pmatrix}$, which is perfectly invertible?
The first pivot is 0, so no multiple of row 1 can clear the $(2,1)$ entry. Swapping the rows gives $PA = \begin{pmatrix}1&1\\0&1\end{pmatrix}$, which is already upper triangular. Every invertible matrix has a factorisation $PA = LU$, but not every invertible matrix has one with $P = I$.
:::

## Rank

Elimination down to **reduced row echelon form** (RREF) reveals the number of pivots $r$, the **rank**. The pivot columns of the *original* $A$ form a basis for its column space. The nonzero rows of the RREF form a basis for its row space. Columns without pivots are **free**: each free variable can be set arbitrarily, and the rest are then determined.

**Row rank equals column rank.** This is a genuinely non-obvious theorem. Here is a short proof. Let $c_1,\dots,c_r$ be a basis of the column space and stack them into $C \in \mathbb R^{m\times r}$. Every column of $A$ is a combination of the $c$'s, so $A = CR$ for some $R \in \mathbb R^{r\times n}$. By the row view of a product, every row of $A$ is a combination of the $r$ rows of $R$, so the row rank is at most $r$, the column rank. Applying the same argument to $A^\top$ gives the reverse inequality. $\blacksquare$

## The four fundamental subspaces

For $A \in \mathbb R^{m\times n}$ of rank $r$:

| Subspace | Lives in | Dimension |
|---|---|---|
| Column space $C(A)$ | $\mathbb R^m$ | $r$ |
| Null space $N(A) = \{x : Ax = 0\}$ | $\mathbb R^n$ | $n - r$ |
| Row space $C(A^\top)$ | $\mathbb R^n$ | $r$ |
| Left null space $N(A^\top)$ | $\mathbb R^m$ | $m - r$ |

The null space has dimension $n - r$ because each of the $n - r$ free variables gives one **special solution**: set that free variable to 1, the other free variables to 0, and solve for the pivot variables. These special solutions are independent, because each one has a 1 where the others have 0, and they span $N(A)$. That's the **rank–nullity theorem**: $\operatorname{rank}(A) + \dim N(A) = n$.

The pairs are **orthogonal complements**. The row space and the null space meet only at 0, are perpendicular, and together fill $\mathbb R^n$. The same holds for the column space and the left null space in $\mathbb R^m$. Strang's "big picture" diagram of the four spaces is worth redrawing from memory: $A$ maps the row space one-to-one onto the column space, and maps the null space to 0.

:::example Reading off the subspaces
$A = \begin{pmatrix}1 & 2 & 3\\ 2 & 4 & 7\end{pmatrix}$. Subtract twice row 1 from row 2 to get $\begin{pmatrix}1&2&3\\0&0&1\end{pmatrix}$. The pivots are in columns 1 and 3, so $r = 2$ and column 2 is free. The special solution sets $x_2 = 1$; then $x_3 = 0$ and $x_1 = -2$, giving $N(A) = \operatorname{span}\{(-2, 1, 0)\}$, of dimension $3 - 2 = 1$. Check: $(-2,1,0)$ is orthogonal to both rows of $A$. $C(A) = \mathbb R^2$, so the left null space is $\{0\}$, of dimension $2 - 2 = 0$.
:::

## What this says about $Ax = b$

- $Ax = b$ has a solution **iff** $b \in C(A)$. Equivalently, $b$ is orthogonal to every $y$ with $A^\top y = 0$. This is the **Fredholm alternative**, and it's what "the equations are consistent" really means.
- If $x_p$ is one solution, then the complete solution set is $\{x_p + x_n : x_n \in N(A)\}$, a shifted copy of the null space.
- Solutions are unique iff $N(A) = \{0\}$, that is, $r = n$.

For a square $n\times n$ matrix, the following are all equivalent: $A$ is invertible; $r = n$; $N(A) = \{0\}$; the columns form a basis of $\mathbb R^n$; elimination produces $n$ nonzero pivots; $\det A \ne 0$; 0 is not an eigenvalue.

:::check A $3 \times 5$ matrix has rank 3. Does $Ax = b$ always have a solution? Is it unique?
$C(A)$ is a 3-dimensional subspace of $\mathbb R^3$, so it is all of $\mathbb R^3$, and a solution always exists. $N(A)$ has dimension $5 - 3 = 2$, so there are infinitely many solutions, forming a plane's worth.
:::

> **ML lens.** An overparameterised linear model has more weights $n$ than data points $m$, so $r \le m < n$ and the null space is nontrivial: infinitely many weight vectors fit the training data exactly. Gradient descent started from zero only ever moves in the row space of $X$, because each gradient $X^\top(\cdot)$ lies there. So it converges to the unique interpolating solution with no null-space component, which is the **minimum-norm** solution. This "implicit regularisation" is one of the first rigorous results about why overparameterised models can still generalise, and you'll see it again in deep learning theory.
