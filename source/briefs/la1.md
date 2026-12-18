## Linear combinations are the whole subject

A vector $v \in \mathbb R^n$ is an ordered list of $n$ numbers. Geometrically it is an arrow from the origin. The two fundamental operations are addition and scalar multiplication, and together they give the **linear combination**
$$c_1 v_1 + c_2 v_2 + \cdots + c_k v_k.$$
Almost every question in this course is a question about linear combinations.

- The **span** of $v_1, \ldots, v_k$ is the set of all their linear combinations. It is always a subspace: it contains 0 and is closed under addition and scaling.
- The vectors are **linearly independent** if the only combination giving 0 is the trivial one, $c_1 = \cdots = c_k = 0$. Equivalently, no vector is a combination of the others, and every vector in the span can be written as a combination in exactly one way.
- A **basis** of a subspace is an independent set that spans it. Every basis of a given subspace has the same number of vectors, its **dimension**.

:::example Testing independence
Are $v_1 = (1, 2, 3)$, $v_2 = (4, 5, 6)$ and $v_3 = (7, 8, 9)$ independent? Look for $c$ with $c_1v_1 + c_2v_2 + c_3v_3 = 0$. The differences $v_2 - v_1 = (3,3,3)$ and $v_3 - v_2 = (3,3,3)$ are equal, so $v_1 - 2v_2 + v_3 = 0$. The vectors are dependent and span only a plane in $\mathbb R^3$. Three vectors in $\mathbb R^3$ that *look* generic can still be dependent. Module 2 gives a systematic test: elimination.
:::

:::check Can four vectors in $\mathbb R^3$ be independent?
No. Any independent set in $\mathbb R^3$ has at most 3 vectors, because the dimension is 3. With four vectors, some nontrivial combination must give 0. Module 2 proves why: a $3\times4$ matrix has at most 3 pivots, so it must have a free column.
:::

## Dot products, lengths and angles

The **dot product** $u^\top v = \sum_i u_i v_i$ gives the length $\|v\| = \sqrt{v^\top v}$ and the angle, through $u^\top v = \|u\|\,\|v\|\cos\theta$. For that formula to define a real angle, we need $|u^\top v| \le \|u\|\,\|v\|$.

**Theorem (Cauchy–Schwarz).** For all $u, v \in \mathbb R^n$, $|u^\top v| \le \|u\|\,\|v\|$, with equality iff one vector is a multiple of the other.

*Proof.* If $v = 0$ both sides are 0. Otherwise, for every real $t$,
$$0 \le \|u - tv\|^2 = \|u\|^2 - 2t\,u^\top v + t^2\|v\|^2.$$
A quadratic in $t$ that is never negative has a discriminant that is at most zero: $4(u^\top v)^2 - 4\|u\|^2\|v\|^2 \le 0$. Equality means the quadratic touches zero at some $t$, so $u = tv$. $\blacksquare$

The triangle inequality $\|u + v\| \le \|u\| + \|v\|$ follows by expanding $\|u+v\|^2$ and applying Cauchy–Schwarz to the cross term. **Cosine similarity** between embedding vectors, used everywhere from word vectors to retrieval, is exactly $\cos\theta = u^\top v/(\|u\|\|v\|)$.

## The column picture

For $A \in \mathbb R^{m \times n}$ with columns $a_1, \dots, a_n$,
$$Ax = x_1 a_1 + x_2 a_2 + \cdots + x_n a_n.$$
**$Ax$ is a linear combination of the columns of $A$**, weighted by the entries of $x$. So $Ax = b$ asks whether $b$ is in the span of the columns, and if so, with which weights. The row picture, in which each equation is a hyperplane and the solution is their intersection, is equivalent, but it becomes hopeless to visualise beyond three dimensions. The column picture scales to any dimension.

:::example Both pictures at once
For $A = \begin{pmatrix} 2 & -1 \\ 1 & 1\end{pmatrix}$ and $b = (1, 5)$: in the row picture, $2x - y = 1$ and $x + y = 5$ are two lines meeting at $(2, 3)$. In the column picture, $2\,(2, 1) + 3\,(-1, 1) = (4 - 3,\ 2 + 3) = (1, 5)$. These are the same numbers, read as weights on columns.
:::

## Four ways to see $C = AB$

With $A$ of shape $m\times k$ and $B$ of shape $k \times n$:

1. **Entries:** $C_{ij} = \sum_{\ell} A_{i\ell}B_{\ell j}$, the dot product of row $i$ of $A$ with column $j$ of $B$.
2. **Columns:** column $j$ of $C$ is $A$ times column $j$ of $B$. Every column of $C$ is a combination of the columns of $A$.
3. **Rows:** row $i$ of $C$ is row $i$ of $A$ times $B$, a combination of the rows of $B$.
4. **Outer products:** $C = \sum_{\ell=1}^{k} (\text{column } \ell \text{ of } A)(\text{row } \ell \text{ of } B)$, a sum of $k$ rank-one matrices.

All four compute the same numbers in different orders. Check view 4 against view 1: entry $(i, j)$ of the $\ell$-th outer product is $A_{i\ell}B_{\ell j}$, and summing over $\ell$ gives $C_{ij}$.

View 2 gives an immediate fact: the column space of $AB$ is contained in the column space of $A$, so $\operatorname{rank}(AB) \le \operatorname{rank}(A)$. View 3 gives $\operatorname{rank}(AB) \le \operatorname{rank}(B)$. View 4 is the one most people never learn, and it matters most later. The SVD writes any matrix as a sum of rank-one pieces, ordered by importance. **Low-rank adaptation (LoRA)** fine-tunes a language model by adding a product $BA$ of two thin matrices, $d\times r$ and $r \times d$ with $r \ll d$, to a frozen weight matrix. That update has rank at most $r$ and only $2dr$ parameters instead of $d^2$.

:::check $u \in \mathbb R^{5}$ and $v \in \mathbb R^{7}$ are nonzero. What are the shape and the rank of $uv^\top$, and what does its column space look like?
It is $5 \times 7$. Column $j$ is $v_j u$, so every column is a multiple of $u$. The column space is the line through $u$, and the rank is 1.
:::

## Matrices are linear maps

A function $T : \mathbb R^n \to \mathbb R^m$ is **linear** if $T(cx + dy) = cT(x) + dT(y)$ for all vectors $x, y$ and scalars $c, d$.

**Theorem.** Every linear map $T:\mathbb R^n \to \mathbb R^m$ is multiplication by a unique $m\times n$ matrix, whose $j$-th column is $T(e_j)$.

*Proof.* Write $x = \sum_j x_j e_j$. By linearity, $T(x) = \sum_j x_j T(e_j)$, which by the column picture is $Ax$ with columns $T(e_j)$. If $Ax = Bx$ for every $x$, then taking $x = e_j$ shows the columns agree, so the matrix is unique. $\blacksquare$

So to find the matrix of a rotation, a reflection or a projection, ask where each basis vector goes. Rotation by $\theta$ sends $e_1 \mapsto (\cos\theta, \sin\theta)$ and $e_2 \mapsto (-\sin\theta, \cos\theta)$, which gives its matrix immediately.

Matrix multiplication is **composition**: $(AB)x = A(Bx)$, so $B$ is applied first. That's why the product is associative (composition of functions is associative) but not commutative (rotating then projecting differs from projecting then rotating), and why the shapes must chain as $(m\times k)(k\times n)$.

:::pitfall Associativity is free, but cost isn't
$(AB)x$ and $A(Bx)$ are equal, but for $n\times n$ matrices the first costs $O(n^3)$ and the second $O(n^2)$. Backpropagation is, at heart, the choice to multiply a chain of Jacobians in the cheap order.
:::

## The transpose

The transpose satisfies $(AB)^\top = B^\top A^\top$ and $(A^\top)^\top = A$. Its real meaning is the identity
$$x^\top (A y) = (A^\top x)^\top y \qquad\text{for all } x, y:$$
$A^\top$ is the map that moves $A$ to the other side of a dot product. That identity is why backpropagation through a linear layer $y = Wx$ sends the upstream gradient $g = \partial L/\partial y$ back as $W^\top g$. The first-order change in the loss is $g^\top W\,dx = (W^\top g)^\top dx$, so the gradient with respect to $x$ is $W^\top g$. You will derive this properly in DE 103. For now, note that it is nothing but the transpose identity.

A matrix with $A^\top = A$ is **symmetric**. Covariance matrices, Hessians and Gram matrices $X^\top X$ are all symmetric, and module 5 shows they have especially well-behaved eigenvalues.
