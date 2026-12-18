DE.course({
id:"la",code:"DE 102",zone:1,order:2,title:"Linear Algebra",
tagline:"Vectors, subspaces, projections, eigenvalues and the SVD: the language every model is written in.",
modeled:[["MIT 18.06 Linear Algebra (Gilbert Strang)","https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/"],["MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning","https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/"]],
texts:[["Gilbert Strang, Introduction to Linear Algebra, 6th ed. (Wellesley-Cambridge, 2023)","https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html"],["Sheldon Axler, Linear Algebra Done Right, 4th ed. (free, open access)","https://linear.axler.net/"],["Boyd and Vandenberghe, Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares (free)","https://web.stanford.edu/~boyd/vmls/"]],
prereq:["py"],
intro:md`A neural network layer is a matrix multiplication followed by a nonlinearity. An embedding is a vector. Attention is a product of three matrices. Principal component analysis, least-squares regression, PageRank, LoRA fine-tuning and spectral clustering are linear algebra with a thin layer of interpretation on top. This course builds the subject the way MIT 18.06 does, from the geometry of $Ax$ to the singular value decomposition, and adds the computational perspective of 18.065: what the algorithms cost and how they fail.

You will learn to see a matrix four ways (a table of numbers, a set of columns, a linear map, and a product of simpler factors) and to move fluently between them. Strang is the main text; read Axler alongside it when you want the proof-first view without determinants.

**Format.** Six modules. Each problem set mixes computation by hand with proofs; each lab implements a core algorithm from scratch and checks it against NumPy.`,
modules:[
{id:"la1",title:"Vectors, linear combinations and the four views of a product",
brief:md`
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
`,
read:[
{min:300,t:"Strang, Introduction to Linear Algebra, 6th ed., ch. 1 (vectors and matrices) and sections 2.1, 2.4",u:"https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html",req:true,note:"The column picture and the rules for matrix multiplication. Work problems in each section, not just the reading."},
{min:150,t:"MIT 18.06 lectures 1–3 (Strang, video)",u:"https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/",req:true,note:"Lecture 1, 'The geometry of linear equations', is one of the most-watched mathematics lectures ever recorded."},
{min:45,t:"3Blue1Brown, Essence of Linear Algebra, chapters 1–4",u:"https://www.3blue1brown.com/topics/linear-algebra",req:false,note:"Linear transformations and matrix multiplication as composition, animated."},
{min:360,t:"Axler, Linear Algebra Done Right, 4th ed., ch. 1–2",u:"https://linear.axler.net/",req:false,note:"Vector spaces, span, independence, bases and dimension from the axioms."}],
ex:[
{t:"num",q:md`Compute the dot product of $u = (1, 2, 3)$ and $v = (4, -5, 6)$.`,a:12,tol:0,why:md`$4 - 10 + 18 = 12$.`},
{t:"multi",q:md`Which sets of vectors span $\mathbb R^2$? Select all that apply.`,o:[md`$\{(1,0), (0,1)\}$`,md`$\{(1,2), (2,4)\}$`,md`$\{(1,1), (1,-1), (0,5)\}$`,md`$\{(0,0), (1,0)\}$`],a:[0,2],why:md`$(1,2)$ and $(2,4)$ are parallel, so they span only a line; the zero vector adds nothing. Three vectors in $\mathbb R^2$ are necessarily dependent but can still span.`},
{t:"mc",q:md`$A$ is $3\times 2$ and $B$ is $2 \times 4$. Which statement is correct?`,o:[md`$AB$ is $3\times4$ and $BA$ is undefined`,md`$AB$ is $2\times2$ and $BA$ is $4\times3$`,"Both $AB$ and $BA$ are defined",md`$AB$ is $4\times3$`],a:0,why:md`Inner dimensions must match: $(3\times\underline{2})(\underline{2}\times4)$ works and gives $3\times4$; $(2\times\underline 4)(\underline 3\times2)$ does not.`},
{t:"num",q:md`Let $A = \begin{pmatrix}1 & 2\\ 3 & 4\end{pmatrix}$ and $x = (2, -1)$. Using the column picture, $Ax = 2a_1 - a_2$. What is the **second** entry of $Ax$?`,a:2,tol:0,why:md`$2(1,3) - (2,4) = (0, 2)$.`},
{t:"num",q:md`What is the rank of the outer product $uv^\top$ for nonzero $u \in \mathbb R^5$, $v \in \mathbb R^7$?`,a:1,tol:0,why:md`Every column of $uv^\top$ is $v_j u$, a multiple of $u$, so the column space is the line through $u$.`},
{t:"proof",q:md`Prove that $(AB)^\top = B^\top A^\top$ for $A \in \mathbb R^{m\times k}$ and $B \in \mathbb R^{k\times n}$, by comparing entries.`,sol:md`Both sides are $n \times m$. For the $(i, j)$ entry,
$$\bigl((AB)^\top\bigr)_{ij} = (AB)_{ji} = \sum_{\ell=1}^k A_{j\ell}B_{\ell i}.$$
On the other side,
$$(B^\top A^\top)_{ij} = \sum_{\ell=1}^k (B^\top)_{i\ell}(A^\top)_{\ell j} = \sum_{\ell=1}^k B_{\ell i}A_{j\ell}.$$
The sums are equal term by term, since real multiplication commutes. ∎`}
]},
{id:"la2",title:"Elimination, rank and the four fundamental subspaces",
brief:md`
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
`,
read:[
{min:450,t:"Strang, ch. 2 (solving linear equations) and ch. 3 (the four subspaces)",u:"https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html",req:true,note:"Sections 2.3–2.6 cover elimination and A = LU; sections 3.1–3.5 cover the subspaces, rank and dimension."},
{min:350,t:"MIT 18.06 lectures 4–10",u:"https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/",req:true,note:"Lecture 10 is 'The four fundamental subspaces'."},
{min:45,t:"Gilbert Strang, The Fundamental Theorem of Linear Algebra, American Mathematical Monthly 100(9), 1993",u:"https://www.jstor.org/stable/2324660",req:false,note:"Strang's own short paper on the big picture."},
{min:180,t:"Trefethen and Bau, Numerical Linear Algebra (SIAM, 1997), lectures 20–22",u:"https://epubs.siam.org/doi/book/10.1137/1.9780898719574",req:false,note:"Gaussian elimination, pivoting and stability, rigorously."}],
ex:[
{t:"num",q:md`What is the rank of $\begin{pmatrix}1&2&3\\2&4&6\\1&0&1\end{pmatrix}$?`,a:2,tol:0,why:md`Row 2 is twice row 1. Row 3 is not a multiple of row 1, so two rows are independent: rank 2.`},
{t:"num",q:md`$A$ is $5 \times 8$ with rank 3. What is the dimension of its null space?`,a:5,tol:0,why:md`Rank–nullity: $\dim N(A) = n - r = 8 - 3 = 5$.`},
{t:"num",q:md`Same $A$ ($5\times8$, rank 3). What is the dimension of its left null space $N(A^\top)$?`,a:2,tol:0,why:md`$N(A^\top) \subseteq \mathbb R^m$ has dimension $m - r = 5 - 3 = 2$.`},
{t:"multi",q:md`For a square $n \times n$ matrix $A$, which conditions are each equivalent to "$A$ is invertible"? Select all that apply.`,o:["The rank is $n$","The null space contains only the zero vector",md`$\det A \neq 0$`,"The columns are mutually orthogonal"],a:[0,1,2],why:md`Orthogonal columns (all nonzero) imply invertibility, but the converse fails: $\begin{pmatrix}1&1\\0&1\end{pmatrix}$ is invertible with non-orthogonal columns.`},
{t:"mc",q:md`Why does partial pivoting matter in floating-point Gaussian elimination?`,o:["It keeps every multiplier at most 1 in magnitude, preventing small pivots from amplifying rounding errors","It reduces the operation count from $O(n^3)$ to $O(n^2)$","It is needed only for singular matrices","It makes $L$ orthogonal"],a:0,why:md`Dividing by a tiny pivot creates huge multipliers; subsequent subtractions lose the original information to rounding. Choosing the largest pivot bounds the growth in practice.`},
{t:"proof",q:md`Prove that the null space $N(A)$ is orthogonal to the row space $C(A^\top)$: if $Ax = 0$ and $y = A^\top z$ for some $z$, then $x^\top y = 0$.`,sol:md`$x^\top y = x^\top A^\top z = (Ax)^\top z = 0^\top z = 0.$ Intuitively, $Ax = 0$ says $x$ is orthogonal to every row of $A$, hence to every linear combination of the rows. Combined with rank–nullity ($\dim C(A^\top) + \dim N(A) = n$), this shows the two subspaces are orthogonal complements. ∎`}
],
lab:{title:"Lab: LU solve with partial pivoting",pkgs:["numpy"],
prompt:md`Implement, without \`np.linalg\`:

1. \`lu_factor(A)\` returning \`(P, L, U)\` with \`P @ A == L @ U\`, using partial pivoting. \`P\` is a permutation matrix, \`L\` unit lower triangular, \`U\` upper triangular. Raise \`ValueError\` if a pivot is (numerically) zero, using a tolerance of \`1e-12\` times the largest absolute entry of \`A\`.
2. \`lu_solve(P, L, U, b)\` solving $Ax = b$ by forward then back substitution.
3. \`rank(A, tol=1e-10)\`: the number of pivots found by row reduction with partial pivoting (works for rectangular matrices).

Loops over rows and columns are expected here.`,
starter:md`import numpy as np

def lu_factor(A):
    A = np.array(A, dtype=float)
    n = A.shape[0]
    # your code here

def lu_solve(P, L, U, b):
    pass

def rank(A, tol=1e-10):
    pass
`,
tests:md`import numpy as np, ast
for node in ast.walk(ast.parse(__src__)):
    if isinstance(node, ast.Attribute) and node.attr == "linalg":
        raise AssertionError("don't use np.linalg in your solution")
rng = np.random.default_rng(0)
A = rng.normal(size=(6, 6))
res = lu_factor(A)
assert res is not None, "lu_factor returned None"
P, L, U = res
assert np.allclose(P @ A, L @ U), "P A must equal L U"
assert np.allclose(np.triu(U), U) and np.allclose(np.tril(L), L) and np.allclose(np.diag(L), 1), "triangular structure"
assert np.allclose(np.abs(L), np.minimum(np.abs(L), 1 + 1e-12)), "partial pivoting keeps |multipliers| <= 1"
b = rng.normal(size=6)
assert np.allclose(lu_solve(P, L, U, b), np.linalg.solve(A, b)), "lu_solve is wrong"
B = np.array([[1e-20, 1.0], [1.0, 1.0]])
x = lu_solve(*lu_factor(B), np.array([1.0, 2.0]))
assert np.allclose(x, [1.0, 1.0]), "tiny pivot: pivoting should rescue this system"
try:
    lu_factor(np.array([[1.0, 2.0], [2.0, 4.0]])); raise AssertionError("singular matrix should raise ValueError")
except ValueError:
    pass
assert rank(np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]])) == 2
assert rank(rng.normal(size=(4, 7))) == 4
assert rank(rng.normal(size=(7, 3)) @ rng.normal(size=(3, 5))) == 3
print("all good")
`,
solution:md`import numpy as np

def lu_factor(A):
    A = np.array(A, dtype=float)
    n = A.shape[0]
    U = A.copy()
    L = np.eye(n)
    perm = np.arange(n)
    tol = 1e-12 * max(np.abs(A).max(), 1e-300)
    for k in range(n):
        p = k + np.argmax(np.abs(U[k:, k]))
        if abs(U[p, k]) <= tol:
            raise ValueError("matrix is singular")
        if p != k:
            U[[k, p]] = U[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
            perm[[k, p]] = perm[[p, k]]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    P = np.eye(n)[perm]
    return P, L, U

def lu_solve(P, L, U, b):
    c = P @ np.asarray(b, dtype=float)
    n = len(c)
    y = np.zeros(n)
    for i in range(n):
        y[i] = c[i] - L[i, :i] @ y[:i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x

def rank(A, tol=1e-10):
    U = np.array(A, dtype=float)
    m, n = U.shape
    scale = max(np.abs(U).max(), 1e-300)
    r = 0
    for k in range(n):
        if r == m:
            break
        p = r + np.argmax(np.abs(U[r:, k]))
        if abs(U[p, k]) <= tol * scale:
            continue
        U[[r, p]] = U[[p, r]]
        U[r + 1:] -= np.outer(U[r + 1:, k] / U[r, k], U[r])
        r += 1
    return r
`}},
{id:"la3",title:"Orthogonality, projections and least squares",
brief:md`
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
The formula above (classical Gram–Schmidt) computes every coefficient $q_i^\top a_j$ from the *original* $a_j$. In floating point, the computed $q$'s can lose orthogonality badly when the columns are nearly dependent. **Modified** Gram–Schmidt subtracts each projection as soon as it is computed, and uses the partially orthogonalised vector for the next coefficient. It is the same in exact arithmetic and far better in practice. Householder reflections are better still, and they're what \`np.linalg.qr\` uses.
:::

## Why not just solve the normal equations?

The **condition number** of a matrix with independent columns is $\kappa(A) = \sigma_{\max}/\sigma_{\min}$, the ratio of its largest to smallest singular value (module 6). Roughly, you lose $\log_{10}\kappa$ significant digits when solving a problem involving $A$. Since $A^\top A$ has singular values $\sigma_i^2$,
$$\kappa(A^\top A) = \kappa(A)^2.$$
If $\kappa(A) = 10^6$, forming $A^\top A$ gives $\kappa = 10^{12}$ and leaves only about 4 trustworthy digits out of 16. QR works with $A$ directly, so its error depends on $\kappa(A)$ instead. Library least-squares solvers (\`np.linalg.lstsq\`, \`scipy.linalg.lstsq\`) use QR or the SVD, never the normal equations.

:::check Polynomial regression uses columns $1, t, t^2, \ldots, t^{10}$ for $t \in [0, 1]$. Why is this numerically risky, and what is the fix?
The high powers are nearly parallel: $t^9$ and $t^{10}$ look alike on $[0, 1]$. The columns are nearly dependent, $\kappa(A)$ is huge, and squaring it in $A^\top A$ is catastrophic. Use QR, rescale the inputs, or switch to an orthogonal polynomial basis such as Legendre or Chebyshev polynomials.
:::

> **ML lens.** Ordinary least squares is the maximum-likelihood estimator under Gaussian noise (DE 201). Ridge regression replaces $A^\top A$ with $A^\top A + \lambda I$, which shrinks the weights and also improves the conditioning, since every eigenvalue moves up by $\lambda$. The last layer of many networks is a least-squares problem in disguise. Orthogonality returns in orthogonal weight initialisation, and in optimisers such as Muon that orthogonalise gradient updates.
`,
read:[
{min:240,t:"Strang, ch. 4: Orthogonality (sections 4.1–4.4)",u:"https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html",req:true,note:"Orthogonal subspaces, projections, least squares, and Gram–Schmidt with A = QR."},
{min:240,t:"Boyd and Vandenberghe, VMLS, ch. 5 (orthogonality, Gram–Schmidt) and ch. 12–13 (least squares, data fitting)",u:"https://web.stanford.edu/~boyd/vmls/",req:true,note:"The applied view: regression, feature engineering and validation, all as least squares."},
{min:200,t:"MIT 18.06 lectures 14–17",u:"https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/",req:false},
{min:300,t:"Trefethen and Bau, Numerical Linear Algebra, lectures 7–11",u:"https://epubs.siam.org/doi/book/10.1137/1.9780898719574",req:false,note:"QR factorisation, Householder triangularisation and why the normal equations are unstable."}],
ex:[
{t:"num",q:md`Project $b = (3, 4)$ onto the line through $a = (1, 0)$. What is the length of the error vector $e = b - p$?`,a:4,tol:1e-9,why:md`$\hat x = a^\top b / a^\top a = 3$, so $p = (3, 0)$ and $e = (0, 4)$.`},
{t:"num",q:md`Fit the line $y = c + dt$ by least squares to the points $(t, y) = (0, 6), (1, 0), (2, 0)$. What is the slope $d$?`,a:-3,tol:1e-9,why:md`$A = \begin{pmatrix}1&0\\1&1\\1&2\end{pmatrix}$, $A^\top A = \begin{pmatrix}3&3\\3&5\end{pmatrix}$, $A^\top b = (6, 0)$. Solving gives $c = 5$, $d = -3$. (This is Strang's running example.)`},
{t:"multi",q:md`$P$ is the orthogonal projection matrix onto a subspace $S \ne \{0\}, \mathbb R^n$. Which are true? Select all that apply.`,o:["$P^2 = P$",md`$P^\top = P$`,"$P$ is invertible","$I - P$ is the projection onto the orthogonal complement of $S$"],a:[0,1,3],why:md`$P$ sends every vector orthogonal to $S$ to zero, so it has a non-trivial null space and isn't invertible (unless $S = \mathbb R^n$).`},
{t:"mc",q:md`If $\kappa(A) = 10^{6}$, roughly what is the condition number of $A^\top A$?`,o:["$10^{12}$","$10^{6}$","$10^{3}$","$1$"],a:0,why:md`The singular values of $A^\top A$ are the squares of those of $A$, so $\kappa(A^\top A) = \kappa(A)^2$. In double precision you'd keep only about 4 significant digits.`},
{t:"mc",q:md`$Q \in \mathbb R^{m \times n}$ has orthonormal columns ($m > n$). Which statement is **false**?`,o:[md`$QQ^\top = I_m$`,md`$Q^\top Q = I_n$`,md`$\\|Qx\\| = \\|x\\|$ for every $x$`,md`The least-squares solution of $Qx = b$ is $Q^\top b$`],a:0,why:md`$QQ^\top$ is the projection onto the $n$-dimensional column space, not the identity on $\mathbb R^m$.`},
{t:"proof",q:md`Derive the normal equations by calculus: show that $f(x) = \|Ax - b\|^2$ has gradient $\nabla f(x) = 2A^\top(Ax - b)$, and explain why any $\hat x$ with $A^\top A\hat x = A^\top b$ is a global minimiser.`,sol:md`Expand: $f(x) = x^\top A^\top A x - 2b^\top A x + b^\top b$. Using $\nabla(x^\top M x) = (M + M^\top)x$ and $\nabla(c^\top x) = c$, with $M = A^\top A$ symmetric,
$$\nabla f(x) = 2A^\top A x - 2A^\top b = 2A^\top(Ax - b).$$
Setting it to zero gives $A^\top A\hat x = A^\top b$. For global optimality, for any $x$ write $x = \hat x + d$:
$$f(\hat x + d) = \|(A\hat x - b) + Ad\|^2 = f(\hat x) + 2d^\top A^\top(A\hat x - b) + \|Ad\|^2 = f(\hat x) + \|Ad\|^2 \ge f(\hat x).$$
The cross term vanishes by the normal equations. (Equivalently, $f$ is convex because its Hessian $2A^\top A$ is positive semidefinite.) ∎`}
],
lab:{title:"Lab: QR by modified Gram–Schmidt, and least squares",pkgs:["numpy"],
prompt:md`Implement without \`np.linalg\`:

1. \`mgs_qr(A)\` returns \`(Q, R)\` for $A \in \mathbb R^{m\times n}$ with independent columns, using **modified** Gram–Schmidt: when orthogonalising, subtract each projection from the *current* working vector rather than from the original column. $Q$ is $m\times n$ with orthonormal columns; $R$ is $n\times n$ upper triangular.
2. \`back_sub(R, y)\` solves $Rx = y$ for upper-triangular $R$.
3. \`lstsq(A, b)\` returns the least-squares solution using your QR.

The tests include an ill-conditioned problem where the normal equations lose noticeably more accuracy than QR.`,
starter:md`import numpy as np

def mgs_qr(A):
    A = np.array(A, dtype=float)
    m, n = A.shape
    Q = np.zeros((m, n)); R = np.zeros((n, n))
    # your code here
    return Q, R

def back_sub(R, y):
    pass

def lstsq(A, b):
    pass
`,
tests:md`import numpy as np, ast
for node in ast.walk(ast.parse(__src__)):
    if isinstance(node, ast.Attribute) and node.attr == "linalg":
        raise AssertionError("don't use np.linalg in your solution")
rng = np.random.default_rng(3)
A = rng.normal(size=(20, 5))
Q, R = mgs_qr(A)
assert np.allclose(Q.T @ Q, np.eye(5), atol=1e-10), "Q's columns must be orthonormal"
assert np.allclose(Q @ R, A), "QR must reproduce A"
assert np.allclose(np.triu(R), R), "R must be upper triangular"
b = rng.normal(size=20)
assert np.allclose(lstsq(A, b), np.linalg.lstsq(A, b, rcond=None)[0]), "least squares is wrong"
t = np.linspace(0, 1, 40)
V = np.vander(t, 9, increasing=True)
x_true = np.ones(9)
y = V @ x_true
x_qr = lstsq(V, y)
x_ne = np.linalg.solve(V.T @ V, V.T @ y)
err_qr, err_ne = np.abs(x_qr - x_true).max(), np.abs(x_ne - x_true).max()
assert err_qr < 1e-4, f"QR error too large on an ill-conditioned fit: {err_qr:.2e}"
print(f"max error, QR: {err_qr:.1e}   normal equations: {err_ne:.1e}")
print("all good")
`,
solution:md`import numpy as np

def mgs_qr(A):
    A = np.array(A, dtype=float)
    m, n = A.shape
    Q = np.zeros((m, n)); R = np.zeros((n, n))
    V = A.copy()
    for j in range(n):
        R[j, j] = np.sqrt(V[:, j] @ V[:, j])
        Q[:, j] = V[:, j] / R[j, j]
        for k in range(j + 1, n):
            R[j, k] = Q[:, j] @ V[:, k]
            V[:, k] -= R[j, k] * Q[:, j]
    return Q, R

def back_sub(R, y):
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - R[i, i + 1:] @ x[i + 1:]) / R[i, i]
    return x

def lstsq(A, b):
    Q, R = mgs_qr(A)
    return back_sub(R, Q.T @ b)
`}},
{id:"la4",title:"Determinants, eigenvalues and dynamics",
brief:md`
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
`,
read:[
{min:300,t:"Strang, ch. 5 (determinants) and ch. 6, sections 6.1–6.2 (eigenvalues, diagonalisation)",u:"https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html",req:true},
{min:45,t:"Brin and Page, The Anatomy of a Large-Scale Hypertextual Web Search Engine (1998)",u:"http://infolab.stanford.edu/~backrub/google.html",req:true,note:"Read section 2.1 on PageRank. Notice how informally it is stated; then write the matrix down yourself."},
{min:30,t:"3Blue1Brown, Essence of Linear Algebra, chapters 6 and 14 (determinant, eigenvectors)",u:"https://www.3blue1brown.com/topics/linear-algebra",req:false},
{min:120,t:"Bryan and Leise, The $25,000,000,000 Eigenvector: The Linear Algebra Behind Google, SIAM Review 48(3), 2006",u:"https://epubs.siam.org/doi/10.1137/050623280",req:false,note:"A short, rigorous treatment of PageRank's existence and uniqueness."}],
ex:[
{t:"num",q:md`Compute $\det\begin{pmatrix}2&1\\1&3\end{pmatrix}$.`,a:5,tol:0,why:md`$2\cdot3 - 1\cdot1 = 5$.`},
{t:"num",q:md`What is the **largest** eigenvalue of $\begin{pmatrix}2&1\\1&2\end{pmatrix}$?`,a:3,tol:1e-9,why:md`Trace 4, determinant 3, so $\lambda^2 - 4\lambda + 3 = 0$, giving $\lambda = 1, 3$. Eigenvectors $(1,-1)$ and $(1,1)$.`},
{t:"num",q:md`The two-state Markov matrix $M = \begin{pmatrix}0.9 & 0.2\\ 0.1 & 0.8\end{pmatrix}$ acts on column probability vectors. What is the first component of its stationary distribution?`,a:2/3,tol:1e-4,why:md`Solve $(M - I)\pi = 0$: $-0.1\pi_1 + 0.2\pi_2 = 0$, so $\pi_1 = 2\pi_2$, and normalising gives $\pi = (2/3, 1/3)$.`},
{t:"mc",q:md`Power iteration on a matrix with eigenvalues $10, 9, 1$ converges slowly. Why?`,o:[md`The error contracts by $|\lambda_2/\lambda_1| = 0.9$ per step, so each step gains little`,"Because the smallest eigenvalue is 1","Because the matrix might not be symmetric","Power iteration always needs exactly $n$ steps"],a:0,why:md`About 22 iterations per decimal digit, since $0.9^{22} \approx 0.1$. Shifts and Krylov methods (Lanczos, Arnoldi) fix this.`},
{t:"num",q:md`A $3\times 3$ matrix has eigenvalues $2, -1, 4$. What is $\det(A^2)$?`,a:64,tol:0,why:md`$\det A = 2\cdot(-1)\cdot 4 = -8$ and $\det(A^2) = (\det A)^2 = 64$. Equivalently, $A^2$ has eigenvalues $4, 1, 16$.`},
{t:"proof",q:md`Let $Av_1 = \lambda_1 v_1$ and $Av_2 = \lambda_2 v_2$ with $v_1, v_2 \ne 0$ and $\lambda_1 \ne \lambda_2$. Prove that $v_1$ and $v_2$ are linearly independent.`,sol:md`Suppose $c_1v_1 + c_2v_2 = 0$. Apply $A$: $c_1\lambda_1v_1 + c_2\lambda_2v_2 = 0$. Multiply the original equation by $\lambda_2$ and subtract:
$$c_1(\lambda_1 - \lambda_2)v_1 = 0.$$
Since $\lambda_1 \ne \lambda_2$ and $v_1 \ne 0$, $c_1 = 0$. Then $c_2v_2 = 0$ forces $c_2 = 0$. ∎ (The same argument by induction shows that eigenvectors for $n$ distinct eigenvalues are independent, so such a matrix is diagonalisable.)`}
],
lab:{title:"Lab: power iteration and PageRank",pkgs:["numpy"],
prompt:md`1. \`power_iteration(A, iters=1000, tol=1e-12)\` returns \`(lam, v)\`: the dominant eigenvalue (as a Rayleigh quotient $v^\top A v$ with unit $v$) and its unit eigenvector, with the sign chosen so the largest-magnitude entry of \`v\` is positive. Start from a vector of ones. Stop early when successive iterates differ by less than \`tol\`.
2. \`pagerank(adj, d=0.85, iters=200)\`: \`adj[i][j] = 1\` means page \`i\` links to page \`j\`. Build the column-stochastic link matrix (a page with no outlinks links to every page uniformly), form the damped matrix, and return the stationary vector, summing to 1, by power iteration. No \`np.linalg.eig\`.`,
starter:md`import numpy as np

def power_iteration(A, iters=1000, tol=1e-12):
    pass

def pagerank(adj, d=0.85, iters=200):
    pass
`,
tests:md`import numpy as np
A = np.array([[2.0, 1.0], [1.0, 2.0]])
res = power_iteration(A)
assert res is not None, "power_iteration returned None"
lam, v = res
assert abs(lam - 3.0) < 1e-8, f"dominant eigenvalue should be 3, got {lam}"
assert np.allclose(v, np.array([1, 1]) / np.sqrt(2), atol=1e-6), "eigenvector should be (1,1)/sqrt(2)"
rng = np.random.default_rng(0)
B = rng.normal(size=(6, 6)); B = B @ B.T
lam, v = power_iteration(B, iters=5000)
w = np.linalg.eigvalsh(B)
assert abs(lam - w[-1]) < 1e-6 * w[-1], "wrong dominant eigenvalue on a random SPD matrix"
assert np.allclose(B @ v, lam * v, atol=1e-5 * lam)
adj = np.array([[0, 1, 1, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, 0]])
pr = pagerank(adj)
assert pr is not None and abs(pr.sum() - 1) < 1e-9, "PageRank must sum to 1"
M = (adj / adj.sum(1, keepdims=True)).T
G = 0.85 * M + 0.15 / 4
ref = np.linalg.matrix_power(G, 500)[:, 0]
assert np.allclose(pr, ref, atol=1e-8), f"PageRank values wrong: {pr}"
assert np.argmax(pr) == 2, "page 2 should rank highest"
adj2 = np.array([[0, 1, 0], [0, 0, 0], [1, 1, 0]])
pr2 = pagerank(adj2)
assert abs(pr2.sum() - 1) < 1e-9 and (pr2 > 0).all(), "dangling page handled"
print("all good")
`,
solution:md`import numpy as np

def power_iteration(A, iters=1000, tol=1e-12):
    A = np.asarray(A, dtype=float)
    v = np.ones(A.shape[0]) / np.sqrt(A.shape[0])
    for _ in range(iters):
        w = A @ v
        w /= np.linalg.norm(w)
        if np.linalg.norm(w - v) < tol:
            v = w
            break
        v = w
    if v[np.argmax(np.abs(v))] < 0:
        v = -v
    return float(v @ A @ v), v

def pagerank(adj, d=0.85, iters=200):
    adj = np.asarray(adj, dtype=float)
    n = adj.shape[0]
    out = adj.sum(axis=1)
    M = np.where(out[:, None] > 0, adj / np.maximum(out, 1)[:, None], 1.0 / n).T
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        r = d * (M @ r) + (1 - d) / n
    return r / r.sum()
`}},
{id:"la5",title:"Symmetric matrices, quadratic forms and positive definiteness",
brief:md`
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
`,
read:[
{min:200,t:"Strang, ch. 6, sections 6.3–6.5 (symmetric matrices, positive definite matrices)",u:"https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html",req:true},
{min:150,t:"MIT 18.06 lectures 25–27 (symmetric matrices, positive definiteness, minima)",u:"https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/",req:true},
{min:150,t:"Deisenroth, Faisal and Ong, Mathematics for Machine Learning, ch. 4 (matrix decompositions)",u:"https://mml-book.github.io/",req:false,note:"Free PDF. Sections 4.2–4.4 cover Cholesky and eigendecomposition with ML in mind."},
{min:300,t:"Axler, Linear Algebra Done Right, 4th ed., ch. 7 (operators on inner product spaces)",u:"https://linear.axler.net/",req:false,note:"The spectral theorem proved properly."}],
ex:[
{t:"multi",q:md`Which matrices are positive definite? Select all that apply.`,o:[md`$\begin{pmatrix}2&-1\\-1&2\end{pmatrix}$`,md`$\begin{pmatrix}1&2\\2&1\end{pmatrix}$`,md`$\begin{pmatrix}1&0\\0&0\end{pmatrix}$`,md`$X^\top X$ for an $X$ with independent columns`],a:[0,3],why:md`The first has eigenvalues 1 and 3. The second has eigenvalues 3 and $-1$ (determinant $-3$). The third is only semidefinite: $x = (0,1)$ gives $0$.`},
{t:"num",q:md`What is the minimum of $x^\top S x$ over unit vectors $x$, for $S = \begin{pmatrix}2&-1\\-1&2\end{pmatrix}$?`,a:1,tol:1e-9,why:md`The minimum of the Rayleigh quotient is $\lambda_{\min} = 1$, attained at $x = (1,1)/\sqrt2$.`},
{t:"num",q:md`A random vector has covariance $\Sigma = \begin{pmatrix}4&0\\0&1\end{pmatrix}$. What is the variance of its projection onto the unit vector $u = (1,1)/\sqrt2$, i.e. $u^\top\Sigma u$?`,a:2.5,tol:1e-9,why:md`$u^\top\Sigma u = \tfrac12(4 + 1) = 2.5$. The maximum over unit $u$ would be 4, along $(1,0)$: the first principal component.`},
{t:"mc",q:md`At a critical point of a smooth function, the Hessian has eigenvalues $3, 0.5, -0.01$. The point is:`,o:["A saddle point","A local minimum","A local maximum","Impossible to classify without third derivatives"],a:0,why:md`Eigenvalues of both signs mean the function curves up in some directions and down in another. Only a zero eigenvalue would leave the second-order test inconclusive.`},
{t:"mc",q:md`Which is the cheapest reliable numerical test of whether a symmetric matrix is positive definite?`,o:["Attempt a Cholesky factorisation; it succeeds iff the matrix is PD","Compute all leading principal minors by cofactor expansion","Check that all entries are positive","Check that the diagonal entries are positive"],a:0,why:md`Cholesky costs about $n^3/3$ flops and breaks down (a non-positive pivot) exactly when the matrix isn't PD. Positive entries are neither necessary nor sufficient.`},
{t:"proof",q:md`Let $S$ be real symmetric. Prove that (a) every eigenvalue of $S$ is real, and (b) eigenvectors for distinct eigenvalues are orthogonal. For (a), allow complex $v$ and use the conjugate transpose $v^*$.`,sol:md`**(a)** Let $Sv = \lambda v$ with $v \in \mathbb C^n$, $v \ne 0$. Then $v^*Sv = \lambda v^*v$. Taking the conjugate transpose of the scalar $v^*Sv$ and using $S^* = S$ (real and symmetric): $\overline{v^*Sv} = v^*S^*v = v^*Sv$, so $v^*Sv$ is real. Since $v^*v = \|v\|^2 > 0$ is real, $\lambda = v^*Sv / v^*v$ is real.

**(b)** Let $Sv_1 = \lambda_1v_1$, $Sv_2 = \lambda_2v_2$, $\lambda_1 \ne \lambda_2$. Then
$$\lambda_1 v_2^\top v_1 = v_2^\top S v_1 = (Sv_2)^\top v_1 = \lambda_2 v_2^\top v_1,$$
using $S = S^\top$. So $(\lambda_1 - \lambda_2)v_2^\top v_1 = 0$, which forces $v_2^\top v_1 = 0$. ∎`}
],
lab:{title:"Lab: Cholesky and sampling correlated Gaussians",pkgs:["numpy"],
prompt:md`1. \`cholesky(S)\` returns lower-triangular \`L\` with positive diagonal and \`L @ L.T == S\`. Raise \`ValueError\` if \`S\` is not positive definite (a non-positive pivot appears). No \`np.linalg\`.
2. \`sample_gaussian(mu, S, n, rng)\` returns an \`(n, d)\` array of samples from $\mathcal N(\mu, S)$, using $x = \mu + Lz$ with $z \sim \mathcal N(0, I)$ drawn by \`rng.standard_normal\`.

Why does $x = \mu + Lz$ have covariance $S$? Answer for yourself before running: $\operatorname{Cov}(Lz) = L\operatorname{Cov}(z)L^\top$.`,
starter:md`import numpy as np

def cholesky(S):
    pass

def sample_gaussian(mu, S, n, rng):
    pass
`,
tests:md`import numpy as np, ast
src_no_tests = __src__
for node in ast.walk(ast.parse(src_no_tests)):
    if isinstance(node, ast.Attribute) and node.attr == "linalg":
        raise AssertionError("don't use np.linalg in your solution")
rng = np.random.default_rng(0)
X = rng.normal(size=(30, 5))
S = X.T @ X + 0.1 * np.eye(5)
L = cholesky(S)
assert L is not None, "cholesky returned None"
assert np.allclose(np.tril(L), L) and (np.diag(L) > 0).all(), "L must be lower triangular with positive diagonal"
assert np.allclose(L @ L.T, S), "L L^T must equal S"
for bad in [np.array([[1.0, 2.0], [2.0, 1.0]]), np.array([[1.0, 0.0], [0.0, 0.0]])]:
    try:
        cholesky(bad); raise AssertionError("non-PD matrix should raise ValueError")
    except ValueError:
        pass
mu = np.array([1.0, -2.0])
C = np.array([[2.0, 1.2], [1.2, 1.0]])
Z = sample_gaussian(mu, C, 200000, np.random.default_rng(1))
assert Z.shape == (200000, 2)
assert np.allclose(Z.mean(0), mu, atol=0.02), "sample mean is off"
assert np.allclose(np.cov(Z.T), C, atol=0.03), "sample covariance is off"
print("all good")
`,
solution:md`import numpy as np

def cholesky(S):
    S = np.asarray(S, dtype=float)
    n = S.shape[0]
    L = np.zeros_like(S)
    for j in range(n):
        d = S[j, j] - L[j, :j] @ L[j, :j]
        if d <= 0:
            raise ValueError("matrix is not positive definite")
        L[j, j] = np.sqrt(d)
        for i in range(j + 1, n):
            L[i, j] = (S[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]
    return L

def sample_gaussian(mu, S, n, rng):
    L = cholesky(S)
    z = rng.standard_normal((n, len(mu)))
    return np.asarray(mu) + z @ L.T
`}},
{id:"la6",title:"The singular value decomposition, PCA and low rank",
brief:md`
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
`,
read:[
{min:240,t:"Strang, ch. 7: The singular value decomposition (sections 7.1–7.4)",u:"https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html",req:true,note:"Image compression, PCA and the geometry of the SVD."},
{min:180,t:"Gilbert Strang, Linear Algebra and Learning from Data (2019), sections I.8–I.9 and MIT 18.065 lectures 6–7",u:"https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/",req:true,note:"The SVD, Eckart–Young and PCA, with the machine learning motivation."},
{min:75,t:"Jonathon Shlens, A Tutorial on Principal Component Analysis (2014)",u:"https://arxiv.org/abs/1404.1100",req:false,note:"Derives PCA from first principles and is unusually clear about its assumptions."},
{min:45,t:"Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (2021)",u:"https://arxiv.org/abs/2106.09685",req:false,note:"Read section 4 and section 7: the hypothesis that fine-tuning updates have low intrinsic rank."}],
ex:[
{t:"num",q:md`A matrix has singular values $5, 3, 1$. What is the Frobenius-norm error of its best rank-1 approximation? (4 decimal places)`,a:Math.sqrt(10),tol:1e-4,why:md`$\sqrt{\sigma_2^2 + \sigma_3^2} = \sqrt{9 + 1} = \sqrt{10} \approx 3.1623$. The spectral-norm error would be $\sigma_2 = 3$.`},
{t:"num",q:md`What is the condition number $\kappa_2$ of $\operatorname{diag}(100, 0.01)$?`,a:1e4,tol:1e-6,why:md`$\sigma_1/\sigma_2 = 100/0.01 = 10^4$.`},
{t:"num",q:md`The centred data matrix $X$ has singular values $3, 2, 1$. What fraction of the total variance does the first principal component explain? (4 decimal places)`,a:9/14,tol:1e-4,why:md`Variances are proportional to $\sigma_i^2$: $9/(9+4+1) = 9/14 \approx 0.6429$.`},
{t:"mc",q:md`For centred data $X = U\Sigma V^\top$, the principal directions in feature space are:`,o:["The columns of $V$ (right singular vectors)","The columns of $U$ (left singular vectors)",md`The rows of $\Sigma$`,md`The eigenvectors of $XX^\top$`],a:0,why:md`$X^\top X = V\Sigma^2V^\top$, so $V$ diagonalises the covariance. The columns of $U\Sigma$ are the projected coordinates (scores) of the data points.`},
{t:"mc",q:md`Why do numerical libraries compute PCA via the SVD of $X$ rather than the eigendecomposition of $X^\top X$?`,o:[md`Forming $X^\top X$ squares the condition number and can destroy small singular values in floating point`,"The SVD is always faster",md`Eigendecompositions don't exist for $X^\top X$`,"The SVD gives different principal components"],a:0,why:md`Same reason as QR versus the normal equations: squaring $\sigma_i$ pushes small ones below machine precision relative to the largest.`},
{t:"proof",q:md`Using the SVD and the fact that orthogonal matrices preserve the Frobenius norm ($\|QM\|_F = \|MQ'\|_F = \|M\|_F$ for orthogonal $Q, Q'$), prove that $\|A\|_F^2 = \sum_i \sigma_i^2$. Then show $\|A\|_2 = \sigma_1$, where $\|A\|_2 = \max_{\|x\| = 1}\|Ax\|$.`,sol:md`**Frobenius.** $\|A\|_F = \|U\Sigma V^\top\|_F = \|\Sigma\|_F = \sqrt{\sum_i\sigma_i^2}$, since $\Sigma$ is diagonal. (Orthogonal invariance follows from $\|M\|_F^2 = \operatorname{tr}(M^\top M)$ and $\operatorname{tr}(M^\top Q^\top QM) = \operatorname{tr}(M^\top M)$; for right multiplication use the cyclic property of the trace.)

**Spectral.** For a unit $x$, put $y = V^\top x$, also a unit vector. Then
$$\|Ax\|^2 = \|U\Sigma y\|^2 = \|\Sigma y\|^2 = \sum_i \sigma_i^2y_i^2 \le \sigma_1^2\sum_iy_i^2 = \sigma_1^2.$$
Equality holds at $x = v_1$ (so $y = e_1$). Hence $\|A\|_2 = \sigma_1$. ∎`}
],
lab:{title:"Lab: PCA from the SVD, and rank-k compression",pkgs:["numpy"],
prompt:md`Implement:

1. \`pca(X, k)\` returns a dict with \`"mean"\` (shape \`(d,)\`), \`"components"\` (shape \`(k, d)\`, orthonormal rows, sorted by decreasing variance), \`"explained_variance_ratio"\` (shape \`(k,)\`) and \`"scores"\` (shape \`(N, k)\`). Use \`np.linalg.svd\` on the **centred** data. Fix signs so that the largest-magnitude entry of each component is positive.
2. \`reconstruct(model, scores)\` maps scores back to the original space.
3. \`low_rank(A, k)\` returns the best rank-\`k\` approximation of \`A\`.

The tests compare against an independent eigendecomposition of the covariance.`,
starter:md`import numpy as np

def pca(X, k):
    pass

def reconstruct(model, scores):
    pass

def low_rank(A, k):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
Z = rng.normal(size=(500, 3)) * np.array([5.0, 2.0, 0.5])
R = np.linalg.qr(rng.normal(size=(6, 6)))[0][:3]
X = Z @ R + rng.normal(scale=0.05, size=(500, 6)) + 10
m = pca(X, 2)
assert m is not None, "pca returned None"
C, S, E = m["components"], m["scores"], m["explained_variance_ratio"]
assert C.shape == (2, 6) and S.shape == (500, 2) and E.shape == (2,)
assert np.allclose(C @ C.T, np.eye(2), atol=1e-10), "components must be orthonormal"
w, V = np.linalg.eigh(np.cov(X.T))
for i in range(2):
    ref = V[:, -1 - i]
    assert abs(abs(ref @ C[i]) - 1) < 1e-6, f"component {i} doesn't match the covariance eigenvector"
    assert C[i][np.argmax(np.abs(C[i]))] > 0, "sign convention"
assert np.allclose(E, w[::-1][:2] / w.sum(), atol=1e-8), "explained variance ratio"
assert np.allclose(m["mean"], X.mean(0))
Xh = reconstruct(m, S)
assert Xh.shape == X.shape
full = pca(X, 6)
assert np.allclose(reconstruct(full, full["scores"]), X), "full-rank reconstruction must be exact"
A = rng.normal(size=(8, 5))
s = np.linalg.svd(A, compute_uv=False)
for k in [1, 2, 4]:
    Ak = low_rank(A, k)
    assert np.linalg.matrix_rank(Ak) == k
    assert abs(np.linalg.norm(A - Ak, 2) - s[k]) < 1e-10, "Eckart-Young spectral error"
    assert abs(np.linalg.norm(A - Ak) - np.sqrt((s[k:] ** 2).sum())) < 1e-10, "Eckart-Young Frobenius error"
print("all good")
`,
solution:md`import numpy as np

def pca(X, k):
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    Xc = X - mu
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = Vt[:k].copy()
    for i in range(k):
        if comps[i][np.argmax(np.abs(comps[i]))] < 0:
            comps[i] = -comps[i]
    evr = s[:k] ** 2 / (s ** 2).sum()
    return {"mean": mu, "components": comps, "explained_variance_ratio": evr, "scores": Xc @ comps.T}

def reconstruct(model, scores):
    return scores @ model["components"] + model["mean"]

def low_rank(A, k):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k]
`}}
],
exam:{intro:"Closed book. Do the computations by hand; a calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`$A$ is $4\times 6$ and its columns span $\mathbb R^4$. What is $\dim N(A)$?`,a:2,tol:0,why:md`The column space is all of $\mathbb R^4$, so $r = 4$ and $\dim N(A) = 6 - 4 = 2$.`},
{t:"num",q:md`Compute $\det\begin{pmatrix}1&2&0\\0&3&1\\2&0&1\end{pmatrix}$.`,a:7,tol:0,why:md`Expanding along the first row: $1(3\cdot1 - 1\cdot0) - 2(0\cdot1 - 1\cdot2) + 0 = 3 + 4 = 7$.`},
{t:"mc",q:md`$A = QR$ with $Q$ orthonormal columns. The least-squares solution of $Ax = b$ satisfies:`,o:[md`$R\hat x = Q^\top b$`,md`$\hat x = R^\top Q b$`,md`$Q\hat x = R b$`,md`$\hat x = Q^\top R^{-1} b$`],a:0,why:md`Substitute $A = QR$ into $A^\top A\hat x = A^\top b$: $R^\top R\hat x = R^\top Q^\top b$, and $R^\top$ is invertible.`},
{t:"num",q:md`A symmetric $2\times2$ matrix has trace 7 and determinant 10. What is its smallest eigenvalue?`,a:2,tol:1e-9,why:md`$\lambda^2 - 7\lambda + 10 = 0$ gives $\lambda = 2, 5$.`},
{t:"multi",q:md`Which statements are true for every real matrix $A$? Select all that apply.`,o:[md`$A^\top A$ is positive semidefinite`,"$A$ has a singular value decomposition","$A$ is diagonalisable","The row rank equals the column rank"],a:[0,1,3],why:md`Diagonalisability can fail, e.g. for $\begin{pmatrix}0&1\\0&0\end{pmatrix}$, and needs a square matrix anyway. The SVD exists for every matrix.`},
{t:"num",q:md`Power iteration is applied to a symmetric matrix with eigenvalues $8, 4, 1$. After 10 iterations, the error in the eigenvector direction has been reduced by roughly what factor? Give $(\lambda_2/\lambda_1)^{10}$ as a decimal.`,a:Math.pow(0.5,10),tol:1e-6,why:md`$(4/8)^{10} = 2^{-10} \approx 0.000977$.`},
{t:"mc",q:md`LoRA fine-tunes a $4096\times4096$ weight matrix by adding $BA$ with $B \in \mathbb R^{4096\times 8}$ and $A \in \mathbb R^{8\times4096}$. What is the largest possible rank of the update, and how many trainable parameters does it have?`,o:["Rank 8, 65,536 parameters","Rank 4096, 65,536 parameters","Rank 8, 16,777,216 parameters","Rank 16, 32,768 parameters"],a:0,why:md`$\operatorname{rank}(BA) \le 8$, and the parameter count is $2 \times 4096 \times 8 = 65{,}536$, versus $16.8$ million for the full matrix.`},
{t:"proof",q:md`Let $P$ be a symmetric matrix with $P^2 = P$. Prove that every eigenvalue of $P$ is 0 or 1, and that for every $b$ the vectors $Pb$ and $b - Pb$ are orthogonal.`,sol:md`If $Pv = \lambda v$ with $v \ne 0$, then $\lambda v = Pv = P^2v = \lambda^2 v$, so $\lambda^2 = \lambda$ and $\lambda \in \{0, 1\}$.

For orthogonality: $(Pb)^\top(b - Pb) = b^\top P^\top b - b^\top P^\top P b = b^\top P b - b^\top P^2 b = b^\top P b - b^\top P b = 0$, using $P^\top = P$ and $P^2 = P$. ∎ So such a $P$ is exactly an orthogonal projection onto its column space.`}
]},
project:{hours:12,title:"Eigen-digits: PCA, compression and nearest neighbours",
brief:md`Use linear algebra alone to build a digit classifier and a compression scheme, and explain precisely why it works.

**Data.** The 8×8 \`load_digits\` set from scikit-learn (1,797 images) is fine; MNIST (70,000 images of 28×28) is better. Hold out 20% as a test set.

**Requirements**

1. Implement PCA with your own code from the lab (the SVD call is allowed). Plot the explained-variance curve and report how many components retain 90%, 95% and 99% of the variance.
2. Visualise the mean image and the first 16 principal components as images ("eigen-digits"). Describe in words what the first three capture.
3. Reconstruct test digits from $k = 5, 10, 20, 50$ components and plot them beside the originals. Report the mean squared reconstruction error against $k$, and verify numerically that it matches the sum of the discarded eigenvalues (Eckart–Young).
4. Classify test digits by 1-nearest-neighbour **in PCA space**, using the vectorised pairwise-distance function from DE 101. Plot test accuracy against $k$. Compare with 1-NN on raw pixels in both accuracy and running time.
5. Project the data to 2-D with PCA and scatter-plot it coloured by label. Which digits overlap, and why is that unsurprising?

**Write-up (two pages).** Explain why PCA-space nearest neighbours can match or beat raw-pixel nearest neighbours while being far cheaper. Discuss what PCA cannot capture (for example, a digit shifted by two pixels) and what kind of model would.`,
rubric:["PCA implemented with your own centring, sign convention and projection code","Explained-variance curve with the 90/95/99% thresholds reported","Eigen-digit images shown and interpreted","Reconstruction error versus k matches the discarded eigenvalue sum","1-NN accuracy versus k compared with raw pixels, including timing","Two-page write-up addresses what linear structure can and cannot capture"]}
});
