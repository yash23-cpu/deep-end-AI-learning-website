## The ndarray

A NumPy array is a block of memory plus metadata: a **dtype** (for example `float64`, 8 bytes per element), a **shape** (for example `(100, 20)`) and **strides**, the number of bytes to jump to move one step along each axis. A C-ordered `float64` array of shape `(100, 20)` has strides `(160, 8)`: the next column is 8 bytes away and the next row is 160. Because the layout is uniform, operations run as tight compiled loops, often with SIMD instructions and no per-element interpreter overhead. A vectorised expression is commonly 50 to 500 times faster than the equivalent Python loop, because a Python loop pays for type dispatch, boxing and reference counting on every element.

### Views and copies

Basic slicing returns a **view**: a new array object that shares memory with the original, using a different offset and strides. `X[:, 0] = 0` writes into `X`. `X[::2]` doubles the row stride. `X.T` swaps the strides, so nothing is moved. `reshape` returns a view whenever the existing strides allow it. **Fancy indexing**, with integer arrays or boolean masks, always returns a copy, because the selected elements generally can't be described by strides.

```python
X = np.arange(12.).reshape(3, 4)
r = X[1]          # view: r[:] = 0 zeroes row 1 of X
c = X[[0, 2]]     # copy: changing c leaves X alone
np.shares_memory(X, r), np.shares_memory(X, c)   # (True, False)
```

:::pitfall In-place updates through views
`w = params[:5]; w -= lr * g` updates `params`, but `w = w - lr * g` creates a new array and leaves `params` untouched. Bugs like this silently freeze half a model. When aliasing matters, check it with `np.shares_memory`.
:::

## Broadcasting

Elementwise operations on arrays of different shapes follow one rule. Align the shapes **from the right**. Two dimensions are compatible if they are equal or one of them is 1. Missing leading dimensions count as 1. Size-1 dimensions are virtually stretched, using stride 0, without copying.

```text
(5, 1, 3)
   (4, 3)
---------
(5, 4, 3)    compatible

   (3, 4)
     (3,)
---------
   error: 4 vs 3
```

Two operations come up constantly. Centring the features, `X - X.mean(axis=0)`, broadcasts a `(d,)` vector across an `(n, d)` matrix. Scaling each *row* needs a column, so write `X / X.sum(axis=1, keepdims=True)` or `X / s[:, None]`, which has shape `(n, 1)`. Reductions take an `axis` argument naming the axis to *collapse*: on shape `(n, d)`, `axis=0` gives `(d,)`, and `keepdims=True` gives `(1, d)` so the result broadcasts back against `X`.

:::pitfall Silent outer products
If `y` has shape `(n,)` and `p` has shape `(n, 1)`, then `y - p` has shape `(n, n)`. Nothing raises an error, and a mean-squared error computed from it is meaningless. Assert shapes at function boundaries: `assert p.shape == y.shape`.
:::

:::check `A` has shape `(8, 1, 6, 1)` and `B` has shape `(7, 1, 5)`. What is the shape of `A * B`?
Right-align: `(8, 1, 6, 1)` against `(1, 7, 1, 5)`. Every pair is equal or contains a 1, so the result is `(8, 7, 6, 5)`.
:::

## Thinking in matrices

The canonical exercise is to compute the pairwise squared Euclidean distances between the rows of $X \in \mathbb R^{n\times d}$ and $Y \in \mathbb R^{m\times d}$ without loops. Expand the square:
$$\|x_i - y_j\|^2 = (x_i - y_j)^\top(x_i - y_j) = \|x_i\|^2 + \|y_j\|^2 - 2\,x_i^\top y_j.$$
The whole $n \times m$ matrix is therefore
$$D = s_X \mathbf 1_m^\top + \mathbf 1_n s_Y^\top - 2XY^\top,\qquad s_X = (\|x_i\|^2)_i,\ s_Y = (\|y_j\|^2)_j,$$
which in NumPy is `sx[:, None] + sy[None, :] - 2 * X @ Y.T`. That is one matrix multiply and two broadcasts.

Compare the costs. The broadcast version `((X[:, None, :] - Y[None, :, :])**2).sum(-1)` is also loop-free, but it materialises an $n \times m \times d$ temporary: for $n = m = 10^4$ and $d = 512$, that is 400 GB. The expansion uses $O(nm)$ memory, and its $O(nmd)$ work runs inside a highly optimised matrix multiply. One caution: cancellation can leave tiny negative entries where the true distance is 0, so clip at zero before taking square roots. Nearest-neighbour search, k-means, RBF kernels and attention scores all have this structure.

:::example Counting the work in a matrix product
For $A \in \mathbb R^{n \times k}$ and $B \in \mathbb R^{k\times m}$, each of the $nm$ entries of $AB$ is a dot product of length $k$, so the textbook algorithm does $nmk$ multiplications and roughly $2nmk$ floating-point operations. A transformer layer with model width 4,096 applied to 2,048 tokens multiplies a $2048 \times 4096$ matrix by a $4096 \times 4096$ weight: about $6.9 \times 10^{10}$ FLOPs for one projection. That's why every performance question in deep learning comes back to matrix multiplication.
:::

### einsum

`np.einsum` names the axes explicitly. `"ij,jk->ik"` is a matrix product, `"bij,bjk->bik"` is a batched matrix product, `"ii->"` is the trace, `"ij->ji"` is a transpose, and `"bhqd,bhkd->bhqk"` computes attention scores for every batch and head. The rule is that any index appearing in the inputs but not in the output is summed over. Writing a computation as an einsum string first, then checking it against a slow loop, is a reliable way to get tensor code right.

## A stable softmax

Softmax maps scores $z \in \mathbb R^k$ to a probability vector:
$$\operatorname{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}.$$
It is invariant to adding a constant to every score: multiply the numerator and denominator by $e^{-c}$. Computed naively, `np.exp(1000.0)` overflows to `inf` and the result becomes `nan`. Subtracting $\max_j z_j$ first makes the largest exponent $e^0 = 1$, so nothing overflows and the denominator is at least 1. Along an axis: `Z - Z.max(axis=-1, keepdims=True)`. Module 6 proves why this is accurate and extends it to log-probabilities.

:::check Why does `keepdims=True` matter in the stable softmax?
`Z.max(axis=-1)` on shape `(n, k)` returns shape `(n,)`. Subtracting it from `(n, k)` right-aligns `n` against `k`, which either raises an error or, when $n = k$, silently subtracts the wrong maxima column-wise. `keepdims=True` gives `(n, 1)`, which broadcasts across each row as intended.
:::

## Randomness, done properly

Use a `Generator` object: `rng = np.random.default_rng(seed)`, then `rng.normal(size=(n, d))` and `rng.permutation(n)`. Pass `rng` into functions rather than relying on global state, so experiments are reproducible and independent streams don't interfere. Every lab in this curriculum follows this convention.
