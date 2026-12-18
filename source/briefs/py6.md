## How a double is stored

An IEEE 754 double is
$$(-1)^s \times 1.f \times 2^{e-1023},$$
with 1 sign bit, 11 exponent bits and a 52-bit fraction $f$, giving 53 significant bits once you count the implicit leading 1. Consequences you must internalise:

- **Machine epsilon** $\varepsilon = 2^{-52} \approx 2.22\times10^{-16}$ is the gap between 1 and the next double. IEEE arithmetic is **correctly rounded**: each of $+, -, \times, \div$ and $\sqrt{\ }$ returns the exact result rounded to the nearest double. That gives the **standard model**
$$\operatorname{fl}(a \circ b) = (a\circ b)(1+\delta),\qquad |\delta| \le u = \varepsilon/2,$$
and every error analysis starts from it. ($u$ is called the unit roundoff.)
- The largest finite double is about $1.8\times10^{308}$, so $e^{710}$ overflows to `inf`. The smallest positive normal double is about $2.2\times10^{-308}$. Below that, **subnormal** numbers lose precision gradually, down to about $4.9\times10^{-324}$, and $e^{-746}$ underflows to 0.
- Doubles are not evenly spaced. The gap near $x$ is about $\varepsilon|x|$, so adding 1 to $10^{16}$ does nothing, and integers above $2^{53}$ can't all be represented.
- `inf - inf`, `0 * inf` and `0/0` give `nan`. Every comparison involving `nan` is false, including `nan == nan`, so a single `nan` can quietly corrupt a whole training run.

Lower precisions trade accuracy for speed. `float32` has $\varepsilon = 2^{-23} \approx 1.2\times10^{-7}$. `bfloat16`, used to train most large models, keeps float32's exponent range but has only 8 significant bits, so $\varepsilon = 2^{-7} \approx 0.008$. Everything in this module gets more urgent as precision drops.

## Conditioning versus stability

Two questions must be kept apart.

1. **Conditioning** is a property of the *problem*. The relative condition number of $f$ at $x$ is $\kappa(x) = |x f'(x)/f(x)|$: the factor by which a relative change in the input is amplified in the output. If $\kappa$ is huge, no algorithm can give an accurate answer from slightly uncertain input.
2. **Stability** is a property of the *algorithm*. A backward-stable algorithm returns the exact answer to a slightly perturbed input. Then the error you see is about $\kappa \times u$, the best you could hope for.

A bad answer has one of two causes: the problem is ill-conditioned, so reformulate the question, or the algorithm is unstable, so change the algorithm. Catastrophic cancellation is the classic case of an unstable algorithm for a well-conditioned problem.

## Catastrophic cancellation

Suppose $\hat a = a(1+\delta_a)$ and $\hat b = b(1+\delta_b)$ each carry a relative error of order $u$. Their difference satisfies
$$\frac{|(\hat a - \hat b) - (a-b)|}{|a-b|} = \frac{|a\delta_a - b\delta_b|}{|a-b|} \le u\,\frac{|a|+|b|}{|a-b|}.$$
The subtraction itself is exact or nearly so. What it does is **expose** the errors already in $\hat a$ and $\hat b$, magnified by $(|a|+|b|)/|a-b|$, which is enormous when $a \approx b$.

:::example $1 - \cos x$ for small $x$
At $x = 10^{-8}$, $\cos x = 1 - 5\times10^{-17} + \ldots$, which rounds to exactly 1.0, so `1 - np.cos(x)` returns 0: a 100% relative error. The identity $1 - \cos x = 2\sin^2(x/2)$ involves no subtraction and gives $5.0\times10^{-17}$ to full precision. The problem was always well-conditioned ($\kappa \approx 2$ near 0). The naive algorithm was unstable.
:::

The cure is almost always algebraic: rewrite the formula so that no two nearly equal computed quantities are subtracted. Libraries provide `np.log1p(x)` $=\log(1+x)$ and `np.expm1(x)` $= e^x - 1$ for exactly this reason. The quadratic formula is another classic: when $b^2 \gg 4ac$, compute the larger-magnitude root as $q = -\tfrac12\big(b + \operatorname{sign}(b)\sqrt{b^2-4ac}\big)$, then get the other root as $c/q$.

:::check Why is `np.log(1 + 1e-17)` wrong, and what does `np.log1p(1e-17)` return?
`1 + 1e-17` rounds to exactly 1.0, because the gap above 1 is $2.2\times10^{-16}$, so the log is 0. `log1p` never forms $1 + x$ and returns $10^{-17}$, correct to full precision, because $\log(1+x) \approx x$ for tiny $x$.
:::

## The log-sum-exp trick

Probabilistic models work with log-probabilities and constantly need
$$\operatorname{LSE}(z) = \log \sum_{i=1}^n e^{z_i}.$$
Computed naively, this overflows if any $z_i \gtrsim 710$ and gives $\log 0 = -\infty$ if every $z_i \lesssim -746$. Let $m = \max_i z_i$. Factoring out $e^m$ gives the exact identity
$$\operatorname{LSE}(z) = m + \log \sum_i e^{z_i - m}.$$
Every exponent is now at most 0, so nothing overflows, and one term equals exactly 1, so the sum lies in $[1, n]$ and its log lies in $[0, \log n]$. That also proves the useful bounds
$$\max_i z_i \le \operatorname{LSE}(z) \le \max_i z_i + \log n,$$
which is why LSE is called a smooth maximum. Entries equal to $-\infty$ (probability zero) contribute $e^{-\infty} = 0$ and are handled automatically, as long as not every entry is $-\infty$.

Classifiers compute their loss through this identity. The **log-softmax** $\log\operatorname{softmax}(z)_i = z_i - \operatorname{LSE}(z)$ is stable, whereas `np.log(softmax(z))` can return $\log 0 = -\infty$ when a probability underflows. That's why PyTorch's `cross_entropy` takes raw logits rather than probabilities.

## Accumulating sums and variances

**Summation.** Adding $n$ numbers left to right gives a computed sum $\hat s$ with
$$|\hat s - s| \le (n-1)\,u \sum_i |x_i| + O(u^2),$$
so the error bound grows linearly with $n$. **Pairwise summation**, which adds in a balanced tree as NumPy does, improves the factor to $O(u\log n)$. **Kahan's compensated summation** keeps a running correction `c` that captures the low-order bits lost by each addition:

```python
s = c = 0.0
for x in xs:
    y = x - c          # subtract the error left over from the previous step
    t = s + y          # the low-order bits of y are lost here...
    c = (t - s) - y    # ...and recovered algebraically here
    s = t
```

Its bound is $2u\sum_i|x_i| + O(nu^2)\sum_i|x_i|$, which is essentially independent of $n$.

**Variance.** The textbook formula $\overline{x^2} - \bar x^2$ subtracts two huge, nearly equal numbers whenever the mean is large compared with the spread. For $x_i = 10^9 + u_i$ with $u_i$ uniform on $[0, 1]$, both terms are about $10^{18}$, their absolute rounding errors are about $10^{2}$, and the true answer is $1/12$. You can even get a *negative* variance. **Welford's algorithm** updates the mean and the sum of squared deviations $M_k = \sum_{i\le k}(x_i - \mu_k)^2$ in one pass:
$$\delta = x_k - \mu_{k-1},\quad \mu_k = \mu_{k-1} + \frac{\delta}{k},\quad M_k = M_{k-1} + \delta\,(x_k - \mu_k).$$
It only ever works with deviations from the current mean, which are small, so nothing cancels. The population variance is $M_n/n$ and the sample variance is $M_n/(n-1)$.

:::check Verify Welford's update for $M_k$ on the data 1, 3.
$k=1$: $\delta = 1$, $\mu_1 = 1$, $M_1 = 0 + 1\cdot(1-1) = 0$. $k = 2$: $\delta = 3 - 1 = 2$, $\mu_2 = 1 + 2/2 = 2$, $M_2 = 0 + 2\cdot(3-2) = 2$. Directly: $(1-2)^2 + (3-2)^2 = 2$. The population variance is $M_2/2 = 1$.
:::

The running statistics in batch normalisation, and the moment estimates in the Adam optimiser, are close relatives of this update. Adam's $\epsilon$ in $m/(\sqrt v + \epsilon)$ is there to avoid dividing by a number that has underflowed or is genuinely tiny.

## Honest code

- **Test against an independent reference**: a slow, obviously correct implementation, an analytic answer, or a well-tested library. Testing against your own earlier output only proves your code is consistent.
- **Use tolerances that reflect the analysis**: compare relative errors with `np.allclose(a, b, rtol, atol)`. Choose `atol` deliberately for values near zero.
- **Seed your randomness** with `np.random.default_rng(seed)`, and report results across several seeds. A result that appears under one seed is an anecdote.
- **Assert invariants**: probabilities sum to 1, losses are finite (`np.isfinite`), shapes are what you think. Fail loudly and early. A `nan` found at step 10 is far cheaper than one found at step 100,000.
