## Limits, precisely

$\lim_{x\to a} f(x) = L$ means that for every $\varepsilon > 0$ there is a $\delta > 0$ such that $0 < |x - a| < \delta$ implies $|f(x) - L| < \varepsilon$. Read it as a game. An adversary names an output tolerance $\varepsilon$, and you must answer with an input tolerance $\delta$ that keeps $f$ within $\varepsilon$ of $L$. You win if you have an answer for every $\varepsilon$. Every convergence statement in this curriculum has this shape: an optimiser converging, a series summing, an estimator becoming consistent.

:::example Running the game
Claim: $\lim_{x\to 2}x^2 = 4$. Given $\varepsilon$, we need $|x^2 - 4| = |x-2|\,|x+2| < \varepsilon$. If we insist on $\delta \le 1$, then $|x - 2| < 1$ forces $|x + 2| < 5$, so $|x^2 - 4| < 5|x-2|$. Choose $\delta = \min(1, \varepsilon/5)$. This is the standard move: bound the awkward factor on a small neighbourhood first, then control the factor you care about.
:::

$f$ is **continuous** at $a$ if $\lim_{x\to a}f(x) = f(a)$. Sums, products, quotients (where the denominator is nonzero) and compositions of continuous functions are continuous, and each of these rules is a short $\varepsilon$–$\delta$ argument. Two theorems about continuous functions on a closed interval $[a, b]$ carry a lot of weight. The **intermediate value theorem** (which makes bisection work) says that $f$ takes every value between $f(a)$ and $f(b)$. The **extreme value theorem** says that $f$ attains its maximum and minimum. Optimisation on a compact set always has a solution. On an unbounded domain it may not: $e^{-x}$ never reaches its infimum 0.

## The derivative is the best linear approximation

The derivative of $f$ at $x$ is
$$f'(x) = \lim_{h \to 0}\frac{f(x+h) - f(x)}{h}.$$
The *right* way to think about it is as the unique number $c$ in
$$f(x + h) = f(x) + c\,h + o(h),$$
where $o(h)$ means a remainder $r(h)$ with $r(h)/h \to 0$. Near $x$, $f$ looks like the linear map $h \mapsto f'(x)h$ plus something negligible by comparison. This definition carries over word for word to $f:\mathbb R^n \to \mathbb R^m$, where $f'(x)$ becomes an $m\times n$ matrix (module 3). It's the definition that makes the chain rule obvious and backpropagation inevitable.

Differentiability implies continuity, since $f(x+h) - f(x) = f'(x)h + o(h) \to 0$, but not conversely. $|x|$, and therefore $\operatorname{ReLU}(x) = \max(0, x)$, is continuous at 0 with left slope 0 and right slope 1, and no single linear approximation fits both sides. Deep learning frameworks simply pick a **subgradient** there, any slope in $[0, 1]$, usually 0. Since an input lands exactly on 0 with probability zero, the choice almost never matters.

## The chain rule, from linear approximation

Suppose $g(x+h) = g(x) + g'(x)h + o(h)$ and $f(y + k) = f(y) + f'(y)k + o(k)$. Put $y = g(x)$ and $k = g(x+h) - g(x) = g'(x)h + o(h)$. Then
$$f(g(x+h)) = f(g(x)) + f'(g(x))\big(g'(x)h + o(h)\big) + o(k) = f(g(x)) + f'(g(x))g'(x)\,h + o(h),$$
because $k = O(h)$ makes $o(k)$ an $o(h)$ term. Reading off the coefficient:
$$(f\circ g)'(x) = f'(g(x))\,g'(x).$$
Sensitivities multiply along a chain. If $g$ amplifies small changes by 3 and $f$ amplifies them by 2, the composition amplifies them by 6. Backpropagation is this sentence applied to a computational graph, and vanishing or exploding gradients are long products of these factors drifting towards 0 or $\infty$.

:::example Derivatives you will meet constantly
The **sigmoid** $\sigma(x) = 1/(1 + e^{-x})$ has $\sigma'(x) = e^{-x}/(1+e^{-x})^2 = \sigma(x)(1 - \sigma(x))$. Its maximum is $\tfrac14$, at $x = 0$, so a chain of 10 sigmoid layers can shrink gradients by $4^{-10} \approx 10^{-6}$. That's one reason ReLU replaced it in hidden layers. **Softplus** $\log(1 + e^x)$ has derivative $\sigma(x)$, a smooth ReLU. And $\tanh(x) = 2\sigma(2x) - 1$ has $\tanh' = 1 - \tanh^2$.
:::

:::check Use the chain rule to differentiate $\log\sigma(x)$, the log-probability a logistic model assigns to class 1. Why is the result well-behaved?
$\frac{d}{dx}\log\sigma(x) = \sigma'(x)/\sigma(x) = 1 - \sigma(x)$. It lies between 0 and 1 for every $x$: it never explodes, and it vanishes only when the model is already confidently right. That's why logistic regression trained with the log loss doesn't suffer the saturation that squared error on sigmoid outputs does.
:::

## Taylor's theorem

If $f$ has $n+1$ continuous derivatives near $a$, then
$$f(a + h) = \sum_{k=0}^{n}\frac{f^{(k)}(a)}{k!}h^k + R_n(h), \qquad R_n(h) = \frac{f^{(n+1)}(\xi)}{(n+1)!}h^{n+1}$$
for some $\xi$ between $a$ and $a+h$. This is the Lagrange form of the remainder. For $n = 0$ it is just the **mean value theorem**, $f(a+h) - f(a) = f'(\xi)h$. The general case follows by applying Rolle's theorem repeatedly to the difference between $f$ and its Taylor polynomial.

The remainder is what makes Taylor's theorem a tool rather than a slogan. It gives *bounds*. If $|f^{(n+1)}| \le M$ on the interval, then $|R_n(h)| \le M|h|^{n+1}/(n+1)!$.

:::example A certified error bound
Approximate $e^{0.1}$ by $1 + 0.1 + 0.005 = 1.105$. The remainder is $e^{\xi}(0.1)^3/6$ with $\xi \in (0, 0.1)$, so it lies between $1.67\times10^{-4}$ and $1.84\times10^{-4}$. The true value $1.1051709\ldots$ sits inside that window. You learned not just an approximation but a guarantee.
:::

Taylor expansions are how you analyse error (the $O(h^2)$ of a central difference), how you approximate functions ($e^x \approx 1 + x$ and $\log(1+x) \approx x$ for small $x$), and how optimisation methods are derived. Gradient descent minimises a first-order model plus a penalty for moving too far. Newton's method minimises a second-order model. The proof that Newton converges quadratically, in DE 101, was the Lagrange remainder at work.

## Three expansions to know cold

$$e^x = \sum_{k\ge0}\frac{x^k}{k!}, \qquad \log(1 + x) = x - \frac{x^2}{2} + \frac{x^3}{3} - \cdots\ (|x|<1), \qquad \frac{1}{1-x} = \sum_{k\ge 0}x^k\ (|x|<1).$$

Three consequences you will use constantly:

- $\left(1 + \frac{x}{n}\right)^n \to e^x$. Take logs: $n\log(1 + x/n) = n(x/n - x^2/2n^2 + \cdots) \to x$.
- $1 + x \le e^x$ for all real $x$, and equivalently $\log(1+x) \le x$ for $x > -1$. This follows from convexity of $e^x$: a convex function lies above its tangent lines, and $1 + x$ is the tangent at 0. Learning theory uses it constantly, for example $(1-\varepsilon)^n \le e^{-\varepsilon n}$.
- The geometric series behind discounted returns in reinforcement learning: $\sum_{t\ge0}\gamma^t = 1/(1-\gamma)$, so a discount of $\gamma = 0.99$ means an effective horizon of about 100 steps.

:::pitfall Radius of convergence
The series for $\log(1+x)$ converges only for $-1 < x \le 1$. Plugging in $x = 2$ produces nonsense. A Taylor polynomial is a *local* approximation, and how far "local" reaches is set by the nearest singularity, which can be a complex one: $1/(1 + x^2)$ is perfectly smooth on all of $\mathbb R$, yet its series about 0 only converges for $|x| < 1$, because of the poles at $\pm i$.
:::
