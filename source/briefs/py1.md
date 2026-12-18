## What a program is

A program is a finite description of a process. Python runs it by evaluating **expressions** to **objects** and binding **names** to those objects. Every object has three things: an *identity* (which object it is; `id(x)`), a *type* (which operations it supports; `type(x)`) and a *value*. Names are not boxes that hold values. They are labels attached to objects, and several labels can sit on the same object. This one fact explains most beginner bugs:

```python
a = [1, 2]
b = a          # b is a second label on the SAME list object
b.append(3)
print(a)       # [1, 2, 3]
print(a is b)  # True: same identity
b = b + [4]    # builds a NEW list and moves the label b onto it
print(a)       # still [1, 2, 3]
```

Objects are **mutable** (lists, dicts, sets, NumPy arrays) or **immutable** (ints, floats, strings, tuples). Rebinding a name (`x = x + 1`) never changes an object. Calling a mutating method (`xs.append`, `xs.sort`, `d[k] = v`) does. `==` compares values and `is` compares identities.

### The environment model

When Python evaluates a name, it looks it up in a chain of **frames**. Calling a function creates a new local frame whose parent is the frame where the function was *defined* (not where it was called). Arguments are bound in the new frame to the *same objects* the caller passed. Python therefore passes object references by value: the callee cannot rebind the caller's names, but it can mutate the caller's objects.

```python
def add_one(xs):
    xs.append(1)   # mutates the caller's list
    xs = [99]      # rebinds the local name only

ys = []
add_one(ys)
print(ys)          # [1]
```

:::pitfall Mutable default arguments
A default value is evaluated once, when the `def` statement runs, and is then shared by every call. `def f(x, acc=[])` therefore accumulates across calls. Use `acc=None` and create the list inside the function.
:::

:::check After `t = (1, [2]); t[1].append(3)`, does `t` change? Is that a contradiction, given that tuples are immutable?
`t` becomes `(1, [2, 3])`. There's no contradiction. The tuple is immutable in the sense that it always refers to the same two objects, and that never changes. One of those objects is a list, and the list itself is mutable. Immutability is shallow.
:::

### Numbers are not mathematics

Python integers have arbitrary precision: `2**1000` is exact. Python floats are IEEE 754 double-precision numbers. Each one is $\pm m \times 2^e$ with a 53-bit significand $m$, so only about 16 significant decimal digits survive. `0.1` is stored as the nearest representable binary fraction, which is slightly more than one tenth. The gap between 1 and the next float, **machine epsilon**, is $\varepsilon = 2^{-52} \approx 2.2 \times 10^{-16}$. Every arithmetic operation is exact up to a relative error of at most $\varepsilon/2$. Module 6 builds a full error analysis on top of that one fact. For now the rule is to never test floats for exact equality.

## Algorithms as iteration towards a fixed point

Much of numerical computing, including most of machine learning, consists of iterations
$$x_{k+1} = g(x_k)$$
that we hope converge to a **fixed point** $x^\ast = g(x^\ast)$. Gradient descent is $g(x) = x - \eta \nabla f(x)$. Power iteration, value iteration in reinforcement learning, and expectation–maximisation all have this shape. Two root-finding methods teach the vocabulary for describing how fast such iterations converge.

Write $e_k = |x_k - x^\ast|$. A sequence converges with **order** $p$ and rate $C$ if
$$\lim_{k\to\infty} \frac{e_{k+1}}{e_k^{\,p}} = C.$$
**Linear** convergence ($p = 1$, $0 < C < 1$) adds a fixed number of correct digits per step, about $\log_{10}(1/C)$. **Quadratic** convergence ($p = 2$) doubles the number of correct digits per step.

### Bisection

If $f$ is continuous on $[a, b]$ and $f(a)f(b) < 0$, the intermediate value theorem guarantees a root in between. Evaluate $f$ at the midpoint $m$ and keep whichever half still has a sign change. After $k$ halvings the root lies in an interval of width $(b-a)/2^k$, so reaching width $\delta$ takes
$$k \ge \log_2\!\frac{b-a}{\delta}$$
iterations, whatever $f$ looks like. That is linear convergence with $C = \tfrac12$: one bit of accuracy per step, or about 3.3 steps per decimal digit. Bisection is slow, but it never fails, and it needs only signs, not derivatives.

### Newton's method

Replace $f$ by its tangent line at $x_k$ and jump to where the tangent crosses zero:
$$x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}.$$

**Theorem.** Suppose $f$ is twice continuously differentiable near a root $x^\ast$ with $f'(x^\ast) \ne 0$. If $x_0$ is close enough to $x^\ast$, Newton's method converges and
$$\lim_{k\to\infty}\frac{x_{k+1}-x^\ast}{(x_k - x^\ast)^2} = \frac{f''(x^\ast)}{2f'(x^\ast)}.$$

*Proof.* Taylor's theorem with the Lagrange remainder, expanded about $x_k$ and evaluated at $x^\ast$, gives
$$0 = f(x^\ast) = f(x_k) + f'(x_k)(x^\ast - x_k) + \tfrac12 f''(\xi_k)(x^\ast - x_k)^2$$
for some $\xi_k$ between $x_k$ and $x^\ast$. Divide by $f'(x_k)$, which is nonzero near $x^\ast$ by continuity, and rearrange:
$$x_k - \frac{f(x_k)}{f'(x_k)} - x^\ast = \frac{f''(\xi_k)}{2f'(x_k)}(x_k - x^\ast)^2.$$
The left side is exactly $x_{k+1} - x^\ast$. On a small interval $I$ around $x^\ast$, let $M = \max_I |f''| / (2\min_I |f'|)$. Then $|e_{k+1}| \le M e_k^2$. If $e_0 < 1/M$ and $x_0 \in I$, then $M e_{k+1} \le (M e_k)^2$, so $M e_k \le (M e_0)^{2^k} \to 0$ and the iterates never leave $I$. Since $x_k \to x^\ast$ and $\xi_k$ is squeezed between them, $\xi_k \to x^\ast$ too, and continuity of $f''$ and $f'$ gives the limit. $\blacksquare$

The proof also tells you when Newton fails. If $f'(x^\ast) = 0$ (a double root), the constant blows up and convergence degrades to linear. If $x_0$ is far away, nothing in the argument applies, and the iterates can diverge or cycle. For $f(x) = x^3 - 2x + 2$ from $x_0 = 0$, they cycle between 0 and 1 forever.

:::example Newton for square roots
Take $f(x) = x^2 - a$. Then $f'(x) = 2x$ and the update is
$$x_{k+1} = x_k - \frac{x_k^2 - a}{2x_k} = \frac12\left(x_k + \frac{a}{x_k}\right),$$
the Babylonian rule, known for about 4,000 years. Here $f''/(2f') = 1/(2\sqrt a)$ at the root. For $a = 2$ and $x_0 = 1$, the iterates are $1.5$, $1.41\overline{6}$, $1.414215686\ldots$ and $1.41421356237469\ldots$. The errors are about $8.6 \times 10^{-2}$, $2.5 \times 10^{-3}$, $2.1 \times 10^{-6}$ and $1.6 \times 10^{-12}$. Each error is roughly $0.35$ times the square of the one before it, and $1/(2\sqrt 2) \approx 0.354$, as the theorem predicts.
:::

:::check Newton's method is applied to $f(x) = x^2$, whose root at 0 is a double root. What happens to the error at each step?
The update is $x_{k+1} = x_k - x_k^2/(2x_k) = x_k/2$. The error halves every step, which is linear convergence with $C = \tfrac12$, no faster than bisection. Quadratic convergence needs $f'(x^\ast) \ne 0$.
:::

> The trade-off between a slow method with guarantees and a fast method that needs a good start recurs everywhere: gradient descent versus second-order optimisers, line searches versus pure Newton steps, warm-up schedules in training. Practical solvers often combine them: a safeguarded Newton method keeps a bracketing interval and falls back to bisection whenever a Newton step would leave it.

## Stopping criteria

A loop that runs "until $x_{k+1} = x_k$" may never terminate in floating point, because the last bit can oscillate. Use three safeguards.

1. **Step test:** stop when $|x_{k+1} - x_k| \le \text{tol}\cdot|x_{k+1}|$. The *relative* form behaves the same whether the root is $10^{-8}$ or $10^{8}$. An absolute tolerance of $10^{-12}$ is unreachable at $10^{8}$, where floats are about $10^{-8}$ apart, and meaningless at $10^{-15}$.
2. **Residual test:** stop when $|f(x_k)|$ is small. This is useful, but it can mislead when $f$ is very flat (a small residual far from the root) or very steep.
3. **Iteration cap:** always set `max_iter`, and say so when you hit it, either by raising an error or by returning a flag. Never fail silently.

For a quadratically convergent method, a small step is strong evidence of a small error, because $e_k \approx |x_{k+1} - x_k|$ once you are close. For a linearly convergent method with rate $C$, the error can be as large as $|x_{k+1}-x_k|\cdot C/(1-C)$. When $C$ is close to 1, as in slow gradient descent, a tiny step says almost nothing about how far you are from the answer.

:::check Bisection on $[0, 1]$ must locate a root to within $10^{-6}$. Why is the answer 20 iterations, and how many would Newton need from a good start?
You need $2^{-k} \le 10^{-6}$, so $k \ge 6\log_2 10 \approx 19.93$, which rounds up to 20. Newton doubles the number of correct digits each step, so from an error of $10^{-1}$ it reaches $10^{-6}$ in about 3 steps. The catch is that "a good start" is doing a lot of work in that sentence.
:::
