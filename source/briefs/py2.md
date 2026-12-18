## Functions are values

In Python a function is an object like any other. You can pass it as an argument, return it from another function, and store it in a list or dict. Functions that take or return functions are **higher-order**, and they are how you build abstraction: one `derivative` operator can differentiate *any* function you hand it, and one `minimize` routine can minimise any loss.

```python
def derivative(f, h=1e-5):
    def df(x):
        return (f(x + h) - f(x - h)) / (2 * h)
    return df

cube_prime = derivative(lambda x: x**3)
cube_prime(2.0)      # 12.000000000...
```

`df` is a **closure**. It remembers `f` and `h` from the frame in which it was created, and that frame stays alive after `derivative` returns because `df` still refers to it. In the environment model from module 1, every call creates a frame whose parent is the frame where the function was *defined*. Names are looked up along that chain: local, then enclosing, then global, then built-in. This rule is called **lexical scoping**.

### Assignment makes a name local

Any assignment to a name anywhere in a function body makes that name local to the whole function. That's why this fails:

```python
def make_counter():
    n = 0
    def inc():
        n += 1          # UnboundLocalError: n is local to inc
        return n
    return inc
```

Declaring `nonlocal n` inside `inc` tells Python to rebind the `n` in the enclosing frame instead. Each call to `make_counter` creates a fresh frame, so two counters never share state. This is the smallest example of an object with private state, built from nothing but closures.

:::pitfall Closures capture variables, not values
```python
fs = [lambda: i for i in range(3)]
[f() for f in fs]      # [2, 2, 2], not [0, 1, 2]
```
All three lambdas look up the same variable `i` when they are *called*, and by then it is 2. Bind the value early with a default argument (`lambda i=i: i`), or build each function in its own call to a factory.
:::

## Why central differences

Numerical derivatives are worth understanding properly, because finite-difference **gradient checks** are how you will test every backpropagation implementation you write.

Assume $f$ is smooth and expand it with Taylor's theorem:
$$f(x \pm h) = f(x) \pm h f'(x) + \frac{h^2}{2}f''(x) \pm \frac{h^3}{6}f'''(x) + O(h^4).$$
The **forward difference** keeps the $+$ expansion only:
$$\frac{f(x+h) - f(x)}{h} = f'(x) + \frac{h}{2}f''(x) + O(h^2),$$
so its truncation error is $O(h)$. The **central difference** subtracts the two expansions, and the even-order terms cancel:
$$\frac{f(x+h)-f(x-h)}{2h} = f'(x) + \frac{h^2}{6}f'''(x) + O(h^4).$$
Its truncation error is $O(h^2)$: halving $h$ cuts the error by a factor of 4, not 2.

### The rounding trade-off

Making $h$ tiny is not free. Each evaluation of $f$ carries a relative rounding error of about $\varepsilon \approx 10^{-16}$, so the numerator carries an absolute error of about $\varepsilon |f(x)|$. Dividing by $2h$ amplifies it. Taking $|f|$ and $|f'''|$ as order 1, the total error of the central difference is roughly
$$E(h) \approx \frac{h^2}{6} + \frac{\varepsilon}{h}.$$
Setting $E'(h) = h/3 - \varepsilon/h^2 = 0$ gives $h^\ast = (3\varepsilon)^{1/3} \approx 7 \times 10^{-6}$, and the best achievable error is about $\varepsilon^{2/3} \approx 10^{-11}$. For the forward difference the same argument gives $h^\ast \approx \sqrt\varepsilon \approx 10^{-8}$ and a best error of about $10^{-8}$. That is why `h=1e-5` is a sensible default for central differences, and why gradient checks compare *relative* errors against thresholds like $10^{-6}$ rather than demanding exact agreement.

:::check You shrink $h$ from $10^{-5}$ to $10^{-10}$ in a central-difference check and the error gets *worse*. Why?
The rounding term $\varepsilon/h$ grows from about $10^{-11}$ to about $10^{-6}$, while the truncation term was already negligible. Below the optimal $h$, every reduction makes things worse.
:::

## Recursion and induction

A recursive function solves a problem by reducing it to smaller instances of itself, plus one or more base cases that need no recursion. Three facts go with every recursive definition.

1. **Correctness is an induction proof with the same shape as the code.** Prove that the base cases are right. Then assume the recursive calls return correct answers (the inductive hypothesis) and show that the combination step produces a correct answer.
2. **Termination needs a measure that strictly decreases** with each call and is bounded below, such as $n$, the length of a list, or the size of an interval.
3. **The cost is a recurrence**, and solving it tells you the running time.

### Naive Fibonacci is exponential

```python
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)
```

Let $C(n)$ be the total number of calls. Then $C(0) = C(1) = 1$ and $C(n) = 1 + C(n-1) + C(n-2)$. Adding 1 to both sides gives $C(n) + 1 = (C(n-1)+1) + (C(n-2)+1)$, so $D(n) = C(n) + 1$ satisfies the Fibonacci recurrence with $D(0) = D(1) = 2$. That means $D(n) = 2F(n+1)$ and
$$C(n) = 2F(n+1) - 1.$$
Since $F(n) \sim \varphi^n/\sqrt5$ with $\varphi = (1+\sqrt5)/2 \approx 1.618$, the number of calls grows exponentially. `fib(40)` makes over 300 million calls to compute a number you could get by adding 40 times.

:::example Where the waste is
Draw the call tree for `fib(5)`. `fib(3)` is computed twice, `fib(2)` three times and `fib(1)` five times. The tree has $C(5) = 2F(6) - 1 = 15$ nodes, but only 6 distinct subproblems. Exponential cost comes from recomputing **overlapping subproblems**.
:::

### Memoisation and dynamic programming

**Memoisation** stores each result the first time it is computed, so every subproblem is solved once. Fibonacci drops to $O(n)$ calls. This is the seed of **dynamic programming**, which you will meet again as edit distance, the Viterbi algorithm for HMMs, value iteration in reinforcement learning and the forward–backward algorithm.

```python
def memoize(f):
    cache = {}
    def g(*args):
        if args not in cache:
            cache[args] = f(*args)
        return cache[args]
    return g

@memoize
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)
```

A **decorator** is just a higher-order function applied with `@` syntax: `@memoize` above `def fib` means `fib = memoize(fib)`. The recursive calls inside `fib` look up the *global* name `fib` at call time, which now refers to the memoised wrapper, so they hit the cache too. The arguments must be hashable to serve as dict keys, which is why `functools.lru_cache` rejects lists. Memoisation trades memory for time, and an unbounded cache on a long-running server is a memory leak.

:::pitfall Recursion depth
CPython limits recursion to about 1,000 frames by default. Memoised `fib(5000)` called cold will crash even though it is linear-time. Either warm the cache bottom-up (`for k in range(n): fib(k)`) or rewrite as a loop, which is what "bottom-up dynamic programming" means.
:::

:::check Prove by strong induction that $F(n) \le 2^n$ for all $n \ge 0$.
Base cases: $F(0) = 0 \le 1$ and $F(1) = 1 \le 2$. Inductive step for $n \ge 2$: $F(n) = F(n-1) + F(n-2) \le 2^{n-1} + 2^{n-2} \le 2^{n-1} + 2^{n-1} = 2^n$. A sharper argument with the same structure gives $F(n) \le \varphi^{n-1}$ for $n \ge 1$.
:::

## Composition as a design principle

`compose(f, g, h)(x) = f(g(h(x)))` looks like a toy, but it is the shape of every deep network: a model is a composition of layers, and backpropagation is the chain rule applied to that composition from the outside in. Writing small, pure functions (same inputs, same outputs, no hidden state) and composing them is also what makes code testable. JAX goes further and *requires* pure functions so it can transform them, computing `grad(f)` or `vmap(f)` the same way `derivative(f)` does here.
