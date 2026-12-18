DE.course({
id:"py",code:"DE 101",zone:1,order:1,title:"Programming for Machine Intelligence",
tagline:"Python as a precise instrument: computation, abstraction, data structures, NumPy and numerical honesty.",
modeled:[["MIT 6.100L Introduction to CS and Programming using Python","https://ocw.mit.edu/courses/6-100l-introduction-to-cs-and-programming-using-python-fall-2022/"],["Berkeley CS 61A Structure and Interpretation of Computer Programs","https://cs61a.org/"]],
texts:[["Allen Downey, Think Python, 3rd ed. (free online)","https://allendowney.github.io/ThinkPython/"],["John DeNero, Composing Programs (free online)","https://www.composingprograms.com/"],["Wes McKinney, Python for Data Analysis, 3rd ed. (free online)","https://wesmckinney.com/book/"]],
prereq:[],
intro:md`This course is not a gentle introduction to syntax. It teaches you to think about programs the way a numerical analyst and a computer scientist do: what an object *is*, what a name refers to, how much work an algorithm does, why a float lies to you, and how to replace a slow loop with one line of linear algebra.

Everything is aimed at what comes later. Higher-order functions return in automatic differentiation. Hash tables are how you count n-grams. Python's data model is how PyTorch's \`nn.Module\` works. Broadcasting is how every neural network layer is written. The log-sum-exp trick sits inside every softmax you will ever train.

**Format.** Six modules, each with a briefing, required readings, a problem set that mixes conceptual questions with proofs, and a Python lab checked by hidden tests that runs in your browser. Install Python 3.12+ locally as well; the labs are a floor, not a ceiling.`,
modules:[
{id:"py1",title:"Computation, objects and convergence",
brief:md`
## What a program is

A program is a finite description of a process. Python runs it by evaluating **expressions** to **objects** and binding **names** to those objects. Every object has three things: an *identity* (which object it is; \`id(x)\`), a *type* (which operations it supports; \`type(x)\`) and a *value*. Names are not boxes that hold values. They are labels attached to objects, and several labels can sit on the same object. This one fact explains most beginner bugs:

\`\`\`python
a = [1, 2]
b = a          # b is a second label on the SAME list object
b.append(3)
print(a)       # [1, 2, 3]
print(a is b)  # True: same identity
b = b + [4]    # builds a NEW list and moves the label b onto it
print(a)       # still [1, 2, 3]
\`\`\`

Objects are **mutable** (lists, dicts, sets, NumPy arrays) or **immutable** (ints, floats, strings, tuples). Rebinding a name (\`x = x + 1\`) never changes an object. Calling a mutating method (\`xs.append\`, \`xs.sort\`, \`d[k] = v\`) does. \`==\` compares values and \`is\` compares identities.

### The environment model

When Python evaluates a name, it looks it up in a chain of **frames**. Calling a function creates a new local frame whose parent is the frame where the function was *defined* (not where it was called). Arguments are bound in the new frame to the *same objects* the caller passed. Python therefore passes object references by value: the callee cannot rebind the caller's names, but it can mutate the caller's objects.

\`\`\`python
def add_one(xs):
    xs.append(1)   # mutates the caller's list
    xs = [99]      # rebinds the local name only

ys = []
add_one(ys)
print(ys)          # [1]
\`\`\`

:::pitfall Mutable default arguments
A default value is evaluated once, when the \`def\` statement runs, and is then shared by every call. \`def f(x, acc=[])\` therefore accumulates across calls. Use \`acc=None\` and create the list inside the function.
:::

:::check After \`t = (1, [2]); t[1].append(3)\`, does \`t\` change? Is that a contradiction, given that tuples are immutable?
\`t\` becomes \`(1, [2, 3])\`. There's no contradiction. The tuple is immutable in the sense that it always refers to the same two objects, and that never changes. One of those objects is a list, and the list itself is mutable. Immutability is shallow.
:::

### Numbers are not mathematics

Python integers have arbitrary precision: \`2**1000\` is exact. Python floats are IEEE 754 double-precision numbers. Each one is $\pm m \times 2^e$ with a 53-bit significand $m$, so only about 16 significant decimal digits survive. \`0.1\` is stored as the nearest representable binary fraction, which is slightly more than one tenth. The gap between 1 and the next float, **machine epsilon**, is $\varepsilon = 2^{-52} \approx 2.2 \times 10^{-16}$. Every arithmetic operation is exact up to a relative error of at most $\varepsilon/2$. Module 6 builds a full error analysis on top of that one fact. For now the rule is to never test floats for exact equality.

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
3. **Iteration cap:** always set \`max_iter\`, and say so when you hit it, either by raising an error or by returning a flag. Never fail silently.

For a quadratically convergent method, a small step is strong evidence of a small error, because $e_k \approx |x_{k+1} - x_k|$ once you are close. For a linearly convergent method with rate $C$, the error can be as large as $|x_{k+1}-x_k|\cdot C/(1-C)$. When $C$ is close to 1, as in slow gradient descent, a tiny step says almost nothing about how far you are from the answer.

:::check Bisection on $[0, 1]$ must locate a root to within $10^{-6}$. Why is the answer 20 iterations, and how many would Newton need from a good start?
You need $2^{-k} \le 10^{-6}$, so $k \ge 6\log_2 10 \approx 19.93$, which rounds up to 20. Newton doubles the number of correct digits each step, so from an error of $10^{-1}$ it reaches $10^{-6}$ in about 3 steps. The catch is that "a good start" is doing a lot of work in that sentence.
:::
`,
read:[
{min:300,t:"Think Python, 3rd ed., chapters 1–7",u:"https://allendowney.github.io/ThinkPython/",req:true,note:"Values, variables, functions, conditionals, iteration. Do the exercises at the end of chapters 5 and 7."},
{min:120,t:"Composing Programs, sections 1.1–1.5",u:"https://www.composingprograms.com/",req:true,note:"The environment model of evaluation: how names are looked up in frames. Section 1.5 covers control."},
{min:450,t:"MIT 6.100L lectures 1–6 (videos and notes)",u:"https://ocw.mit.edu/courses/6-100l-introduction-to-cs-and-programming-using-python-fall-2022/",req:false,note:"Lecture 6 covers bisection search and Newton–Raphson exactly as used here."},
{min:20,t:"Python Language Reference, section 3.1: Objects, values and types",u:"https://docs.python.org/3/reference/datamodel.html",req:false,note:"The authoritative statement of identity, type and value. Short and worth reading twice."}],
ex:[
{t:"mc",q:md`After running \`a = [1, 2]; b = a; b = b + [3]\`, what is \`a\`?`,o:["`[1, 2]`","`[1, 2, 3]`","`[3]`","It raises an error"],a:0,why:md`\`b + [3]\` builds a **new** list and rebinds \`b\` to it; the original object (still labelled \`a\`) is untouched. Contrast with \`b.append(3)\` or \`b += [3]\`, which mutate the shared list in place.`},
{t:"num",q:md`Bisection starts on $[0, 1]$. What is the smallest number of iterations $k$ that guarantees the root is located within an interval of width at most $10^{-6}$?`,a:20,tol:0,why:md`We need $1/2^k \le 10^{-6}$, i.e. $k \ge \log_2 10^6 \approx 19.93$, so $k = 20$.`},
{t:"num",q:md`Apply the Newton square-root iteration $x_{k+1} = \tfrac12(x_k + 2/x_k)$ for $\sqrt 2$, starting from $x_0 = 1$. Give $x_2$ (to at least 4 decimal places).`,a:17/12,tol:1e-4,why:md`$x_1 = \tfrac12(1+2) = 1.5$; $x_2 = \tfrac12(1.5 + 2/1.5) = 17/12 \approx 1.41667$. Already three correct digits of $\sqrt2 = 1.41421\ldots$; $x_3 = 577/408$ has six.`},
{t:"mc",q:md`Why does \`0.1 + 0.2 == 0.3\` evaluate to \`False\` in Python?`,o:["Neither 0.1, 0.2 nor 0.3 is exactly representable in binary floating point, and the rounding errors don't cancel","Python adds floats in single precision","`==` compares object identity for floats","It's a known bug in CPython's float parser"],a:0,why:md`Each literal is rounded to the nearest double. \`0.1 + 0.2\` rounds to \`0.30000000000000004\`, a different double from the one nearest to 0.3. Compare floats with a tolerance, e.g. \`math.isclose\`.`},
{t:"mc",q:md`Bisection's error bound shrinks by a factor of 2 per step, while Newton's error near a simple root behaves like $e_{k+1} \approx C e_k^2$. Starting from an error of $10^{-2}$ with $C = 1$, roughly how many Newton steps reach $10^{-16}$?`,o:["2","3","8","47"],a:1,why:md`$10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$: three steps. Bisection would need about $\log_2(10^{14}) \approx 47$ steps from the same starting error.`},
{t:"proof",q:md`Let $a > 0$ and $x_{k+1} = \tfrac12(x_k + a/x_k)$ with $x_k > 0$. Prove that
$$x_{k+1} - \sqrt a = \frac{(x_k - \sqrt a)^2}{2x_k},$$
and deduce that $x_{k+1} \ge \sqrt a$ for every $k \ge 0$, i.e. after one step the iterates approach $\sqrt a$ from above.`,sol:md`Put everything over $2x_k$:
$$x_{k+1} - \sqrt a = \frac{x_k^2 + a - 2\sqrt a\,x_k}{2x_k} = \frac{(x_k - \sqrt a)^2}{2x_k}.$$
The numerator is a square and $x_k > 0$, so the right side is $\ge 0$; hence $x_{k+1} \ge \sqrt a$. (Positivity is preserved because $x_{k+1}$ is an average of two positive numbers.) The identity also shows quadratic convergence explicitly: the new error is the old error squared, divided by $2x_k \approx 2\sqrt a$.`}
],
lab:{title:"Lab 1: root finding from scratch",pkgs:[],
prompt:md`Implement two root finders.

1. \`sqrt_newton(a, tol=1e-12, max_iter=100)\` returns $\sqrt a$ using the Newton iteration. Raise \`ValueError\` for negative \`a\`, return \`0.0\` for \`a == 0\`, and stop when $|x_{k+1}-x_k| \le \text{tol}\cdot x_{k+1}$. A good start is \`x = max(a, 1.0)\`.
2. \`bisect(f, lo, hi, tol=1e-10)\` returns a tuple \`(root, iterations)\`. Raise \`ValueError\` if \`f(lo)\` and \`f(hi)\` have the same sign. Stop when \`hi - lo <= tol\` and return the midpoint.

Don't import \`math.sqrt\` inside your functions; the tests compare against it.`,
starter:md`def sqrt_newton(a, tol=1e-12, max_iter=100):
    # your code here
    pass


def bisect(f, lo, hi, tol=1e-10):
    # your code here
    pass


print(sqrt_newton(2.0))
`,
tests:md`import math
for a in [2.0, 1e-8, 1e8, 0.25, 12345.678]:
    got = sqrt_newton(a)
    assert got is not None, "sqrt_newton returned None"
    assert math.isclose(got, math.sqrt(a), rel_tol=1e-10), f"sqrt_newton({a}) = {got}, expected {math.sqrt(a)}"
assert sqrt_newton(0) == 0.0, "sqrt_newton(0) should be 0.0"
try:
    sqrt_newton(-1); raise AssertionError("sqrt_newton(-1) should raise ValueError")
except ValueError:
    pass
r, n = bisect(lambda x: x**3 - 2*x - 5, 2, 3)
assert abs(r - 2.0945514815423265) < 1e-9, f"bisect root {r} is off"
assert 30 <= n <= 36, f"expected about 34 iterations, got {n}"
try:
    bisect(lambda x: x*x + 1, -1, 1); raise AssertionError("bisect should raise ValueError when signs match")
except ValueError:
    pass
print("all good")
`,
solution:md`def sqrt_newton(a, tol=1e-12, max_iter=100):
    if a < 0:
        raise ValueError("negative input")
    if a == 0:
        return 0.0
    x = max(a, 1.0)
    for _ in range(max_iter):
        nx = 0.5 * (x + a / x)
        if abs(nx - x) <= tol * nx:
            return nx
        x = nx
    return x


def bisect(f, lo, hi, tol=1e-10):
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        raise ValueError("f(lo) and f(hi) must have opposite signs")
    n = 0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        fm = f(mid)
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
        n += 1
    return (lo + hi) / 2, n
`}},
{id:"py2",title:"Functions, recursion and higher-order abstraction",
brief:md`
## Functions are values

In Python a function is an object like any other. You can pass it as an argument, return it from another function, and store it in a list or dict. Functions that take or return functions are **higher-order**, and they are how you build abstraction: one \`derivative\` operator can differentiate *any* function you hand it, and one \`minimize\` routine can minimise any loss.

\`\`\`python
def derivative(f, h=1e-5):
    def df(x):
        return (f(x + h) - f(x - h)) / (2 * h)
    return df

cube_prime = derivative(lambda x: x**3)
cube_prime(2.0)      # 12.000000000...
\`\`\`

\`df\` is a **closure**. It remembers \`f\` and \`h\` from the frame in which it was created, and that frame stays alive after \`derivative\` returns because \`df\` still refers to it. In the environment model from module 1, every call creates a frame whose parent is the frame where the function was *defined*. Names are looked up along that chain: local, then enclosing, then global, then built-in. This rule is called **lexical scoping**.

### Assignment makes a name local

Any assignment to a name anywhere in a function body makes that name local to the whole function. That's why this fails:

\`\`\`python
def make_counter():
    n = 0
    def inc():
        n += 1          # UnboundLocalError: n is local to inc
        return n
    return inc
\`\`\`

Declaring \`nonlocal n\` inside \`inc\` tells Python to rebind the \`n\` in the enclosing frame instead. Each call to \`make_counter\` creates a fresh frame, so two counters never share state. This is the smallest example of an object with private state, built from nothing but closures.

:::pitfall Closures capture variables, not values
\`\`\`python
fs = [lambda: i for i in range(3)]
[f() for f in fs]      # [2, 2, 2], not [0, 1, 2]
\`\`\`
All three lambdas look up the same variable \`i\` when they are *called*, and by then it is 2. Bind the value early with a default argument (\`lambda i=i: i\`), or build each function in its own call to a factory.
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
Setting $E'(h) = h/3 - \varepsilon/h^2 = 0$ gives $h^\ast = (3\varepsilon)^{1/3} \approx 7 \times 10^{-6}$, and the best achievable error is about $\varepsilon^{2/3} \approx 10^{-11}$. For the forward difference the same argument gives $h^\ast \approx \sqrt\varepsilon \approx 10^{-8}$ and a best error of about $10^{-8}$. That is why \`h=1e-5\` is a sensible default for central differences, and why gradient checks compare *relative* errors against thresholds like $10^{-6}$ rather than demanding exact agreement.

:::check You shrink $h$ from $10^{-5}$ to $10^{-10}$ in a central-difference check and the error gets *worse*. Why?
The rounding term $\varepsilon/h$ grows from about $10^{-11}$ to about $10^{-6}$, while the truncation term was already negligible. Below the optimal $h$, every reduction makes things worse.
:::

## Recursion and induction

A recursive function solves a problem by reducing it to smaller instances of itself, plus one or more base cases that need no recursion. Three facts go with every recursive definition.

1. **Correctness is an induction proof with the same shape as the code.** Prove that the base cases are right. Then assume the recursive calls return correct answers (the inductive hypothesis) and show that the combination step produces a correct answer.
2. **Termination needs a measure that strictly decreases** with each call and is bounded below, such as $n$, the length of a list, or the size of an interval.
3. **The cost is a recurrence**, and solving it tells you the running time.

### Naive Fibonacci is exponential

\`\`\`python
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)
\`\`\`

Let $C(n)$ be the total number of calls. Then $C(0) = C(1) = 1$ and $C(n) = 1 + C(n-1) + C(n-2)$. Adding 1 to both sides gives $C(n) + 1 = (C(n-1)+1) + (C(n-2)+1)$, so $D(n) = C(n) + 1$ satisfies the Fibonacci recurrence with $D(0) = D(1) = 2$. That means $D(n) = 2F(n+1)$ and
$$C(n) = 2F(n+1) - 1.$$
Since $F(n) \sim \varphi^n/\sqrt5$ with $\varphi = (1+\sqrt5)/2 \approx 1.618$, the number of calls grows exponentially. \`fib(40)\` makes over 300 million calls to compute a number you could get by adding 40 times.

:::example Where the waste is
Draw the call tree for \`fib(5)\`. \`fib(3)\` is computed twice, \`fib(2)\` three times and \`fib(1)\` five times. The tree has $C(5) = 2F(6) - 1 = 15$ nodes, but only 6 distinct subproblems. Exponential cost comes from recomputing **overlapping subproblems**.
:::

### Memoisation and dynamic programming

**Memoisation** stores each result the first time it is computed, so every subproblem is solved once. Fibonacci drops to $O(n)$ calls. This is the seed of **dynamic programming**, which you will meet again as edit distance, the Viterbi algorithm for HMMs, value iteration in reinforcement learning and the forward–backward algorithm.

\`\`\`python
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
\`\`\`

A **decorator** is just a higher-order function applied with \`@\` syntax: \`@memoize\` above \`def fib\` means \`fib = memoize(fib)\`. The recursive calls inside \`fib\` look up the *global* name \`fib\` at call time, which now refers to the memoised wrapper, so they hit the cache too. The arguments must be hashable to serve as dict keys, which is why \`functools.lru_cache\` rejects lists. Memoisation trades memory for time, and an unbounded cache on a long-running server is a memory leak.

:::pitfall Recursion depth
CPython limits recursion to about 1,000 frames by default. Memoised \`fib(5000)\` called cold will crash even though it is linear-time. Either warm the cache bottom-up (\`for k in range(n): fib(k)\`) or rewrite as a loop, which is what "bottom-up dynamic programming" means.
:::

:::check Prove by strong induction that $F(n) \le 2^n$ for all $n \ge 0$.
Base cases: $F(0) = 0 \le 1$ and $F(1) = 1 \le 2$. Inductive step for $n \ge 2$: $F(n) = F(n-1) + F(n-2) \le 2^{n-1} + 2^{n-2} \le 2^{n-1} + 2^{n-1} = 2^n$. A sharper argument with the same structure gives $F(n) \le \varphi^{n-1}$ for $n \ge 1$.
:::

## Composition as a design principle

\`compose(f, g, h)(x) = f(g(h(x)))\` looks like a toy, but it is the shape of every deep network: a model is a composition of layers, and backpropagation is the chain rule applied to that composition from the outside in. Writing small, pure functions (same inputs, same outputs, no hidden state) and composing them is also what makes code testable. JAX goes further and *requires* pure functions so it can transform them, computing \`grad(f)\` or \`vmap(f)\` the same way \`derivative(f)\` does here.
`,
read:[
{min:150,t:"Composing Programs, sections 1.6–1.7 (higher-order functions, recursion)",u:"https://www.composingprograms.com/",req:true,note:"The environment diagrams in 1.6 are the clearest explanation of closures in print. Draw them by hand for every example."},
{min:60,t:"Think Python, 3rd ed., chapter 11, and chapters 5–6 again",u:"https://allendowney.github.io/ThinkPython/",req:true,note:"Tuples (for *args) are new. Re-read the recursion sections of chapters 5–6 with the environment model from module 1 in mind."},
{min:180,t:"Abelson and Sussman, Structure and Interpretation of Computer Programs, section 1.3",u:"https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/6515/sicp.zip/index.html",req:false,note:"The original source of 'procedures as general methods': fixed points, Newton's method and derivatives as higher-order procedures, in Scheme."},
{min:20,t:"Python docs: functools (lru_cache, partial, reduce)",u:"https://docs.python.org/3/library/functools.html",req:false}],
ex:[
{t:"mc",q:md`What does this print?
\`\`\`python
def make_counter():
    n = 0
    def inc():
        nonlocal n
        n += 1
        return n
    return inc
c1, c2 = make_counter(), make_counter()
c1(); c1()
print(c1(), c2())
\`\`\``,o:["`3 1`","`3 3`","`1 1`","`UnboundLocalError`"],a:0,why:md`Each call to \`make_counter\` creates a fresh frame with its own \`n\`. \`c1\` has been called three times in total, \`c2\` once. Without \`nonlocal\`, \`n += 1\` would raise \`UnboundLocalError\`.`},
{t:"mc",q:md`What is \`[f() for f in [lambda: i * 10 for i in range(3)]]\`?`,o:["`[20, 20, 20]`","`[0, 10, 20]`","`[0, 0, 0]`","A `NameError`"],a:0,why:md`Closures capture the variable \`i\`, not its value at creation time. After the comprehension finishes, \`i\` is 2 in the comprehension's scope, so every lambda returns 20.`},
{t:"num",q:md`With \`fib(0) = 0\`, \`fib(1) = 1\` and the naive recursion above, how many calls to \`fib\` in total (including the outermost one) does \`fib(10)\` make?`,a:177,tol:0,why:md`$C(0)=C(1)=1$ and $C(n)=1+C(n-1)+C(n-2)$ give 1, 1, 3, 5, 9, 15, 25, 41, 67, 109, 177. In general $C(n) = 2F(n+1) - 1$ where $F$ is Fibonacci; $F(11) = 89$.`},
{t:"mc",q:md`You estimate $f'(x)$ with the central difference using step $h$. Ignoring rounding, halving $h$ reduces the truncation error by roughly a factor of:`,o:["4","2","8","It doesn't change"],a:0,why:md`The leading error term is $\tfrac{h^2}{6}f'''(x)$, which is $O(h^2)$; halving $h$ divides it by 4. The forward difference is $O(h)$ and would only halve.`},
{t:"proof",q:md`Let $F$ be the Fibonacci numbers ($F(0)=0$, $F(1)=1$, $F(n)=F(n-1)+F(n-2)$) and let $C(n)$ be the number of calls made by naive recursive \`fib(n)\`, so $C(0)=C(1)=1$ and $C(n)=1+C(n-1)+C(n-2)$ for $n\ge2$. Prove by strong induction that $C(n) = 2F(n+1) - 1$ for all $n \ge 0$.`,sol:md`**Base cases.** $n=0$: $2F(1)-1 = 1 = C(0)$. $n=1$: $2F(2)-1 = 2\cdot1-1 = 1 = C(1)$.

**Inductive step.** Let $n \ge 2$ and assume the claim for $n-1$ and $n-2$. Then
$$C(n) = 1 + \bigl(2F(n)-1\bigr) + \bigl(2F(n-1)-1\bigr) = 2\bigl(F(n)+F(n-1)\bigr) - 1 = 2F(n+1) - 1.$$
By strong induction the identity holds for all $n$. Since $F(n) \sim \varphi^n/\sqrt5$, the call count is $\Theta(\varphi^n)$, exponential in $n$.`},
{t:"multi",q:md`Which statements about Python decorators and memoisation are true? Select all that apply.`,o:["`@memoize` above `def fib` is equivalent to writing `fib = memoize(fib)` after the definition","A memoised naive `fib(n)` makes $O(n)$ distinct computations","A cache keyed on `args` works for list arguments","Memoisation trades memory for time"],a:[0,1,3],why:md`Lists are unhashable, so they can't be dictionary keys; convert to tuples first. The other three are true: the decorator rebinding is exactly the definition, each \`fib(k)\` for $k \le n$ is computed once, and the cache costs $O(n)$ memory.`}
],
lab:{title:"Lab 2: operators on functions",pkgs:[],
prompt:md`Write three higher-order functions.

1. \`derivative(f, h=1e-5)\` returns a new function computing the central-difference derivative of \`f\`.
2. \`compose(*fs)\` returns a function applying the functions right to left: \`compose(f, g, h)(x) == f(g(h(x)))\`. With no arguments it returns the identity.
3. \`memoize(f)\` returns a memoised version of \`f\` (positional arguments only). Then define a recursive \`fib\` decorated with \`@memoize\`. The tests call \`fib(90)\`, which is hopeless without memoisation.`,
starter:md`def derivative(f, h=1e-5):
    pass


def compose(*fs):
    pass


def memoize(f):
    pass


@memoize
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)
`,
tests:md`import math
d = derivative(math.sin)
assert d is not None and callable(d), "derivative must return a function"
assert abs(d(0.0) - 1.0) < 1e-8, "d/dx sin at 0 should be 1"
assert abs(derivative(lambda x: x**3)(2.0) - 12.0) < 1e-6
dd = derivative(derivative(math.exp, 1e-4), 1e-4)
assert abs(dd(1.0) - math.e) < 1e-4, "second derivative of exp at 1 should be e"
inc = lambda x: x + 1; dbl = lambda x: 2 * x
assert compose(inc, dbl)(5) == 11, "compose(inc, dbl)(5) = inc(dbl(5)) = 11"
assert compose(dbl, inc)(5) == 12
assert compose()(7) == 7, "compose() should be the identity"
assert fib(90) == 2880067194370816120, "fib(90) is wrong"
calls = []
@memoize
def sq(x):
    calls.append(x); return x * x
sq(3); sq(3); sq(4)
assert calls == [3, 4], "memoize must call f once per distinct argument"
print("all good")
`,
solution:md`def derivative(f, h=1e-5):
    def df(x):
        return (f(x + h) - f(x - h)) / (2 * h)
    return df


def compose(*fs):
    def composed(x):
        for f in reversed(fs):
            x = f(x)
        return x
    return composed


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
`}},
{id:"py3",title:"Data structures and the cost of computation",
brief:md`
## Asymptotic notation, properly

We measure an algorithm's cost by how it grows with the input size $n$, ignoring constant factors that depend on the machine. For functions $f, g : \mathbb N \to \mathbb R_{\ge 0}$:

- $f = O(g)$ if there exist $c > 0$ and $n_0$ with $f(n) \le c\,g(n)$ for all $n \ge n_0$ (an upper bound).
- $f = \Omega(g)$ if $g = O(f)$ (a lower bound).
- $f = \Theta(g)$ if both hold (a tight bound).
- $f = o(g)$ if $f(n)/g(n) \to 0$ (strictly smaller growth).

$O$ is only an upper bound: $5n = O(n\log n)$ is true, just not tight. Constants and lower-order terms vanish: $3n^2 + 100n\log n = \Theta(n^2)$.

:::example Proving a bound from the definition
Claim: $3n^2 + 100 n \log_2 n = O(n^2)$. For $n \ge 1$ we have $\log_2 n \le n$, so $100 n\log_2 n \le 100 n^2$, and the whole expression is at most $103 n^2$. Take $c = 103$ and $n_0 = 1$. The constant is ugly, and that's fine: the definition only asks that *some* constant exists. To show it is *not* $O(n)$, suppose $3n^2 \le c\,n$ for all large $n$. Then $n \le c/3$ for all large $n$, which is false.
:::

Useful facts: every polynomial is $o$ of every exponential ($n^{100} = o(1.01^n)$), and every power of $\log n$ is $o$ of every positive power of $n$ ($(\log n)^{10} = o(n^{0.01})$). Logarithms to different bases differ by a constant factor, which is why we write $O(\log n)$ without a base.

:::pitfall Asymptotics hide constants
An $O(n)$ algorithm with constant $10^4$ loses to an $O(n^2)$ algorithm with constant 1 for every $n < 10^4$. That's why real sorting routines switch to insertion sort for small arrays, and why a vectorised $O(n^2)$ NumPy computation often beats a pure-Python $O(n\log n)$ loop at realistic sizes. Asymptotics tell you what happens as $n$ grows. Profiling tells you what happens at your $n$.
:::

## What Python's containers cost

| Operation | \`list\` (dynamic array) | \`dict\` / \`set\` (hash table) |
|---|---|---|
| index / lookup by key | $O(1)$ | $O(1)$ average |
| \`x in c\` | $O(n)$ | $O(1)$ average |
| append / insert key | $O(1)$ amortised | $O(1)$ amortised |
| insert or delete at front | $O(n)$ | n/a |
| sort | $O(n\log n)$ | n/a |

Use \`collections.deque\` when you need $O(1)$ operations at both ends, for example a breadth-first search queue. \`heapq\` gives $O(\log n)$ push and pop-min on a list.

### Amortised analysis of a growing array

A **list** is a contiguous array of references with spare capacity. When it is full, Python allocates a bigger block and copies every element. A single append can therefore cost $\Theta(n)$, yet appending $n$ items costs $\Theta(n)$ in total.

**Aggregate argument.** Suppose capacity starts at 1 and doubles when full. Appending $n$ items triggers copies of size $1, 2, 4, \ldots, 2^{\lfloor\log_2(n-1)\rfloor}$, which sum to less than $2n$. The writes cost $n$, so the total is less than $3n$, and the **amortised cost** per append is below 3, which is $O(1)$.

**Why the growth must be geometric.** If capacity grew by a constant $k$ each time, there would be about $n/k$ resizes copying $k, 2k, 3k, \ldots$ elements, for a total of about $n^2/(2k)$: quadratic. Any growth factor $r > 1$ gives $O(1)$ amortised cost, with total copying about $n/(r-1)$. CPython uses $r \approx 1.125$ to waste less memory, at the price of more frequent copies.

:::check Starting from capacity 1 with doubling, how many element copies does appending 17 items cause?
Resizes happen when appending the 2nd, 3rd, 5th, 9th and 17th items, copying $1 + 2 + 4 + 8 + 16 = 31$ elements. That's under $2 \times 17 = 34$, as the bound promises.
:::

### Hash tables

A **dict** maps each key through a hash function to a slot in an array. If the hash spreads keys uniformly and the table keeps its **load factor** $\alpha = n/m$ (items per slot) below a constant by resizing geometrically, then an unsuccessful lookup probes $O(1/(1-\alpha))$ slots on average under open addressing, which is $O(1)$. The worst case is $O(n)$ when many keys collide, and this has been exploited in denial-of-service attacks, which is why Python randomises string hashing per process.

Keys must be **hashable**: their hash must never change, and equal keys must have equal hashes. That's why mutable lists can't be keys. If you mutated a list after inserting it, its hash would change and the dict could never find it again. Tuples of hashables, strings, numbers and \`frozenset\`s are fine. Since Python 3.7, dicts preserve insertion order.

## Lower bounds: what no algorithm can beat

Upper bounds come from algorithms. Lower bounds come from arguments about *every possible* algorithm.

**Theorem.** Any comparison-based sorting algorithm makes $\Omega(n\log n)$ comparisons in the worst case.

*Proof.* Model the algorithm on inputs of size $n$ as a binary **decision tree**. Each internal node is a comparison $a_i < a_j$, its two children are the two outcomes, and each leaf is the permutation the algorithm outputs. To sort correctly, it must reach a different leaf for each of the $n!$ orderings of distinct inputs, so the tree has at least $n!$ leaves. A binary tree of height $h$ has at most $2^h$ leaves, so $h \ge \log_2 n!$. Finally, $n! \ge (n/2)^{n/2}$, because the largest $n/2$ factors are each at least $n/2$. So $\log_2 n! \ge \tfrac n2 \log_2 \tfrac n2 = \Omega(n\log n)$. $\blacksquare$

Stirling's formula sharpens this to $\log_2 n! = n\log_2 n - n\log_2 e + O(\log n)$. Merge sort and Python's Timsort meet the bound. Counting sort and radix sort beat it only by *not comparing*: they exploit integer keys from a known range.

:::check What does the decision-tree argument say about finding the maximum of $n$ numbers? Is the bound tight?
There are only $n$ possible answers, so the bound is $\log_2 n$, which is weak. A different argument does better: every element except the maximum must lose at least one comparison, and each comparison has one loser, so $n-1$ comparisons are necessary. A linear scan uses exactly $n-1$, so that bound is tight.
:::

## The ML lens: counting is modelling

The simplest language model predicts the next character from the current one. Given a text $x_1 x_2 \ldots x_n$, the **maximum-likelihood estimate** of a bigram model is
$$\hat P(b \mid a) = \frac{\operatorname{count}(ab)}{\sum_{b'} \operatorname{count}(ab')}.$$
Why is counting the MLE? The log-likelihood of the text is $\sum_{a,b}\operatorname{count}(ab)\log P(b\mid a)$. For each context $a$ separately, maximise $\sum_b c_b \log p_b$ subject to $\sum_b p_b = 1$. A Lagrange multiplier gives $c_b/p_b = \lambda$, so $p_b \propto c_b$: normalised counts.

A dict of dicts, or a \`collections.Counter\` per context, builds this table in one $O(n)$ pass. The data structure question here is the same one modern systems face. A dense $V \times V$ array costs $V^2$ memory, which is fine for 100 characters (10,000 cells) and hopeless for a 100,000-token vocabulary ($10^{10}$ cells). A sparse hash map stores only the pairs that actually occur.

The model is judged by **perplexity**, $\exp\!\big(-\tfrac1N\sum_i \log \hat P(x_i \mid x_{i-1})\big)$, which is the effective number of equally likely choices it is torn between at each step. MLE assigns probability zero to unseen pairs, so one unseen bigram in the test text makes perplexity infinite. **Add-$k$ smoothing**, $\hat P(b\mid a) = (\operatorname{count}(ab) + k)/(\operatorname{count}(a\cdot) + kV)$, fixes that, and choosing $k$ on held-out data is your first encounter with tuning a hyperparameter.
`,
read:[
{min:240,t:"Cormen, Leiserson, Rivest and Stein, Introduction to Algorithms (CLRS), 4th ed., ch. 3 (asymptotic notation) and ch. 16 (amortised analysis)",u:"https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/",req:true,note:"Read 3.1–3.2 carefully. In the 3rd edition amortised analysis is chapter 17."},
{min:15,t:"Python Wiki: TimeComplexity",u:"https://wiki.python.org/moin/TimeComplexity",req:true,note:"The reference table for the cost of every operation on list, deque, set and dict."},
{min:90,t:"Think Python, 3rd ed., chapters 9–10 (lists, dictionaries)",u:"https://allendowney.github.io/ThinkPython/",req:false},
{min:150,t:"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, ch. 3: N-gram language models",u:"https://web.stanford.edu/~jurafsky/slp3/",req:false,note:"Where counting becomes language modelling: MLE, smoothing and perplexity. You'll return to this chapter in DE 403."}],
ex:[
{t:"multi",q:md`Which of these functions are $O(n \log n)$? Select all that apply.`,o:[md`$n\log n + 1000n$`,"$n^{1.1}$",md`$\log(n!)$`,"$5n$"],a:[0,2,3],why:md`$n^{1.1}$ eventually exceeds $c\,n\log n$ for any $c$ since $n^{0.1}$ grows faster than $\log n$. $\log(n!) = \Theta(n\log n)$ by Stirling. $5n = O(n\log n)$ because big-O is only an upper bound.`},
{t:"num",q:md`What is the information-theoretic lower bound on the worst-case number of comparisons needed to sort 5 distinct elements, $\lceil \log_2 5! \rceil$?`,a:7,tol:0,why:md`$5! = 120$ and $\log_2 120 \approx 6.91$, so at least 7 comparisons. (Seven is achievable for $n=5$.)`},
{t:"mc",q:md`You need to check membership of 10⁵ query words against a vocabulary of 10⁶ words. Which approach is asymptotically best?`,o:["Put the vocabulary in a `set` and test each query: about $O(10^5)$ expected work","Keep the vocabulary in a `list` and use `in`: about $O(10^{11})$ work","Sort the queries first, then use `in` on the list","Use a `tuple`, which is faster than a list for `in`"],a:0,why:md`Building the set is $O(10^6)$ once; each membership test is $O(1)$ on average. A list scan costs up to $10^6$ per query.`},
{t:"proof",q:md`A dynamic array starts with capacity 1 and **doubles** its capacity whenever an append finds it full, copying all existing elements into the new block. Prove that the total number of element copies performed during $n$ appends is less than $2n$, so append costs $O(1)$ amortised.`,sol:md`Resizes happen when the array holds $1, 2, 4, \dots, 2^k$ elements, where $2^k < n$ is the largest power of two below $n$ (that is, resizes occur on appends number $2, 3, 5, 9, \ldots$). A resize at size $2^j$ copies $2^j$ elements. Total copies:
$$\sum_{j=0}^{k} 2^j = 2^{k+1} - 1 < 2 \cdot 2^k < 2n.$$
Adding the $n$ writes of the new elements themselves, total work is below $3n$, i.e. $O(1)$ per append amortised. (With a growth factor $r > 1$ the same geometric-series argument gives a total of at most $\frac{r}{r-1}n$ copies.)`},
{t:"mc",q:md`A bigram model is estimated from the text \`"abab"\` by maximum likelihood (no smoothing). What is $\hat P(b \mid a)$ and $\hat P(a \mid b)$?`,o:["1 and 1","0.5 and 0.5","1 and 0.5","Undefined for both"],a:0,why:md`The bigrams are \`ab\`, \`ba\`, \`ab\`. Every \`a\` is followed by \`b\` (2/2) and the only \`b\` with a successor is followed by \`a\` (1/1). The final \`b\` has no successor and contributes nothing.`},
{t:"mc",q:md`Why can't a Python \`list\` be used as a dictionary key?`,o:["Lists are mutable, so their hash could change after insertion and the key would be lost; Python makes them unhashable","Lists are too slow to compare","Dictionary keys must be strings or ints","Lists are hashable but compared by identity"],a:0,why:md`A hash table stores a key in the slot chosen by its hash. If the key mutated, its hash would change and lookup would search the wrong slot. Use a \`tuple\` instead.`}
],
lab:{title:"Lab 3: a bigram language model",pkgs:[],
prompt:md`Build a character-bigram model with plain dictionaries.

1. \`bigram_counts(text)\` returns a dict mapping each character \`a\` to a dict mapping each character \`b\` to the number of times \`b\` immediately follows \`a\` in \`text\`.
2. \`prob(counts, a, b)\` returns the maximum-likelihood $\hat P(b \mid a)$, or \`0.0\` if \`a\` was never followed by anything.
3. \`most_likely_next(counts, a)\` returns the most frequent successor of \`a\` (break ties by the alphabetically smallest character), or \`None\`.
4. \`avg_log_prob(counts, text)\` returns the average natural-log probability per bigram of \`text\` under the model. Return \`float("-inf")\` if any bigram has probability zero.`,
starter:md`import math

def bigram_counts(text):
    pass

def prob(counts, a, b):
    pass

def most_likely_next(counts, a):
    pass

def avg_log_prob(counts, text):
    pass
`,
tests:md`import math
c = bigram_counts("abracadabra")
assert c is not None, "bigram_counts returned None"
assert c["a"] == {"b": 2, "c": 1, "d": 1}, f"counts after 'a' are wrong: {c.get('a')}"
assert c["r"] == {"a": 2}
assert abs(prob(c, "a", "b") - 0.5) < 1e-12
assert prob(c, "z", "a") == 0.0
assert most_likely_next(c, "a") == "b"
assert most_likely_next(bigram_counts("xaxbx"), "x") == "a", "ties break alphabetically"
assert most_likely_next(c, "q") is None
lp = avg_log_prob(c, "abra")
assert abs(lp - (math.log(0.5) + 0 + 0) / 3) < 1e-12, f"avg_log_prob('abra') = {lp}"
assert avg_log_prob(c, "aa") == float("-inf")
print("all good")
`,
solution:md`import math

def bigram_counts(text):
    counts = {}
    for a, b in zip(text, text[1:]):
        row = counts.setdefault(a, {})
        row[b] = row.get(b, 0) + 1
    return counts

def prob(counts, a, b):
    row = counts.get(a)
    if not row:
        return 0.0
    return row.get(b, 0) / sum(row.values())

def most_likely_next(counts, a):
    row = counts.get(a)
    if not row:
        return None
    return min(row, key=lambda b: (-row[b], b))

def avg_log_prob(counts, text):
    pairs = list(zip(text, text[1:]))
    total = 0.0
    for a, b in pairs:
        p = prob(counts, a, b)
        if p == 0:
            return float("-inf")
        total += math.log(p)
    return total / len(pairs)
`}},
{id:"py4",title:"Objects, protocols and the Python data model",
brief:md`
## Classes are namespaces with behaviour

A class bundles state (attributes) with operations (methods). Underneath, it is a namespace: a dict of names stored on the class object. When you write \`obj.attr\`, Python looks in the instance's own \`__dict__\` first, then in its class, then in the base classes in **method resolution order** (\`type(obj).__mro__\`). A method is a function stored on the class. Accessing it through an instance produces a **bound method** that inserts the instance as the first argument, so \`v.norm()\` is \`Vector.norm(v)\`.

\`\`\`python
class Counter:
    total = 0                 # class attribute, shared by every instance
    def __init__(self):
        self.n = 0            # instance attribute
    def inc(self):
        self.n += 1
        Counter.total += 1
\`\`\`

:::pitfall Mutable class attributes
\`items = []\` at class level is shared by every instance, exactly like a mutable default argument. Initialise per-instance state in \`__init__\`.
:::

## The data model: plugging into the language

The power of Python's object system comes from the **data model**: special "dunder" methods that let your objects take part in the language's own syntax.

| You write | Python calls |
|---|---|
| \`a + b\` | \`a.__add__(b)\`, then \`b.__radd__(a)\` if the first returns \`NotImplemented\` |
| \`len(x)\`, \`x[i]\` | \`x.__len__()\`, \`x.__getitem__(i)\` |
| \`for v in x\` | \`iter(x)\`, i.e. \`x.__iter__()\`, then \`next\` until \`StopIteration\` |
| \`a == b\` | \`a.__eq__(b)\` |
| \`f(x)\` on an instance \`f\` | \`type(f).__call__(f, x)\` |
| \`repr(x)\` | \`x.__repr__()\` |
| \`with x:\` | \`x.__enter__()\`, then \`x.__exit__(...)\` even if an exception is raised |

This is **protocol-based** (duck-typed) design: anything with \`__len__\` and \`__getitem__\` can be used as a sequence, whatever its class. PyTorch is built on it. A \`Dataset\` is any object with \`__len__\` and \`__getitem__\`. An \`nn.Module\` can be called like a function because it defines \`__call__\`, which runs registered hooks and then your \`forward\`. \`torch.no_grad()\` is a context manager whose \`__exit__\` restores gradient tracking even if your code raises an exception.

## How binary operators are dispatched

For \`a + b\`, Python runs this algorithm.

1. If \`type(b)\` is a *subclass* of \`type(a)\` and overrides \`__radd__\`, try \`b.__radd__(a)\` first. This lets a more specific type take control.
2. Otherwise call \`a.__add__(b)\`. If it returns anything other than \`NotImplemented\`, that's the result.
3. Otherwise call \`b.__radd__(a)\`. If that also returns \`NotImplemented\`, raise \`TypeError\`.

So \`2 * v\` first asks \`int.__mul__(2, v)\`, which doesn't know your class and returns \`NotImplemented\`, then asks \`v.__rmul__(2)\`. The rule for your own operators follows: **return** \`NotImplemented\` (don't raise) when given an operand you can't handle, so the other side gets its turn. \`NotImplemented\` is a special singleton, unrelated to the \`NotImplementedError\` exception.

:::example A numeric type that composes
\`\`\`python
class Vec:
    def __init__(self, *xs): self.xs = tuple(float(x) for x in xs)
    def __mul__(self, k):
        if not isinstance(k, (int, float)): return NotImplemented
        return Vec(*(k * x for x in self.xs))
    __rmul__ = __mul__          # scalar multiplication is commutative
    def __repr__(self): return f"Vec{self.xs}"

2 * Vec(1, 2)      # int.__mul__ gives NotImplemented, then Vec.__rmul__: Vec(2.0, 4.0)
Vec(1, 2) * "a"    # both sides return NotImplemented, so TypeError
\`\`\`
:::

## Equality and hashing: a contract

Dictionaries and sets rely on one invariant: **if \`a == b\` then \`hash(a) == hash(b)\`**. If equal objects hashed differently, a set could hold two "equal" elements, and a dict lookup could miss a key that is present. Python enforces part of this. If a class defines \`__eq__\` without \`__hash__\`, its \`__hash__\` is set to \`None\` and its instances become unhashable. Without \`__eq__\`, the default is identity: equal means "same object", and the hash comes from the identity.

Define \`__hash__\` only for objects that are logically **immutable**, and build it from the same fields \`__eq__\` compares, for example \`hash(self.xs)\`. If a hashed field could change while the object sits in a set, the object would be filed under the wrong slot and become unreachable. \`@dataclass(frozen=True)\` generates a consistent \`__eq__\` and \`__hash__\` for you.

:::check A class defines \`__eq__\` comparing a \`name\` field, and \`__hash__\` returning \`id(self)\`. What goes wrong?
Two distinct objects with the same name compare equal but almost certainly hash differently, which breaks the contract. A set can end up holding both of them, and \`Thing("x") in s\` will usually be \`False\` even when an equal object is already in \`s\`.
:::

## Iterators and generators

An **iterable** is anything \`iter()\` accepts. An **iterator** is an object with \`__next__\` (and an \`__iter__\` that returns itself). It produces values one at a time, remembers where it is, and is exhausted after one pass. A list is iterable but not an iterator, so you can loop over it twice. A file object is an iterator, so you can't.

A **generator function** (one containing \`yield\`) returns an iterator whose body runs lazily. It executes up to the next \`yield\`, hands out that value, and freezes its local state until \`next\` is called again:

\`\`\`python
def batches(xs, size):
    for i in range(0, len(xs), size):
        yield xs[i:i + size]

def shuffled_epochs(xs, rng):
    while True:                       # an infinite stream is fine when it's lazy
        yield from rng.permutation(xs)
\`\`\`

A generator uses $O(1)$ memory however many items it will eventually produce. That's how data loaders stream datasets larger than RAM, and how \`range(10**12)\` costs nothing. A generator expression \`(f(x) for x in xs)\` is the lazy counterpart of a list comprehension.

:::pitfall Exhaustion
\`g = (x for x in data)\`, then \`sum(g)\`, then \`max(g)\` raises \`ValueError\`, because \`g\` is already empty. If you need two passes, either materialise the values with \`list(...)\` or write a class whose \`__iter__\` returns a *fresh* generator each time. That's what a \`Dataset\` plus \`DataLoader\` does every epoch.
:::

:::check What does \`zip(*[iter(range(6))] * 2)\` produce, and why?
\`[(0, 1), (2, 3), (4, 5)]\`. The list contains the *same* iterator twice, so \`zip\` pulls alternately from one stream. Aliasing and laziness together give you a pairing idiom.
:::

## Designing types for machine learning

Good numeric types are small, immutable where possible, and honest about errors: raise \`ValueError\` on shape mismatches instead of silently truncating, as \`zip\` would. Supply a \`__repr__\` that lets you see what you have in a debugger. When you build a scalar autograd engine in the deep learning course, every arithmetic operator on a \`Value\` object will be defined exactly this way, and each one will also record a closure describing how to send gradients back to its inputs. Operator overloading plus closures is the whole mechanism behind \`loss.backward()\`.
`,
read:[
{min:60,t:"Python Language Reference, ch. 3: Data model, sections 3.3.1 (basic customisation) and 3.3.8 (emulating numeric types)",u:"https://docs.python.org/3/reference/datamodel.html",req:true,note:"The primary source. Read the rules for reflected operands and `NotImplemented` closely."},
{min:75,t:"Python Tutorial, ch. 9: Classes (including 9.8 iterators and 9.9 generators)",u:"https://docs.python.org/3/tutorial/classes.html",req:true},
{min:300,t:"Luciano Ramalho, Fluent Python, 2nd ed. (O'Reilly, 2022), chapters 1, 11 and 16",u:"https://www.oreilly.com/library/view/fluent-python-2nd/9781492056348/",req:false,note:"The best book on idiomatic Python. Ch. 1 is the data model; ch. 16 is operator overloading. Paid."},
{min:15,t:"PyTorch source: torch.utils.data.Dataset",u:"https://pytorch.org/docs/stable/data.html",req:false,note:"See how little a Dataset actually requires."}],
ex:[
{t:"mc",q:md`A class defines \`__eq__\` but not \`__hash__\`. What happens when you put an instance in a \`set\`?`,o:["`TypeError: unhashable type`","It works, hashing by identity","It works, hashing by `__eq__`","The set silently drops it"],a:0,why:md`Defining \`__eq__\` alone sets \`__hash__ = None\`, so instances are unhashable. This prevents the broken state where equal objects hash differently.`},
{t:"mc",q:md`\`v\` is an instance of your \`Vector\` class, which defines \`__mul__\` but not \`__rmul__\`. What does \`3 * v\` do?`,o:["Raises `TypeError`, because `int.__mul__` returns `NotImplemented` and no `Vector.__rmul__` exists","Calls `v.__mul__(3)` automatically","Repeats `v` three times like a list","Returns `NotImplemented`"],a:0,why:md`Python tries \`(3).__mul__(v)\`, gets \`NotImplemented\`, then looks for \`v.__rmul__\`. Finding none, it raises \`TypeError\`. Operators are not assumed to commute.`},
{t:"num",q:md`What does \`sum(x * x for x in range(10) if x % 3 == 0)\` evaluate to?`,a:126,tol:0,why:md`The values are 0, 3, 6, 9, whose squares are 0 + 9 + 36 + 81 = 126.`},
{t:"mc",q:md`Which statement about \`g = (x * x for x in range(10**12))\` is true?`,o:["It returns immediately and uses constant memory; values are computed only when requested","It computes all 10¹² squares before returning","It raises `MemoryError`","It is identical to a list comprehension"],a:0,why:md`A generator expression is lazy. Nothing is computed until you iterate over it.`},
{t:"multi",q:md`Which minimal sets of methods let PyTorch's \`DataLoader\` treat your object as a map-style dataset? Select all that apply.`,o:["`__len__` and `__getitem__`","`__iter__` only, for an iterable-style dataset","`__call__` only","`__add__` and `__len__`"],a:[0,1],why:md`Map-style datasets implement \`__len__\` and \`__getitem__\`; iterable-style datasets (\`IterableDataset\`) implement \`__iter__\`. Neither needs \`__call__\` or \`__add__\`.`}
],
lab:{title:"Lab 4: a Vector type that behaves like a number",pkgs:[],
prompt:md`Implement \`class Vector\` so that it plugs into Python's syntax:

- \`Vector(1, 2, 3)\` stores the components (as floats is fine).
- \`len(v)\`, \`v[i]\`, iteration (\`list(v)\`).
- \`v + w\`, \`v - w\` (raise \`ValueError\` if lengths differ).
- \`v * 2\` **and** \`2 * v\` (scalar multiplication), plus \`v @ w\` for the dot product.
- \`abs(v)\` returns the Euclidean norm.
- \`v == w\` compares components; make \`Vector\` hashable consistently with \`==\`.
- \`repr(v)\` gives \`Vector(1.0, 2.0, 3.0)\`.`,
starter:md`import math

class Vector:
    def __init__(self, *xs):
        self.xs = tuple(float(x) for x in xs)

    # add your methods here
`,
tests:md`import math
v, w = Vector(1, 2, 3), Vector(4, 5, 6)
assert len(v) == 3 and v[1] == 2.0 and list(w) == [4.0, 5.0, 6.0]
assert v + w == Vector(5, 7, 9), "addition"
assert w - v == Vector(3, 3, 3), "subtraction"
assert v * 2 == Vector(2, 4, 6) and 2 * v == Vector(2, 4, 6), "scalar multiplication both ways"
assert v @ w == 32.0, "dot product"
assert abs(abs(Vector(3, 4)) - 5.0) < 1e-12, "norm"
assert repr(v) == "Vector(1.0, 2.0, 3.0)", f"repr is {repr(v)}"
assert len({Vector(1, 2), Vector(1, 2), Vector(2, 1)}) == 2, "hash must agree with =="
try:
    v + Vector(1, 2); raise AssertionError("adding vectors of different lengths should raise ValueError")
except ValueError:
    pass
assert (v == "not a vector") is False
print("all good")
`,
solution:md`import math

class Vector:
    def __init__(self, *xs):
        self.xs = tuple(float(x) for x in xs)
    def __len__(self):
        return len(self.xs)
    def __getitem__(self, i):
        return self.xs[i]
    def __iter__(self):
        return iter(self.xs)
    def _check(self, other):
        if not isinstance(other, Vector):
            return False
        if len(other) != len(self):
            raise ValueError("length mismatch")
        return True
    def __add__(self, other):
        if not self._check(other):
            return NotImplemented
        return Vector(*(a + b for a, b in zip(self, other)))
    def __sub__(self, other):
        if not self._check(other):
            return NotImplemented
        return Vector(*(a - b for a, b in zip(self, other)))
    def __mul__(self, k):
        if not isinstance(k, (int, float)):
            return NotImplemented
        return Vector(*(k * a for a in self))
    __rmul__ = __mul__
    def __matmul__(self, other):
        if not self._check(other):
            return NotImplemented
        return sum(a * b for a, b in zip(self, other))
    def __abs__(self):
        return math.sqrt(self @ self)
    def __eq__(self, other):
        return isinstance(other, Vector) and self.xs == other.xs
    def __hash__(self):
        return hash(self.xs)
    def __repr__(self):
        return "Vector(" + ", ".join(repr(a) for a in self.xs) + ")"
`}},
{id:"py5",title:"NumPy and vectorised thinking",
brief:md`
## The ndarray

A NumPy array is a block of memory plus metadata: a **dtype** (for example \`float64\`, 8 bytes per element), a **shape** (for example \`(100, 20)\`) and **strides**, the number of bytes to jump to move one step along each axis. A C-ordered \`float64\` array of shape \`(100, 20)\` has strides \`(160, 8)\`: the next column is 8 bytes away and the next row is 160. Because the layout is uniform, operations run as tight compiled loops, often with SIMD instructions and no per-element interpreter overhead. A vectorised expression is commonly 50 to 500 times faster than the equivalent Python loop, because a Python loop pays for type dispatch, boxing and reference counting on every element.

### Views and copies

Basic slicing returns a **view**: a new array object that shares memory with the original, using a different offset and strides. \`X[:, 0] = 0\` writes into \`X\`. \`X[::2]\` doubles the row stride. \`X.T\` swaps the strides, so nothing is moved. \`reshape\` returns a view whenever the existing strides allow it. **Fancy indexing**, with integer arrays or boolean masks, always returns a copy, because the selected elements generally can't be described by strides.

\`\`\`python
X = np.arange(12.).reshape(3, 4)
r = X[1]          # view: r[:] = 0 zeroes row 1 of X
c = X[[0, 2]]     # copy: changing c leaves X alone
np.shares_memory(X, r), np.shares_memory(X, c)   # (True, False)
\`\`\`

:::pitfall In-place updates through views
\`w = params[:5]; w -= lr * g\` updates \`params\`, but \`w = w - lr * g\` creates a new array and leaves \`params\` untouched. Bugs like this silently freeze half a model. When aliasing matters, check it with \`np.shares_memory\`.
:::

## Broadcasting

Elementwise operations on arrays of different shapes follow one rule. Align the shapes **from the right**. Two dimensions are compatible if they are equal or one of them is 1. Missing leading dimensions count as 1. Size-1 dimensions are virtually stretched, using stride 0, without copying.

\`\`\`text
(5, 1, 3)
   (4, 3)
---------
(5, 4, 3)    compatible

   (3, 4)
     (3,)
---------
   error: 4 vs 3
\`\`\`

Two operations come up constantly. Centring the features, \`X - X.mean(axis=0)\`, broadcasts a \`(d,)\` vector across an \`(n, d)\` matrix. Scaling each *row* needs a column, so write \`X / X.sum(axis=1, keepdims=True)\` or \`X / s[:, None]\`, which has shape \`(n, 1)\`. Reductions take an \`axis\` argument naming the axis to *collapse*: on shape \`(n, d)\`, \`axis=0\` gives \`(d,)\`, and \`keepdims=True\` gives \`(1, d)\` so the result broadcasts back against \`X\`.

:::pitfall Silent outer products
If \`y\` has shape \`(n,)\` and \`p\` has shape \`(n, 1)\`, then \`y - p\` has shape \`(n, n)\`. Nothing raises an error, and a mean-squared error computed from it is meaningless. Assert shapes at function boundaries: \`assert p.shape == y.shape\`.
:::

:::check \`A\` has shape \`(8, 1, 6, 1)\` and \`B\` has shape \`(7, 1, 5)\`. What is the shape of \`A * B\`?
Right-align: \`(8, 1, 6, 1)\` against \`(1, 7, 1, 5)\`. Every pair is equal or contains a 1, so the result is \`(8, 7, 6, 5)\`.
:::

## Thinking in matrices

The canonical exercise is to compute the pairwise squared Euclidean distances between the rows of $X \in \mathbb R^{n\times d}$ and $Y \in \mathbb R^{m\times d}$ without loops. Expand the square:
$$\|x_i - y_j\|^2 = (x_i - y_j)^\top(x_i - y_j) = \|x_i\|^2 + \|y_j\|^2 - 2\,x_i^\top y_j.$$
The whole $n \times m$ matrix is therefore
$$D = s_X \mathbf 1_m^\top + \mathbf 1_n s_Y^\top - 2XY^\top,\qquad s_X = (\|x_i\|^2)_i,\ s_Y = (\|y_j\|^2)_j,$$
which in NumPy is \`sx[:, None] + sy[None, :] - 2 * X @ Y.T\`. That is one matrix multiply and two broadcasts.

Compare the costs. The broadcast version \`((X[:, None, :] - Y[None, :, :])**2).sum(-1)\` is also loop-free, but it materialises an $n \times m \times d$ temporary: for $n = m = 10^4$ and $d = 512$, that is 400 GB. The expansion uses $O(nm)$ memory, and its $O(nmd)$ work runs inside a highly optimised matrix multiply. One caution: cancellation can leave tiny negative entries where the true distance is 0, so clip at zero before taking square roots. Nearest-neighbour search, k-means, RBF kernels and attention scores all have this structure.

:::example Counting the work in a matrix product
For $A \in \mathbb R^{n \times k}$ and $B \in \mathbb R^{k\times m}$, each of the $nm$ entries of $AB$ is a dot product of length $k$, so the textbook algorithm does $nmk$ multiplications and roughly $2nmk$ floating-point operations. A transformer layer with model width 4,096 applied to 2,048 tokens multiplies a $2048 \times 4096$ matrix by a $4096 \times 4096$ weight: about $6.9 \times 10^{10}$ FLOPs for one projection. That's why every performance question in deep learning comes back to matrix multiplication.
:::

### einsum

\`np.einsum\` names the axes explicitly. \`"ij,jk->ik"\` is a matrix product, \`"bij,bjk->bik"\` is a batched matrix product, \`"ii->"\` is the trace, \`"ij->ji"\` is a transpose, and \`"bhqd,bhkd->bhqk"\` computes attention scores for every batch and head. The rule is that any index appearing in the inputs but not in the output is summed over. Writing a computation as an einsum string first, then checking it against a slow loop, is a reliable way to get tensor code right.

## A stable softmax

Softmax maps scores $z \in \mathbb R^k$ to a probability vector:
$$\operatorname{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}.$$
It is invariant to adding a constant to every score: multiply the numerator and denominator by $e^{-c}$. Computed naively, \`np.exp(1000.0)\` overflows to \`inf\` and the result becomes \`nan\`. Subtracting $\max_j z_j$ first makes the largest exponent $e^0 = 1$, so nothing overflows and the denominator is at least 1. Along an axis: \`Z - Z.max(axis=-1, keepdims=True)\`. Module 6 proves why this is accurate and extends it to log-probabilities.

:::check Why does \`keepdims=True\` matter in the stable softmax?
\`Z.max(axis=-1)\` on shape \`(n, k)\` returns shape \`(n,)\`. Subtracting it from \`(n, k)\` right-aligns \`n\` against \`k\`, which either raises an error or, when $n = k$, silently subtracts the wrong maxima column-wise. \`keepdims=True\` gives \`(n, 1)\`, which broadcasts across each row as intended.
:::

## Randomness, done properly

Use a \`Generator\` object: \`rng = np.random.default_rng(seed)\`, then \`rng.normal(size=(n, d))\` and \`rng.permutation(n)\`. Pass \`rng\` into functions rather than relying on global state, so experiments are reproducible and independent streams don't interfere. Every lab in this curriculum follows this convention.
`,
read:[
{min:90,t:"NumPy user guide: the absolute basics, and Broadcasting",u:"https://numpy.org/doc/stable/user/basics.broadcasting.html",req:true,note:"Read the broadcasting page twice and work every example by hand before running it."},
{min:240,t:"Wes McKinney, Python for Data Analysis, 3rd ed., ch. 4 and Appendix A (advanced NumPy)",u:"https://wesmckinney.com/book/",req:true,note:"Appendix A covers strides, views and broadcasting internals."},
{min:180,t:"Nicolas Rougier, From Python to NumPy (free book), ch. 2–4",u:"https://www.labri.fr/perso/nrougier/from-python-to-numpy/",req:false,note:"Vectorisation as a way of thinking, with many worked conversions from loops."},
{min:45,t:"Harris et al., Array programming with NumPy, Nature 585 (2020)",u:"https://www.nature.com/articles/s41586-020-2649-2",req:false,note:"The design paper behind the library."}],
ex:[
{t:"mc",q:md`What is the shape of \`A + B\` where \`A.shape == (5, 1, 3)\` and \`B.shape == (4, 3)\`?`,o:["`(5, 4, 3)`","`(5, 1, 3)`","`(20, 3)`","It raises a broadcasting error"],a:0,why:md`Right-align: \`(5,1,3)\` with \`(1,4,3)\`. Each axis is equal or 1, so the result takes the maximum along each axis.`},
{t:"mc",q:md`Which pair of shapes **cannot** be broadcast together?`,o:["`(3, 4)` and `(3,)`","`(3, 4)` and `(4,)`","`(3, 1)` and `(1, 4)`","`(2, 3, 4)` and `(3, 1)`"],a:0,why:md`Right-aligned, \`(3,)\` lines up with the axis of length 4: 4 vs 3 is incompatible. To subtract a per-row vector of length 3, reshape it to \`(3, 1)\`.`},
{t:"mc",q:md`\`X\` has shape \`(100, 20)\`. What is the shape of \`X.mean(axis=0, keepdims=True)\`?`,o:["`(1, 20)`","`(20,)`","`(100, 1)`","`(100,)`"],a:0,why:md`\`axis=0\` collapses the 100 rows; \`keepdims=True\` leaves that axis with length 1, so the result broadcasts against \`X\`.`},
{t:"mc",q:md`After \`X = np.zeros((3, 3)); r = X[0]; r[:] = 7\`, what is \`X[0, 0]\`?`,o:["7.0","0.0","It raises an error because slices are read-only","It depends on the dtype"],a:0,why:md`Basic slicing returns a view onto the same memory. Writing through the view writes into \`X\`. Use \`X[0].copy()\` for independent data.`},
{t:"num",q:md`\`A\` has shape \`(3, 4)\` and \`B\` has shape \`(4, 5)\`. How many **scalar multiplications** does computing \`A @ B\` with the textbook algorithm perform?`,a:60,tol:0,why:md`Each of the $3\times5 = 15$ outputs is a dot product of length 4: $15 \times 4 = 60$ multiplications. In general an $(n\times k)(k\times m)$ product costs $nkm$ multiply-adds.`},
{t:"proof",q:md`Show that for row vectors $x, y \in \mathbb R^d$, $\|x-y\|^2 = \|x\|^2 + \|y\|^2 - 2x^\top y$. Then write the $(n \times m)$ matrix $D$ with $D_{ij} = \|x_i - y_j\|^2$ in terms of $X \in \mathbb R^{n \times d}$, $Y \in \mathbb R^{m \times d}$, the vector $a$ of squared row norms of $X$ and the vector $b$ of squared row norms of $Y$, using only matrix products and broadcasting.`,sol:md`By bilinearity and symmetry of the inner product,
$$\|x-y\|^2 = (x-y)^\top(x-y) = x^\top x - 2x^\top y + y^\top y.$$
Let $a_i = \|x_i\|^2$ and $b_j = \|y_j\|^2$. Then
$$D = a\,\mathbf 1_m^\top + \mathbf 1_n\, b^\top - 2XY^\top,$$
which in NumPy is \`a[:, None] + b[None, :] - 2 * X @ Y.T\`. The cost is dominated by the $O(nmd)$ matrix product, which runs in optimised BLAS.`}
],
lab:{title:"Lab 5: loops are banned",pkgs:["numpy"],
prompt:md`Implement these with NumPy and **no Python loops** (no \`for\`, \`while\` or comprehensions inside the functions):

1. \`pairwise_sq_dists(X, Y)\`: the $(n \times m)$ matrix of squared Euclidean distances between rows. Clip tiny negatives to 0.
2. \`softmax(Z, axis=-1)\`: numerically stable softmax along \`axis\`.
3. \`one_hot(y, k)\`: integer labels of shape \`(n,)\` to a \`(n, k)\` float matrix.
4. \`standardize(X)\`: subtract each column's mean and divide by its standard deviation (population std, \`ddof=0\`). Leave constant columns at zero rather than dividing by zero.`,
starter:md`import numpy as np

def pairwise_sq_dists(X, Y):
    pass

def softmax(Z, axis=-1):
    pass

def one_hot(y, k):
    pass

def standardize(X):
    pass
`,
tests:md`import numpy as np, ast
rng = np.random.default_rng(0)
for node in ast.walk(ast.parse(__src__)):
    if isinstance(node, ast.FunctionDef) and node.name in {"pairwise_sq_dists", "softmax", "one_hot", "standardize"}:
        for sub in ast.walk(node):
            assert not isinstance(sub, (ast.For, ast.While, ast.comprehension)), f"{node.name} uses a Python loop"
X, Y = rng.normal(size=(50, 7)), rng.normal(size=(30, 7))
D = pairwise_sq_dists(X, Y)
assert D is not None and D.shape == (50, 30), "pairwise_sq_dists shape"
ref = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
assert np.allclose(D, ref), "pairwise_sq_dists values"
assert (pairwise_sq_dists(X, X) >= 0).all(), "clip negatives to zero"
Z = np.array([[1000.0, 1000.0, 999.0], [0.0, 1.0, 2.0]])
P = softmax(Z)
assert np.isfinite(P).all(), "softmax overflowed"
assert np.allclose(P.sum(axis=1), 1.0)
assert np.allclose(P[1], np.exp([0, 1, 2]) / np.exp([0, 1, 2]).sum())
assert np.allclose(softmax(Z, axis=0).sum(axis=0), 1.0), "softmax must respect axis"
H = one_hot(np.array([2, 0, 1, 2]), 3)
assert H.shape == (4, 3) and np.array_equal(H, np.eye(3)[[2, 0, 1, 2]])
S = standardize(np.c_[rng.normal(5, 3, 200), np.full(200, 4.0)])
assert np.allclose(S[:, 0].mean(), 0) and np.allclose(S[:, 0].std(), 1)
assert np.allclose(S[:, 1], 0), "constant columns should become zero"
print("all good")
`,
solution:md`import numpy as np

def pairwise_sq_dists(X, Y):
    a = (X ** 2).sum(axis=1)
    b = (Y ** 2).sum(axis=1)
    D = a[:, None] + b[None, :] - 2 * X @ Y.T
    return np.maximum(D, 0.0)

def softmax(Z, axis=-1):
    Z = Z - Z.max(axis=axis, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=axis, keepdims=True)

def one_hot(y, k):
    H = np.zeros((len(y), k))
    H[np.arange(len(y)), y] = 1.0
    return H

def standardize(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return (X - mu) / sd
`}},
{id:"py6",title:"Floating point, numerical stability and honest code",
brief:md`
## How a double is stored

An IEEE 754 double is
$$(-1)^s \times 1.f \times 2^{e-1023},$$
with 1 sign bit, 11 exponent bits and a 52-bit fraction $f$, giving 53 significant bits once you count the implicit leading 1. Consequences you must internalise:

- **Machine epsilon** $\varepsilon = 2^{-52} \approx 2.22\times10^{-16}$ is the gap between 1 and the next double. IEEE arithmetic is **correctly rounded**: each of $+, -, \times, \div$ and $\sqrt{\ }$ returns the exact result rounded to the nearest double. That gives the **standard model**
$$\operatorname{fl}(a \circ b) = (a\circ b)(1+\delta),\qquad |\delta| \le u = \varepsilon/2,$$
and every error analysis starts from it. ($u$ is called the unit roundoff.)
- The largest finite double is about $1.8\times10^{308}$, so $e^{710}$ overflows to \`inf\`. The smallest positive normal double is about $2.2\times10^{-308}$. Below that, **subnormal** numbers lose precision gradually, down to about $4.9\times10^{-324}$, and $e^{-746}$ underflows to 0.
- Doubles are not evenly spaced. The gap near $x$ is about $\varepsilon|x|$, so adding 1 to $10^{16}$ does nothing, and integers above $2^{53}$ can't all be represented.
- \`inf - inf\`, \`0 * inf\` and \`0/0\` give \`nan\`. Every comparison involving \`nan\` is false, including \`nan == nan\`, so a single \`nan\` can quietly corrupt a whole training run.

Lower precisions trade accuracy for speed. \`float32\` has $\varepsilon = 2^{-23} \approx 1.2\times10^{-7}$. \`bfloat16\`, used to train most large models, keeps float32's exponent range but has only 8 significant bits, so $\varepsilon = 2^{-7} \approx 0.008$. Everything in this module gets more urgent as precision drops.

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
At $x = 10^{-8}$, $\cos x = 1 - 5\times10^{-17} + \ldots$, which rounds to exactly 1.0, so \`1 - np.cos(x)\` returns 0: a 100% relative error. The identity $1 - \cos x = 2\sin^2(x/2)$ involves no subtraction and gives $5.0\times10^{-17}$ to full precision. The problem was always well-conditioned ($\kappa \approx 2$ near 0). The naive algorithm was unstable.
:::

The cure is almost always algebraic: rewrite the formula so that no two nearly equal computed quantities are subtracted. Libraries provide \`np.log1p(x)\` $=\log(1+x)$ and \`np.expm1(x)\` $= e^x - 1$ for exactly this reason. The quadratic formula is another classic: when $b^2 \gg 4ac$, compute the larger-magnitude root as $q = -\tfrac12\big(b + \operatorname{sign}(b)\sqrt{b^2-4ac}\big)$, then get the other root as $c/q$.

:::check Why is \`np.log(1 + 1e-17)\` wrong, and what does \`np.log1p(1e-17)\` return?
\`1 + 1e-17\` rounds to exactly 1.0, because the gap above 1 is $2.2\times10^{-16}$, so the log is 0. \`log1p\` never forms $1 + x$ and returns $10^{-17}$, correct to full precision, because $\log(1+x) \approx x$ for tiny $x$.
:::

## The log-sum-exp trick

Probabilistic models work with log-probabilities and constantly need
$$\operatorname{LSE}(z) = \log \sum_{i=1}^n e^{z_i}.$$
Computed naively, this overflows if any $z_i \gtrsim 710$ and gives $\log 0 = -\infty$ if every $z_i \lesssim -746$. Let $m = \max_i z_i$. Factoring out $e^m$ gives the exact identity
$$\operatorname{LSE}(z) = m + \log \sum_i e^{z_i - m}.$$
Every exponent is now at most 0, so nothing overflows, and one term equals exactly 1, so the sum lies in $[1, n]$ and its log lies in $[0, \log n]$. That also proves the useful bounds
$$\max_i z_i \le \operatorname{LSE}(z) \le \max_i z_i + \log n,$$
which is why LSE is called a smooth maximum. Entries equal to $-\infty$ (probability zero) contribute $e^{-\infty} = 0$ and are handled automatically, as long as not every entry is $-\infty$.

Classifiers compute their loss through this identity. The **log-softmax** $\log\operatorname{softmax}(z)_i = z_i - \operatorname{LSE}(z)$ is stable, whereas \`np.log(softmax(z))\` can return $\log 0 = -\infty$ when a probability underflows. That's why PyTorch's \`cross_entropy\` takes raw logits rather than probabilities.

## Accumulating sums and variances

**Summation.** Adding $n$ numbers left to right gives a computed sum $\hat s$ with
$$|\hat s - s| \le (n-1)\,u \sum_i |x_i| + O(u^2),$$
so the error bound grows linearly with $n$. **Pairwise summation**, which adds in a balanced tree as NumPy does, improves the factor to $O(u\log n)$. **Kahan's compensated summation** keeps a running correction \`c\` that captures the low-order bits lost by each addition:

\`\`\`python
s = c = 0.0
for x in xs:
    y = x - c          # subtract the error left over from the previous step
    t = s + y          # the low-order bits of y are lost here...
    c = (t - s) - y    # ...and recovered algebraically here
    s = t
\`\`\`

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
- **Use tolerances that reflect the analysis**: compare relative errors with \`np.allclose(a, b, rtol, atol)\`. Choose \`atol\` deliberately for values near zero.
- **Seed your randomness** with \`np.random.default_rng(seed)\`, and report results across several seeds. A result that appears under one seed is an anecdote.
- **Assert invariants**: probabilities sum to 1, losses are finite (\`np.isfinite\`), shapes are what you think. Fail loudly and early. A \`nan\` found at step 10 is far cheaper than one found at step 100,000.
`,
read:[
{min:180,t:"David Goldberg, What Every Computer Scientist Should Know About Floating-Point Arithmetic (1991)",u:"https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html",req:true,note:"The classic. Read the sections on rounding error, guard digits, cancellation and the IEEE standard; skim the proofs."},
{min:20,t:"Python Tutorial, ch. 15: Floating-Point Arithmetic: Issues and Limitations",u:"https://docs.python.org/3/tutorial/floatingpoint.html",req:true},
{min:600,t:"Nicholas Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed. (SIAM), ch. 1–4",u:"https://epubs.siam.org/doi/book/10.1137/1.9780898718027",req:false,note:"The definitive reference. Chapter 4 analyses summation, including Kahan's method."},
{min:90,t:"Blanchard, Higham and Higham, Accurately computing the log-sum-exp and softmax functions (IMA J. Numer. Anal., 2021)",u:"https://academic.oup.com/imajna/article/41/4/2311/5893596",req:false,note:"A modern rounding-error analysis of exactly the functions inside every classifier."}],
ex:[
{t:"num",q:md`What is machine epsilon for IEEE double precision, the gap between 1.0 and the next larger double? Give a decimal number.`,a:2.220446049250313e-16,tol:1e-19,why:md`$\varepsilon = 2^{-52} \approx 2.220446\times10^{-16}$. In Python, \`sys.float_info.epsilon\`.`},
{t:"num",q:md`Compute $\log(e^{1000} + e^{1000})$ to 4 decimal places. (A naive implementation returns \`inf\`.)`,a:1000+Math.LN2,tol:1e-4,why:md`$\log(2e^{1000}) = 1000 + \log 2 \approx 1000.6931$. The LSE trick computes exactly $m + \log(e^0 + e^0)$ with $m=1000$.`},
{t:"mc",q:md`For $x = 10^{-8}$, which expression gives an accurate value of $1 - \cos x$ in double precision?`,o:[md`$2\sin^2(x/2)$`,"`1 - np.cos(x)`","`1 - (1 - x**2/2)`","All three agree to full precision"],a:0,why:md`$\cos(10^{-8})$ rounds to exactly 1.0 in double precision, so \`1 - np.cos(x)\` returns 0. The half-angle form subtracts nothing and gives $5\times10^{-17}$ accurately. The Taylor form also cancels: \`1 - x**2/2\` rounds to 1.`},
{t:"mc",q:md`What does \`np.float64(1e16) + 1.0 - 1e16\` evaluate to?`,o:["0.0","1.0","2.0","`inf`"],a:0,why:md`Near $10^{16}$ the spacing between doubles is 2, so $10^{16}+1$ rounds back to $10^{16}$ (round half to even). Order of summation matters.`},
{t:"proof",q:md`Prove that for any $z \in \mathbb R^k$ and any constant $c \in \mathbb R$, $\operatorname{softmax}(z - c\mathbf 1) = \operatorname{softmax}(z)$. Then show that with $m = \max_i z_i$ the quantity $\sum_i e^{z_i - m}$ lies in $[1, k]$, and explain why this rules out both overflow and a zero denominator.`,sol:md`For each $i$,
$$\frac{e^{z_i - c}}{\sum_j e^{z_j - c}} = \frac{e^{-c}e^{z_i}}{e^{-c}\sum_j e^{z_j}} = \frac{e^{z_i}}{\sum_j e^{z_j}}.$$
With $c = m$, every exponent $z_i - m \le 0$, so each term $e^{z_i - m} \in (0, 1]$; the term with $z_i = m$ equals exactly 1. Hence $1 \le \sum_i e^{z_i-m} \le k$. No term can exceed 1, so nothing overflows, and the denominator is at least 1, so it can't underflow to zero; any terms that underflow are those below about $e^{-745}$, whose true contribution is negligible anyway.`},
{t:"mc",q:md`Why is the formula $\operatorname{Var}(x) = \overline{x^2} - \bar x^2$ dangerous on data like $x_i = 10^9 + u_i$ with $u_i \sim \mathcal U(0,1)$?`,o:["Both terms are about $10^{18}$ and agree in almost every digit, so their difference is dominated by rounding error and can even come out negative","Squaring overflows double precision","The formula is mathematically wrong for large means","Python integers lose precision above $10^9$"],a:0,why:md`The variance is about $1/12$ while each term is about $10^{18}$; with relative precision $10^{-16}$ each term carries absolute error about 100. Welford's algorithm or a two-pass method subtracts the mean first.`}
],
lab:{title:"Lab 6: stable numerics",pkgs:["numpy"],
prompt:md`Implement three numerically careful routines. Plain Python loops are allowed here.

1. \`logsumexp(z)\` for a 1-D NumPy array; must handle very large and very small entries and \`-inf\` entries (as long as not all are \`-inf\`).
2. \`welford(xs)\` returns \`(mean, population_variance)\` in a single pass over an iterable, using Welford's update.
3. \`kahan_sum(xs)\` returns the compensated sum of an iterable of floats.

The tests include data that defeats the naive formulas.`,
starter:md`import numpy as np

def logsumexp(z):
    pass

def welford(xs):
    pass

def kahan_sum(xs):
    pass
`,
tests:md`import numpy as np, math
assert abs(logsumexp(np.array([1000.0, 1000.0])) - (1000 + math.log(2))) < 1e-9, "large entries"
assert abs(logsumexp(np.array([-1000.0, -1000.0])) - (-1000 + math.log(2))) < 1e-9, "very negative entries"
assert abs(logsumexp(np.array([0.0, -np.inf])) - 0.0) < 1e-12, "-inf entries contribute 0"
z = np.random.default_rng(1).normal(size=20)
assert abs(logsumexp(z) - math.log(np.exp(z).sum())) < 1e-12
rng = np.random.default_rng(2)
xs = 1e9 + rng.random(100000)
m, v = welford(iter(xs.tolist()))
assert abs(m - xs.mean()) < 1e-4, "welford mean"
assert abs(v - np.var(xs - 1e9)) < 1e-6, f"welford variance {v} vs {np.var(xs - 1e9)}"
vals = [1.0] + [1e-16] * 1000000
k = kahan_sum(vals)
assert abs(k - (1.0 + 1e-10)) < 1e-15, f"kahan_sum gave {k!r}"
naive = 0.0
for v in vals:
    naive += v
assert naive == 1.0, "(a plain loop loses every small term; note Python 3.12+ sum() is itself compensated)"
print("all good")
`,
solution:md`import numpy as np

def logsumexp(z):
    z = np.asarray(z, dtype=float)
    m = np.max(z)
    if np.isinf(m):
        return float(m)
    return float(m + np.log(np.sum(np.exp(z - m))))

def welford(xs):
    n, mean, M = 0, 0.0, 0.0
    for x in xs:
        n += 1
        d = x - mean
        mean += d / n
        M += d * (x - mean)
    return mean, M / n

def kahan_sum(xs):
    s, c = 0.0, 0.0
    for x in xs:
        y = x - c
        t = s + y
        c = (t - s) - y
        s = t
    return s
`}}
],
exam:{intro:"Closed book: no notes, no tutor, no running code. Pass at 80%.",problems:[
{t:"mc",q:md`What does this print?
\`\`\`python
def f(xs=[]):
    xs.append(1)
    return len(xs)
print(f(), f(), f([]))
\`\`\``,o:["`1 2 1`","`1 1 1`","`1 2 3`","`0 1 0`"],a:0,why:md`Default arguments are evaluated once, when the function is defined. The same list is reused across calls that omit \`xs\`. The idiom is \`xs=None\`, then \`if xs is None: xs = []\`.`},
{t:"num",q:md`Newton's method is applied to $f(x) = x^2 - 9$ from $x_0 = 9$. Compute $x_1$.`,a:5,tol:1e-9,why:md`$x_1 = \tfrac12(9 + 9/9) = 5$. Then $x_2 = 3.4$, $x_3 \approx 3.0235$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`$\log_2(n!) = \Theta(n\log n)$`,"Appending to a Python list is $O(1)$ in the worst case","Membership testing in a `set` is $O(1)$ on average","$n^2 = O(n^3)$"],a:[0,2,3],why:md`List append is $O(1)$ **amortised**; an individual append that triggers a resize costs $O(n)$.`},
{t:"mc",q:md`Shapes: \`Q\` is \`(8, 16, 64)\` and \`K\` is \`(8, 32, 64)\`. What is the shape of \`np.einsum("bqd,bkd->bqk", Q, K)\`?`,o:["`(8, 16, 32)`","`(8, 64, 64)`","`(16, 32)`","`(8, 16, 64)`"],a:0,why:md`\`d\` appears in both inputs but not the output, so it is summed. This is exactly the attention score computation $QK^\top$ for a batch of 8.`},
{t:"num",q:md`Compute $\operatorname{softmax}([2, 0, 0])_1$ (the first component) to 4 decimal places.`,a:Math.exp(2)/(Math.exp(2)+2),tol:1e-4,why:md`$e^2/(e^2+2) \approx 7.389/9.389 \approx 0.7870$.`},
{t:"mc",q:md`\`counts\` is a dict of dicts holding bigram counts for a corpus of $N$ characters. What is the time complexity of building it in one pass, assuming $O(1)$ average dict operations?`,o:["$O(N)$",md`$O(N\log N)$`,"$O(N^2)$","$O(V^2)$ where $V$ is the alphabet size"],a:0,why:md`One constant-time update per adjacent pair, $N-1$ pairs.`},
{t:"proof",q:md`Let $\mu_k$ and $M_k = \sum_{i\le k}(x_i - \mu_k)^2$ be the mean and the sum of squared deviations of $x_1,\dots,x_k$. Prove Welford's update $M_k = M_{k-1} + (x_k - \mu_{k-1})(x_k - \mu_k)$.`,sol:md`Write $\delta = x_k - \mu_{k-1}$, so $\mu_k = \mu_{k-1} + \delta/k$. Using $\sum_{i<k}(x_i - \mu_{k-1}) = 0$,
$$\sum_{i<k}(x_i - \mu_k)^2 = \sum_{i<k}(x_i - \mu_{k-1} - \tfrac{\delta}{k})^2 = M_{k-1} + (k-1)\tfrac{\delta^2}{k^2}.$$
The new term is $(x_k - \mu_k)^2 = \bigl(\delta(1 - \tfrac1k)\bigr)^2 = \delta^2\tfrac{(k-1)^2}{k^2}$. Adding,
$$M_k = M_{k-1} + \delta^2\frac{(k-1) + (k-1)^2}{k^2} = M_{k-1} + \delta^2\frac{k-1}{k}.$$
Finally $x_k - \mu_k = \delta - \delta/k = \delta\frac{k-1}{k}$, so $\delta(x_k - \mu_k) = \delta^2\frac{k-1}{k}$, which is the claimed update.`},
{t:"mc",q:md`Which is the best reason to check an analytic gradient against a central-difference estimate in tests?`,o:["The central difference is an independent, implementation-agnostic reference with $O(h^2)$ truncation error","Central differences are exact for smooth functions","Numerical gradients are faster for large models","It avoids floating-point rounding"],a:0,why:md`A gradient check compares two independent computations. It is too slow for training but ideal for catching bugs.`}
]},
project:{hours:10,title:"A character-level n-gram language model with perplexity",
brief:md`Build a complete, tested character-level n-gram language model as a small Python package with a command-line interface. This is the ancestor of every language model in the curriculum, and you will compare against it later.

**Requirements**

1. Train on a public-domain book from [Project Gutenberg](https://www.gutenberg.org) (download it once; strip the licence header and footer).
2. Support any order $n \ge 1$ via a command-line flag (\`argparse\`). Store counts in dictionaries keyed by context tuples or strings.
3. Implement **add-$k$ (Laplace) smoothing** and **stupid backoff** or **interpolation** with lower-order models, so unseen contexts don't produce zero probability.
4. Hold out the last 10% of the text. Report **perplexity**, $\exp\bigl(-\tfrac1N\sum\log P(c_i \mid \text{context})\bigr)$, on the held-out set for $n = 1, \dots, 8$, and plot it.
5. Generate 500 characters of sample text by sampling, with a temperature parameter.
6. Write unit tests (\`pytest\`) that check: probabilities for each context sum to 1, perplexity of the training text under an unsmoothed model is finite, and generation is reproducible with a fixed seed.

**Write-up (one page).** Where does held-out perplexity bottom out as $n$ grows, and why does it rise afterwards? What happens to the number of distinct contexts? Explain in terms of data sparsity and the bias–variance trade-off. What would you need to do to make an order-20 model useful? (Your answer is the motivation for neural language models.)`,
rubric:["Trains on a real book with a held-out split and a CLI flag for n","Smoothing or backoff gives finite perplexity on held-out text","Perplexity plotted for n = 1 to 8 with the minimum identified","Temperature sampling produces text, reproducibly with a seed","pytest suite covers normalisation, finiteness and reproducibility","One-page write-up explains the sparsity and bias–variance trade-off"]}
});
