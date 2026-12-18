DE.course({
id:"calc",code:"DE 103",zone:1,order:3,title:"Calculus for Learning Machines",
tagline:"Derivatives as linear maps, integrals as expectations, matrix calculus and automatic differentiation.",
modeled:[["MIT 18.01 Single Variable Calculus and 18.02 Multivariable Calculus","https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/"],["MIT 18.S096 Matrix Calculus for Machine Learning and Beyond (Edelman and Johnson)","https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/"]],
texts:[["Gilbert Strang, Calculus, 3rd ed. (free from MIT OpenCourseWare)","https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/"],["Deisenroth, Faisal and Ong, Mathematics for Machine Learning, ch. 5–7 (free)","https://mml-book.github.io/"],["Parr and Howard, The Matrix Calculus You Need for Deep Learning (2018)","https://arxiv.org/abs/1802.01528"]],
prereq:["py"],
intro:md`Training a model means following a derivative downhill. Everything in this course is chosen for that purpose: the derivative as the best linear approximation (which generalises cleanly to the Jacobian of a whole network layer), integrals as expectations (the language of probabilistic models), the multivariable chain rule (which *is* backpropagation), second-order information (curvature, Newton's method, saddle points), constrained optimisation with Lagrange multipliers, and finally automatic differentiation, the algorithm that computes all of it for you.

You are expected to work every derivation by hand. Numerical gradient checks in the labs keep you honest.

**Format.** Six modules, from single-variable rigour to reverse-mode autodiff. Linear Algebra (DE 102) is helpful from module 4 on; take them in parallel if you like.`,
modules:[
{id:"calc1",title:"Limits, derivatives and linear approximation",
brief:md`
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
`,
read:[
{min:360,t:"Strang, Calculus, 3rd ed., ch. 2 (derivatives) and sections 10.1–10.4 (series and Taylor)",u:"https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/",req:true},
{min:90,t:"3Blue1Brown, Essence of Calculus, chapters 1–4 and 11 (Taylor series)",u:"https://www.3blue1brown.com/topics/calculus",req:true,note:"Watch for intuition, then do the reading for precision."},
{min:720,t:"Michael Spivak, Calculus, 4th ed. (Publish or Perish), ch. 5, 9–10 and 20",u:"https://www.mathpop.com/",req:false,note:"The rigorous treatment: epsilon–delta limits, derivatives and Taylor's theorem with remainder. Paid, but the standard honours text."},
{min:600,t:"MIT 18.01SC Single Variable Calculus, unit 1",u:"https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/",req:false}],
ex:[
{t:"num",q:md`Compute $\lim_{x\to0}\dfrac{1 - \cos x}{x^2}$.`,a:0.5,tol:1e-9,why:md`$\cos x = 1 - x^2/2 + O(x^4)$, so the ratio is $1/2 + O(x^2)$.`},
{t:"num",q:md`Use the second-order Taylor polynomial of $\cos x$ at 0 to approximate $\cos(0.1)$.`,a:0.995,tol:1e-9,why:md`$1 - 0.1^2/2 = 0.995$. The true value is $0.995004\ldots$; the Lagrange remainder bounds the error by $0.1^4/24 \approx 4.2\times10^{-6}$.`},
{t:"num",q:md`Let $f(x) = e^{\sin x}$. Compute $f'(0)$.`,a:1,tol:1e-9,why:md`Chain rule: $f'(x) = e^{\sin x}\cos x$, so $f'(0) = 1 \cdot 1 = 1$.`},
{t:"mc",q:md`Which function is continuous at 0 but **not** differentiable there?`,o:[md`$\max(0, x)$`,"$x^2$","$e^x$",md`$\sin x$`],a:0,why:md`The ReLU has left derivative 0 and right derivative 1 at the origin. Frameworks use the subgradient 0 there.`},
{t:"mc",q:md`Which statement is the precise meaning of "$f$ is differentiable at $x$ with derivative $c$"?`,o:[md`$f(x+h) = f(x) + ch + r(h)$ with $r(h)/h \to 0$ as $h \to 0$`,md`$f(x+h) - f(x)$ tends to $0$ as $h \to 0$`,"$f$ is continuous on a neighbourhood of $x$","$f(x+h) = f(x) + ch$ exactly for small $h$"],a:0,why:md`The second option is continuity, which is weaker. The remainder must vanish faster than $h$.`},
{t:"proof",q:md`Prove the product rule $(fg)'(x) = f'(x)g(x) + f(x)g'(x)$ from the definition, assuming $f$ and $g$ are differentiable at $x$.`,sol:md`Add and subtract $f(x+h)g(x)$:
$$\frac{f(x+h)g(x+h) - f(x)g(x)}{h} = f(x+h)\frac{g(x+h)-g(x)}{h} + g(x)\frac{f(x+h)-f(x)}{h}.$$
As $h \to 0$, the second difference quotient tends to $f'(x)$ and the first to $g'(x)$. Also $f(x+h) \to f(x)$, because differentiability implies continuity: $f(x+h) - f(x) = h\cdot\frac{f(x+h)-f(x)}{h} \to 0\cdot f'(x) = 0$. Hence the limit is $f(x)g'(x) + g(x)f'(x)$. ∎`}
]},
{id:"calc2",title:"Integration, expectation and numerical quadrature",
brief:md`
## The integral and the fundamental theorem

The Riemann integral $\int_a^b f(x)\,dx$ is the limit of sums $\sum_i f(x_i^\ast)\,\Delta x_i$ as the partition of $[a, b]$ is refined. It exists for every continuous $f$, and more generally for every bounded $f$ whose discontinuities are negligible. The **fundamental theorem of calculus** links integration and differentiation in both directions:
$$\frac{d}{dx}\int_a^x f(t)\,dt = f(x)\ \ (f \text{ continuous}), \qquad \int_a^b F'(x)\,dx = F(b) - F(a).$$
*Why the first holds.* $\frac1h\int_x^{x+h}f(t)\,dt$ is the average of $f$ over a tiny interval. By continuity, $f$ stays within $\varepsilon$ of $f(x)$ on that interval once $h$ is small, so the average does too. The second then follows, because $\int_a^x F'$ and $F$ have the same derivative, so they differ by a constant.

Integration techniques are differentiation rules read backwards. **Substitution** reverses the chain rule: $\int f(g(x))g'(x)\,dx = \int f(u)\,du$. **Integration by parts**, $\int u\,dv = uv - \int v\,du$, reverses the product rule.

:::example Integration by parts, the moment workhorse
$\int_0^\infty x^n e^{-x}\,dx$. Take $u = x^n$ and $dv = e^{-x}dx$. The boundary term $[-x^ne^{-x}]_0^\infty$ vanishes, leaving $n\int_0^\infty x^{n-1}e^{-x}dx$. By induction the integral is $n!$. This is the **Gamma function**, $\Gamma(n+1) = n!$, and it appears in the normalising constants of the Gamma, Beta, chi-squared and Student-$t$ distributions.
:::

### Improper integrals

$\int_1^\infty x^{-p}\,dx$ converges iff $p > 1$, to $1/(p-1)$, and $\int_0^1 x^{-p}\,dx$ converges iff $p < 1$. These two facts, combined with comparison ($0 \le f \le g$ and $\int g < \infty$ imply $\int f < \infty$), decide most convergence questions. They also decide whether a distribution has a mean: the Cauchy density $\frac{1}{\pi(1+x^2)}$ integrates to 1, but $\int |x|/(1+x^2)\,dx$ diverges like $\int dx/x$, so it has no mean, and the sample average of Cauchy draws never settles down.

## Integrals are expectations

For a continuous random variable with density $p(x) \ge 0$ and $\int p = 1$, the expectation of $g(X)$ is
$$\mathbb E[g(X)] = \int g(x)\,p(x)\,dx.$$
Almost every quantity in probabilistic machine learning is an integral of this form: a mean, a variance, a marginal likelihood $p(x) = \int p(x\mid z)\,p(z)\,dz$, a loss averaged over the data distribution, the evidence lower bound of a variational autoencoder, the expected return of a policy. When these integrals have no closed form we approximate them, and the two main tools are quadrature and Monte Carlo.

## The Gaussian integral

$$\int_{-\infty}^{\infty}e^{-x^2}dx = \sqrt\pi.$$
No antiderivative of $e^{-x^2}$ can be written with elementary functions, so the fundamental theorem can't help. The classical proof squares the integral, which turns it into a two-dimensional integral over the plane, and then switches to polar coordinates, where the integrand $e^{-r^2}$ picks up an extra factor that makes it integrable in closed form. Working out where that factor comes from is this module's proof problem, and it previews the change-of-variables formula behind normalising flows.

By substitution, $\int e^{-(x-\mu)^2/2\sigma^2}\,dx = \sigma\sqrt{2\pi}$, which gives the normalising constant of the Gaussian density $\mathcal N(\mu, \sigma^2)$. Differentiating under the integral sign with respect to a parameter yields the moments. For example, $\int x^2 e^{-ax^2}dx = -\frac{d}{da}\sqrt{\pi/a} = \frac{\sqrt\pi}{2}a^{-3/2}$, which gives $\operatorname{Var} = \sigma^2$ for the Gaussian.

:::check Compute $\int_{-\infty}^\infty e^{-3x^2}\,dx$ without doing any new integration.
Substitute $u = \sqrt3\,x$, so $dx = du/\sqrt3$. The integral becomes $\sqrt{\pi}/\sqrt3 = \sqrt{\pi/3} \approx 1.0233$. In general, $\int e^{-ax^2}dx = \sqrt{\pi/a}$.
:::

## Numerical integration

### Deterministic quadrature

Split $[a, b]$ into $n$ subintervals of width $h = (b-a)/n$.

- The **trapezoid rule** replaces $f$ on each piece by a straight line. Its error is $-\frac{(b-a)h^2}{12}f''(\xi)$, which is $O(h^2)$.
- **Simpson's rule** ($n$ even) fits a parabola through each pair of subintervals, with weights $\frac h3(1, 4, 2, 4, \ldots, 4, 1)$. Its error is $-\frac{(b-a)h^4}{180}f^{(4)}(\xi)$, which is $O(h^4)$. It is exact for cubics, one degree more than it was designed for, because of a symmetry cancellation.

These error formulas come from Taylor-expanding $f$ on each piece, the same technique as the finite-difference analysis in DE 101. They also give you a diagnostic: halve $h$ and check that the error drops by about 4 for the trapezoid rule and about 16 for Simpson's rule. If it doesn't, your $f$ isn't smooth enough, or your code has a bug.

:::pitfall Rates assume smoothness
Simpson's $O(h^4)$ needs four continuous derivatives. For $\int_0^1\sqrt x\,dx$, whose derivative blows up at 0, both rules converge only like $O(h^{1.5})$. Kinks and singularities ruin high-order rules. The fix is to split the domain at the bad point or to change variables, which is what adaptive quadrature routines do automatically.
:::

### Monte Carlo

Draw $X_1,\dots,X_N \sim p$ independently and estimate
$$\mathbb E[g(X)] \approx \hat\mu_N = \frac1N\sum_{i=1}^N g(X_i).$$
The estimator is **unbiased**, and its variance is $\sigma^2/N$ where $\sigma^2 = \operatorname{Var}(g(X))$. So its typical error is $\sigma/\sqrt N$, and by the central limit theorem $\hat\mu_N \pm 1.96\,\hat\sigma/\sqrt N$ is an approximate 95% confidence interval. Monte Carlo comes with its own error bar, which quadrature doesn't.

The decisive feature is that the $N^{-1/2}$ rate is **independent of dimension**. A product rule with $n$ points per axis in $d$ dimensions needs $n^d$ evaluations: 10 points per axis in 50 dimensions is $10^{50}$ evaluations. Monte Carlo pays $N^{-1/2}$ in any dimension, though $\sigma$ may grow with $d$. This is the **curse of dimensionality**, and it's why sampling methods dominate high-dimensional inference: MCMC, variational inference with reparameterised samples, policy-gradient estimates in RL, and the stochastic gradients of SGD itself, which are Monte Carlo estimates of the full-data gradient.

:::check Monte Carlo with $N = 10^4$ samples has a standard error of 0.01. How many samples do you need for a standard error of 0.001?
$10^6$. The error scales as $N^{-1/2}$, so ten times the accuracy costs a hundred times the samples. Cutting $\sigma$ instead, with control variates, importance sampling or antithetic samples, is often far cheaper than adding samples.
:::

**Importance sampling** rewrites $\mathbb E_p[g] = \mathbb E_q[g\,p/q]$ for a proposal $q$ that is easy to sample from, ideally with $q \propto |g|p$. A good $q$ can reduce the variance enormously. A $q$ with lighter tails than $p$ can make it infinite. This identity reappears in off-policy reinforcement learning and in the probability ratios of PPO.
`,
read:[
{min:420,t:"Strang, Calculus, 3rd ed., ch. 5 (integrals) and ch. 7 (techniques of integration)",u:"https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/",req:true},
{min:90,t:"Deisenroth et al., Mathematics for Machine Learning, sections 6.4–6.5 (summary statistics, Gaussian distribution)",u:"https://mml-book.github.io/",req:true},
{min:150,t:"Art Owen, Monte Carlo Theory, Methods and Examples, ch. 1–2 (free draft)",u:"https://artowen.su.domains/mc/",req:false,note:"Why Monte Carlo beats quadrature in high dimension, by a leading researcher in the field."},
{min:900,t:"MIT 18.01SC, unit 3 (the definite integral) and unit 4 (techniques)",u:"https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/",req:false}],
ex:[
{t:"num",q:md`Compute $\int_0^1 2x\,e^{x^2}\,dx$ to 4 decimal places.`,a:Math.E-1,tol:1e-4,why:md`Substitute $u = x^2$, $du = 2x\,dx$: $\int_0^1 e^u\,du = e - 1 \approx 1.7183$.`},
{t:"num",q:md`Compute $\int_0^\infty x\,e^{-x}\,dx$.`,a:1,tol:1e-9,why:md`By parts with $u = x$, $dv = e^{-x}dx$: $[-xe^{-x}]_0^\infty + \int_0^\infty e^{-x}dx = 0 + 1$. This is the mean of an Exponential(1) variable.`},
{t:"num",q:md`Compute $\int_{-\infty}^{\infty}e^{-x^2/2}\,dx$ to 4 decimal places.`,a:Math.sqrt(2*Math.PI),tol:1e-4,why:md`Substitute $x = \sqrt2 u$: $\sqrt2\int e^{-u^2}du = \sqrt{2\pi} \approx 2.5066$, the Gaussian normalising constant.`},
{t:"mc",q:md`Monte Carlo estimation of a 50-dimensional integral with $N$ samples has error roughly proportional to:`,o:["$N^{-1/2}$","$N^{-1/50}$","$N^{-2}$","$50^{-N}$"],a:0,why:md`The standard error is $\sigma/\sqrt N$ regardless of dimension. A grid with $N$ points in 50 dimensions has only $N^{1/50}$ points per axis.`},
{t:"num",q:md`Simpson's rule has error $O(h^4)$. If you halve $h$, by roughly what factor does the error shrink?`,a:16,tol:0,why:md`$2^4 = 16$. The trapezoid rule would improve by only 4.`},
{t:"proof",q:md`Prove that $\int_{-\infty}^\infty e^{-x^2}dx = \sqrt\pi$ by computing $I^2$ in polar coordinates. State where the Jacobian factor comes from.`,sol:md`$I^2 = \int e^{-x^2}dx\int e^{-y^2}dy = \iint_{\mathbb R^2}e^{-(x^2+y^2)}\,dx\,dy$ (Fubini, valid since the integrand is positive). Change variables $x = r\cos\theta$, $y = r\sin\theta$. The Jacobian matrix $\partial(x,y)/\partial(r,\theta) = \begin{pmatrix}\cos\theta & -r\sin\theta\\ \sin\theta & r\cos\theta\end{pmatrix}$ has determinant $r$, so $dx\,dy = r\,dr\,d\theta$:
$$I^2 = \int_0^{2\pi}\!\!\int_0^\infty e^{-r^2}r\,dr\,d\theta = 2\pi\left[-\tfrac12e^{-r^2}\right]_0^\infty = \pi.$$
Since $I > 0$, $I = \sqrt\pi$. ∎`}
],
lab:{title:"Lab: quadrature versus Monte Carlo",pkgs:["numpy"],
prompt:md`1. \`trapezoid(f, a, b, n)\` and \`simpson(f, a, b, n)\` (\`n\` even, raise \`ValueError\` otherwise), each using \`n\` subintervals. \`f\` accepts NumPy arrays.
2. \`mc_integrate(f, a, b, n, rng)\` estimates $\int_a^b f$ by uniform Monte Carlo and returns \`(estimate, standard_error)\`.
3. \`ball_volume_mc(d, n, rng)\` estimates the volume of the unit ball in $d$ dimensions by sampling uniformly from the cube $[-1,1]^d$.

Then, outside the tests, look at how the error of each method scales with \`n\`, and estimate the 10-dimensional ball volume. What fraction of the cube does it occupy?`,
starter:md`import numpy as np

def trapezoid(f, a, b, n):
    pass

def simpson(f, a, b, n):
    pass

def mc_integrate(f, a, b, n, rng):
    pass

def ball_volume_mc(d, n, rng):
    pass
`,
tests:md`import numpy as np, math
f = np.sin
exact = 1 - math.cos(2.0)
e1 = abs(trapezoid(f, 0, 2, 50) - exact); e2 = abs(trapezoid(f, 0, 2, 100) - exact)
assert e1 < 1e-3 and 3.5 < e1 / e2 < 4.5, f"trapezoid should be O(h^2): ratio {e1/e2:.2f}"
s1 = abs(simpson(f, 0, 2, 20) - exact); s2 = abs(simpson(f, 0, 2, 40) - exact)
assert s1 < 1e-5 and 14 < s1 / s2 < 18, f"simpson should be O(h^4): ratio {s1/s2:.2f}"
try:
    simpson(f, 0, 1, 7); raise AssertionError("odd n should raise ValueError")
except ValueError:
    pass
rng = np.random.default_rng(0)
est, se = mc_integrate(lambda x: x ** 2, 0, 3, 200000, rng)
assert abs(est - 9) < 4 * se and 0.005 < se < 0.05, f"MC estimate {est} +/- {se}"
v = ball_volume_mc(3, 400000, np.random.default_rng(1))
assert abs(v - 4 / 3 * math.pi) < 0.03, f"3-ball volume {v}"
v10 = ball_volume_mc(10, 400000, np.random.default_rng(2))
true10 = math.pi ** 5 / math.factorial(5)
assert abs(v10 - true10) < 0.4, f"10-ball volume {v10} vs {true10:.3f}"
print("10-ball occupies", true10 / 2 ** 10, "of the cube")
print("all good")
`,
solution:md`import numpy as np

def trapezoid(f, a, b, n):
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return h * (y[0] / 2 + y[1:-1].sum() + y[-1] / 2)

def simpson(f, a, b, n):
    if n % 2:
        raise ValueError("n must be even")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1])

def mc_integrate(f, a, b, n, rng):
    x = rng.uniform(a, b, n)
    vals = (b - a) * f(x)
    return vals.mean(), vals.std(ddof=1) / np.sqrt(n)

def ball_volume_mc(d, n, rng):
    x = rng.uniform(-1, 1, size=(n, d))
    inside = (x ** 2).sum(axis=1) <= 1
    return 2.0 ** d * inside.mean()
`}},
{id:"calc3",title:"Multivariable calculus: gradients, Jacobians and the chain rule",
brief:md`
## Partial derivatives and the gradient

For $f:\mathbb R^n\to\mathbb R$, the partial derivative $\partial f/\partial x_i$ differentiates with respect to $x_i$ while the other coordinates are held fixed. The **gradient** collects all of them: $\nabla f(x) = (\partial_1 f, \dots, \partial_n f)^\top$. The right definition of differentiability is, once again, linear approximation:
$$f(x + h) = f(x) + \nabla f(x)^\top h + o(\|h\|).$$
Mere existence of the partial derivatives is not enough. $f(x, y) = xy/(x^2+y^2)$, with $f(0,0) = 0$, has both partials equal to 0 at the origin, yet along the line $y = x$ it equals $\tfrac12$ everywhere except the origin, so it isn't even continuous there. The partials only look along the axes. The good news: if the partials exist *and are continuous* near $x$, then $f$ is differentiable at $x$. That covers every function you will meet in practice, apart from deliberate kinks like ReLU.

### Steepest ascent

The **directional derivative** in a unit direction $u$ is
$$D_uf(x) = \lim_{t\to0}\frac{f(x + tu) - f(x)}{t} = \nabla f(x)^\top u,$$
which you get by substituting $h = tu$ into the linear approximation. By Cauchy–Schwarz, $\nabla f^\top u \le \|\nabla f\|$, with equality exactly when $u = \nabla f/\|\nabla f\|$. So **the gradient points in the direction of steepest ascent, and its length is the rate of ascent.** Gradient descent steps along $-\nabla f$. Directions orthogonal to $\nabla f$ have zero directional derivative, which is why the gradient is perpendicular to the level sets of $f$. Proving that properly is this module's proof problem.

:::pitfall Steepest depends on how you measure distance
"Steepest" means "per unit of Euclidean length". If you measure steps in a different norm, say $\|h\|_A^2 = h^\top Ah$, the steepest direction becomes $A^{-1}\nabla f$. Newton's method, natural gradient and Adam's per-coordinate scaling are all steepest descent under a different geometry. The raw gradient is not sacred. It's the steepest direction under one particular, often poor, choice of metric.
:::

## The Jacobian

For $f:\mathbb R^n\to\mathbb R^m$, the derivative at $x$ is the $m\times n$ **Jacobian** matrix $J_{ij} = \partial f_i/\partial x_j$, and
$$f(x + h) = f(x) + J(x)\,h + o(\|h\|).$$
Row $i$ is the transposed gradient of the output $f_i$. Column $j$ says how every output responds to a nudge in input $j$. The building blocks of neural networks have simple Jacobians:

| Map | Jacobian |
|---|---|
| linear layer $f(x) = Wx + b$ | $W$ |
| elementwise $\sigma(x)$ | $\operatorname{diag}(\sigma'(x_1), \ldots, \sigma'(x_n))$ |
| softmax $s(z)$ | $\operatorname{diag}(s) - ss^\top$ |
| $f(x) = \|x\|^2$ (a gradient, $1\times n$) | $2x^\top$ |

The softmax entry deserves a derivation. For $s_i = e^{z_i}/\sum_k e^{z_k}$, the quotient rule gives $\partial s_i/\partial z_j = s_i\delta_{ij} - s_is_j$. It is symmetric, and each row sums to zero, because the outputs always sum to 1, so no input change can alter that total.

:::example Linearising a function of two variables
$f(x, y) = e^{x}\sin y$ at $(0, \pi/2)$: $f = 1$, $\partial_x f = e^x\sin y = 1$ and $\partial_y f = e^x\cos y = 0$. So $f(0.1, \pi/2 + 0.2) \approx 1 + 0.1 = 1.1$. The true value is $e^{0.1}\cos(0.2) \approx 1.0831$. The error, about $0.017$, is second order: it comes from $\tfrac12(0.1)^2$ in $x$ and $-\tfrac12(0.2)^2$ in $y$, and those are exactly the Hessian terms of module 5.
:::

## The multivariable chain rule

If $g:\mathbb R^n\to\mathbb R^k$ and $f:\mathbb R^k \to \mathbb R^m$ are differentiable, then
$$J_{f\circ g}(x) = J_f(g(x))\,J_g(x).$$
The proof is the one-variable argument with matrices: substitute one linear approximation into the other. Linear approximations compose by multiplication.

In index form, for $z = f(y)$ with $y = g(x)$:
$$\frac{\partial z}{\partial x_j} = \sum_k\frac{\partial z}{\partial y_k}\frac{\partial y_k}{\partial x_j}.$$
**Sum over every path** from $x_j$ to $z$. When a variable feeds into several downstream computations, its total derivative is the sum of the contributions along each path. That's why backpropagation *accumulates* (\`+=\`) gradients into any node with more than one consumer.

:::example A path sum
$z = xy + \sin x$, with $x = t^2$ and $y = e^t$. Paths from $t$: through $x$ into $xy$, through $y$ into $xy$, and through $x$ into $\sin x$. So $\frac{dz}{dt} = (y + \cos x)\cdot2t + x\cdot e^t$. At $t = 0$ this gives $0$. At $t = 1$: $(e + \cos1)\cdot2 + e \approx 9.235$.
:::

### Order matters: forward and reverse

For a deep network $L = \ell(f_L(\cdots f_1(x)))$ with a scalar loss,
$$\nabla_x L^\top = \underbrace{\nabla\ell^\top}_{1\times m}\,J_{f_L}\cdots J_{f_1}.$$
Matrix multiplication is associative, so the order of evaluation is ours to choose. Multiplying **left to right**, starting from the $1\times m$ row vector, keeps every intermediate result a row vector, so each step is a cheap **vector–Jacobian product**. That's reverse-mode differentiation, also called backpropagation. Multiplying right to left would build full Jacobian matrices, or one column at a time, which is forward mode. With $10^9$ parameters and one scalar loss, reverse mode costs a small constant multiple of one forward pass, while forward mode would cost $10^9$ passes. Module 6 makes this precise.

:::check A layer maps $\mathbb R^{1000}\to\mathbb R^{1000}$ and feeds a scalar loss. In reverse mode, do you ever need to form the $1000\times1000$ Jacobian of the layer?
No. You only need the vector–Jacobian product $g^\top J$. For an elementwise nonlinearity that's $g \odot \sigma'(x)$, which is $O(n)$. For a linear layer it's $W^\top g$. Frameworks never materialise full Jacobians unless you explicitly ask for them.
:::

## Change of variables

For an invertible, differentiable $T:\mathbb R^n\to\mathbb R^n$,
$$\int_{T(U)} f(y)\,dy = \int_U f(T(x))\,|\det J_T(x)|\,dx.$$
Locally, $T$ acts like its Jacobian, and a linear map scales volumes by $|\det|$ (module 4 of DE 102). So a small box of volume $dx$ maps to a region of volume $|\det J_T|\,dx$. Polar coordinates are the case $(r, \theta)\mapsto(r\cos\theta, r\sin\theta)$, with $|\det J| = r$.

For densities, if $X$ has density $p_X$ and $Y = T(X)$, then
$$p_Y(y) = p_X(x)\,\big|\det J_T(x)\big|^{-1},\qquad x = T^{-1}(y).$$
Probability mass is conserved, so the density thins out where $T$ stretches space and piles up where it compresses. This formula is the whole mathematical content of **normalising flows**, which build $T$ from layers whose Jacobian determinants are cheap: triangular Jacobians have determinant equal to the product of the diagonal.

:::check $X \sim \mathcal U(0, 1)$ and $Y = -\log X$. What is the density of $Y$?
$T(x) = -\log x$ maps $(0,1)$ to $(0, \infty)$, with $x = e^{-y}$ and $|T'(x)| = 1/x$. So $p_Y(y) = 1 \cdot x = e^{-y}$: an Exponential(1) random variable. This is **inverse-transform sampling**, and it's how many random number generators produce non-uniform draws.
:::
`,
read:[
{min:240,t:"Deisenroth et al., Mathematics for Machine Learning, ch. 5: Vector calculus (sections 5.1–5.6)",u:"https://mml-book.github.io/",req:true,note:"Partial derivatives, gradients, Jacobians and backpropagation, written for ML."},
{min:360,t:"MIT 18.02SC Multivariable Calculus, unit 2, parts A–B (partial derivatives, gradient, chain rule)",u:"https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/",req:true,note:"Do the problem sets on gradients, directional derivatives and the chain rule."},
{min:180,t:"3Blue1Brown / Khan Academy: Multivariable calculus (Grant Sanderson)",u:"https://www.khanacademy.org/math/multivariable-calculus",req:false,note:"Visual treatment of gradients, Jacobians and the Jacobian determinant."},
{min:240,t:"Hubbard and Hubbard, Vector Calculus, Linear Algebra, and Differential Forms, 5th ed., ch. 1.7–1.9",u:"https://matrixeditions.com/",req:false,note:"Derivatives as linear transformations, done rigorously."}],
ex:[
{t:"num",q:md`$f(x, y) = x^2y + 3y$. Compute $\partial f/\partial x$ at $(1, 2)$.`,a:4,tol:1e-9,why:md`$\partial f/\partial x = 2xy = 4$.`},
{t:"num",q:md`$f(x, y) = x^2 + y^2$. Compute the directional derivative at $(1, 1)$ in the direction of $(3, 4)$ (normalise it first).`,a:2.8,tol:1e-9,why:md`$\nabla f = (2, 2)$, $u = (0.6, 0.8)$, so $D_uf = 1.2 + 1.6 = 2.8$. The maximum rate is $\|\nabla f\| = 2\sqrt2 \approx 2.83$.`},
{t:"mc",q:md`$f:\mathbb R^3\to\mathbb R^2$. What is the shape of its Jacobian?`,o:[md`$2\times3$`,md`$3\times2$`,md`$3\times3$`,md`$2\times2$`],a:0,why:md`One row per output, one column per input.`},
{t:"num",q:md`$z = x^2 + y^2$ with $x = \cos t$, $y = \sin t$. Compute $dz/dt$ at $t = 0.7$.`,a:0,tol:1e-9,why:md`$dz/dt = 2x(-\sin t) + 2y\cos t = -2\cos t\sin t + 2\sin t\cos t = 0$. Of course: $z = 1$ along the circle.`},
{t:"mc",q:md`$y = \sigma(Wx)$ where $\sigma$ is applied elementwise, $W \in \mathbb R^{m\times n}$. What is the Jacobian $\partial y/\partial x$?`,o:[md`$\operatorname{diag}(\sigma'(Wx))\,W$`,md`$W\,\operatorname{diag}(\sigma'(x))$`,md`$\sigma'(W)x$`,md`$W^\top\operatorname{diag}(\sigma'(Wx))$`],a:0,why:md`Chain rule: Jacobian of $\sigma$ at $Wx$ (diagonal, $m\times m$) times Jacobian of $x \mapsto Wx$ ($W$, $m\times n$).`},
{t:"proof",q:md`Let $f:\mathbb R^n\to\mathbb R$ be differentiable and let $c:(-1, 1)\to\mathbb R^n$ be a differentiable curve lying in a level set, $f(c(t)) = k$ for all $t$. Prove that $\nabla f(c(0))$ is orthogonal to the tangent $c'(0)$. Then explain why $-\nabla f$ is the direction of steepest descent.`,sol:md`Differentiate $f(c(t)) = k$ with the chain rule: $\nabla f(c(t))^\top c'(t) = 0$. At $t = 0$ this is the orthogonality claim.

For steepest descent, for any unit $u$ the directional derivative is $\nabla f^\top u \ge -\|\nabla f\|\|u\| = -\|\nabla f\|$ by Cauchy–Schwarz, with equality iff $u = -\nabla f/\|\nabla f\|$ (when $\nabla f \ne 0$). So no unit direction decreases $f$ faster to first order. ∎`}
]},
{id:"calc4",title:"Matrix calculus for machine learning",
brief:md`
## Gradients with respect to vectors and matrices

For a scalar function of a matrix, $f:\mathbb R^{m\times n}\to\mathbb R$, the gradient $\nabla_W f$ is the $m\times n$ matrix of partials $\partial f/\partial W_{ij}$. **It always has the shape of $W$.** You could compute it entry by entry, but that drowns in indices. The clean method is the **differential**, the approach of Edelman and Johnson's MIT notes:

1. Perturb the input and expand: $df = f(W + dW) - f(W)$, keeping only first-order terms.
2. Use the rules $d(AB) = dA\,B + A\,dB$, $d(A^\top) = (dA)^\top$ and $d(\text{constant}) = 0$.
3. Rearrange into the form $df = \operatorname{tr}(G^\top dW) = \sum_{ij}G_{ij}\,dW_{ij}$, the Frobenius inner product $\langle G, dW\rangle$.
4. Read off $\nabla_W f = G$.

The tool that makes step 3 work is the **trace trick**: a scalar equals its own trace, and the trace is invariant under cyclic shifts, $\operatorname{tr}(ABC) = \operatorname{tr}(CAB) = \operatorname{tr}(BCA)$. So whatever expression multiplies $dW$ can be rotated round to sit in front of it.

## Identities to derive, not memorise

1. $f(x) = a^\top x$: $df = a^\top dx$, so $\nabla f = a$.
2. $f(x) = x^\top Ax$: $df = dx^\top Ax + x^\top A\,dx = x^\top(A + A^\top)\,dx$, using the fact that a scalar equals its transpose. So $\nabla f = (A + A^\top)x$, which is $2Ax$ for symmetric $A$.
3. $f(x) = \|Ax - b\|^2 = r^\top r$ with $r = Ax - b$: $df = 2r^\top dr = 2r^\top A\,dx$, so $\nabla f = 2A^\top(Ax - b)$. That's the gradient behind least squares, linear regression and the normal equations.
4. $f(W) = \|Wx - y\|^2$: $df = 2(Wx - y)^\top dW\,x = \operatorname{tr}\big(x(Wx-y)^\top dW\big)$ by the cyclic rule, so
$$\nabla_W f = 2(Wx - y)\,x^\top,$$
an **outer product** of the output error with the input. Every weight gradient of a linear layer has this shape: (upstream gradient) $\times$ (input)$^\top$. With a batch $X \in \mathbb R^{B\times n}$ stacked as rows, the outer products sum to $G^\top X$, which is one matrix multiply.
5. $f(x) = \|x\|_2 = (x^\top x)^{1/2}$: $df = \tfrac12(x^\top x)^{-1/2}\cdot2x^\top dx$, so $\nabla f = x/\|x\|$ for $x \ne 0$. It isn't differentiable at 0, which is why the gradient of a norm needs care near the origin.
6. $f(X) = \log\det X$ for $X \succ 0$: $df = \operatorname{tr}(X^{-1}dX)$, so $\nabla f = X^{-1}$. This one appears in every Gaussian likelihood.

:::example A two-layer network, end to end
$h = \operatorname{ReLU}(W_1x)$, $\hat y = W_2h$ and $L = \tfrac12\|\hat y - y\|^2$. Work backwards, carrying the upstream gradient:
- $g_{\hat y} = \hat y - y$;
- $\nabla_{W_2}L = g_{\hat y}\,h^\top$ (identity 4), and $g_h = W_2^\top g_{\hat y}$ (the transpose rule);
- through the ReLU, $g_{a} = g_h \odot \mathbb 1[W_1x > 0]$, an elementwise mask;
- $\nabla_{W_1}L = g_a\,x^\top$.

Check the shapes. With $W_1 \in \mathbb R^{k\times n}$ and $W_2 \in \mathbb R^{m\times k}$, $g_{\hat y}h^\top$ is $m\times k$ and $g_ax^\top$ is $k\times n$, matching the weights. That's backpropagation, derived by hand. The lab automates the checking.
:::

## Softmax and cross-entropy

The softmax $p = \operatorname{softmax}(z)$, with $p_i = e^{z_i}/\sum_j e^{z_j}$, has Jacobian
$$\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j), \qquad J = \operatorname{diag}(p) - pp^\top.$$
The cross-entropy loss for true class $k$ (one-hot target $y = e_k$) is $L = -\log p_k = -z_k + \log\sum_je^{z_j}$. Its gradient is strikingly simple:
$$\nabla_z L = p - y,$$
the prediction minus the target. Proving it is this module's proof problem. The same form appears in logistic regression, Poisson regression and every generalised linear model with its canonical link. It's also why "log-softmax plus negative log-likelihood" is implemented as one fused, numerically stable operation: the composite gradient is far better behaved than either piece on its own.

:::check With logits $z = (2, 0, 0)$ and true class 2, what is $\nabla_z L$, and which way does a gradient step move each logit?
$p = (e^2, 1, 1)/(e^2 + 2) \approx (0.787, 0.107, 0.107)$, so $\nabla_z L = p - e_2 \approx (0.787, -0.893, 0.107)$. A step along $-\nabla$ lowers logit 1 a lot, raises logit 2 (the correct class) the most, and lowers logit 3 slightly. The total change is zero, because the components of $p - y$ always sum to 0.
:::

## Layouts and shapes

There are two conventions for $\partial y/\partial x$ when both are vectors. Numerator layout gives the $m\times n$ Jacobian. Denominator layout gives its transpose. Papers mix them freely, sometimes within one equation. Your defence is **shape checking**:

- the gradient of a scalar with respect to a tensor has the shape of that tensor;
- every factor in a chain-rule product must have compatible dimensions;
- if you find yourself writing $\nabla_W = x\,g^\top$ when $W$ is $m\times n$ and $g \in \mathbb R^m$, the shape is $n \times m$, and the formula is transposed.

If the shapes don't work, the formula is wrong. If they do work, the formula may still be wrong, which is why you check numerically.

## Gradient checking

Every analytic gradient you derive should be checked numerically. For each coordinate $i$, compare $g_a = \partial_i f$ with
$$g_n = \frac{f(x + he_i) - f(x - he_i)}{2h}$$
and report the **relative error** $\dfrac{|g_a - g_n|}{\max(|g_a|, |g_n|, \epsilon)}$. Relative, because an absolute error of $10^{-6}$ is excellent for a gradient of size $10^3$ and terrible for one of size $10^{-6}$.

What the numbers mean in double precision with $h \approx 10^{-5}$ (DE 101 module 2 explains why that $h$): around $10^{-9}$ or below is clean. $10^{-6}$ or so is acceptable near kinks or with float32. $10^{-2}$ or above is a bug.

:::pitfall Checks that lie
Run checks in float64. Float32 rounding alone produces relative errors around $10^{-3}$. Avoid the kinks of ReLU and max: if $x_i$ lies within $h$ of a kink, the finite difference straddles it and disagrees with any subgradient. Turn off randomness such as dropout, or fix its seed, so $f$ is the same function on every call. And test with random, non-symmetric inputs: $x = 0$ and $W = I$ hide transposition bugs, because $A = A^\top$ there.
:::
`,
read:[
{min:180,t:"Parr and Howard, The Matrix Calculus You Need for Deep Learning",u:"https://arxiv.org/abs/1802.01528",req:true,note:"Read it all and redo every derivation. Note their layout convention."},
{min:180,t:"Edelman and Johnson, MIT 18.S096 Matrix Calculus for Machine Learning and Beyond, lecture notes ch. 1–3",u:"https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/",req:true,note:"The differential approach: derivatives as linear operators. The cleanest method there is."},
{min:15,t:"Petersen and Pedersen, The Matrix Cookbook",u:"https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf",req:false,note:"A reference for identities. Look things up here; derive them yourself first."},
{min:60,t:"Stanford CS231n notes: Backpropagation, intuitions, and 'Derivatives, Backpropagation, and Vectorization' (Justin Johnson)",u:"https://cs231n.github.io/optimization-2/",req:false}],
ex:[
{t:"mc",q:md`What is $\nabla_x(x^\top Ax)$ for a general (not necessarily symmetric) square $A$?`,o:[md`$(A + A^\top)x$`,"$2Ax$",md`$A^\top x$`,md`$x^\top A$`],a:0,why:md`$d(x^\top Ax) = dx^\top Ax + x^\top A\,dx = x^\top(A^\top + A)dx$. It reduces to $2Ax$ only when $A$ is symmetric.`},
{t:"mc",q:md`$f(W) = \|Wx - y\|^2$ with $W \in \mathbb R^{m\times n}$. What is $\nabla_W f$?`,o:[md`$2(Wx - y)x^\top$`,md`$2x(Wx - y)^\top$`,md`$2W^\top(Wx - y)$`,md`$2(Wx - y)^\top x$`],a:0,why:md`It must be $m\times n$ like $W$: an $m$-vector error times an $n$-vector input, as an outer product.`},
{t:"num",q:md`Logits $z = (0, 0)$, true class 1 (the first). What is the first component of $\nabla_z L$ for the softmax cross-entropy loss?`,a:-0.5,tol:1e-9,why:md`$p = (0.5, 0.5)$, $y = (1, 0)$, so $\nabla_z L = p - y = (-0.5, 0.5)$.`},
{t:"num",q:md`$f(x) = \|x\|_2$. What is the first component of $\nabla f$ at $x = (3, 4)$?`,a:0.6,tol:1e-9,why:md`$\nabla f = x/\|x\| = (0.6, 0.8)$.`},
{t:"mc",q:md`A gradient check reports relative errors around $10^{-2}$ for most coordinates. The most likely explanation is:`,o:["A bug in the analytic gradient","Normal floating-point noise","The step size $h$ is too small","The function is too smooth"],a:0,why:md`Correct gradients give roughly $10^{-7}$ or smaller with $h \approx 10^{-5}$. Kinks (like ReLU at 0) can cause isolated large errors, but not systematic ones.`},
{t:"proof",q:md`Let $L(z) = -\log\operatorname{softmax}(z)_k$. Prove that $\nabla_z L = p - e_k$ where $p = \operatorname{softmax}(z)$.`,sol:md`Write $L(z) = -z_k + \log\sum_j e^{z_j}$. Then
$$\frac{\partial L}{\partial z_i} = -\delta_{ik} + \frac{e^{z_i}}{\sum_j e^{z_j}} = p_i - \delta_{ik}.$$
In vector form, $\nabla_zL = p - e_k$. ∎ (Note that the components sum to zero, because shifting all logits by a constant doesn't change $L$.)`}
],
lab:{title:"Lab: derive, implement, check",pkgs:["numpy"],
prompt:md`Implement the analytic gradients, then the checker that will guard every gradient you write from now on.

1. \`num_grad(f, x, h=1e-5)\`: central-difference gradient of a scalar function of an array \`x\` of **any shape**.
2. \`rel_error(a, b)\`: \`max(|a - b| / max(|a|, |b|, 1e-12))\` elementwise.
3. \`grad_quadratic(A, x)\` for $x^\top Ax$.
4. \`grad_lsq_W(W, x, y)\` for $\|Wx - y\|^2$ with respect to the matrix \`W\`.
5. \`softmax_xent(z, k)\` returns \`(loss, grad)\` for the cross-entropy of logits \`z\` (1-D) with true class \`k\`, computed stably.`,
starter:md`import numpy as np

def num_grad(f, x, h=1e-5):
    pass

def rel_error(a, b):
    pass

def grad_quadratic(A, x):
    pass

def grad_lsq_W(W, x, y):
    pass

def softmax_xent(z, k):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
A = rng.normal(size=(5, 5)); x = rng.normal(size=5)
g = grad_quadratic(A, x)
ng = num_grad(lambda v: v @ A @ v, x.copy())
assert ng is not None and ng.shape == x.shape, "num_grad must return an array shaped like x"
assert rel_error(g, ng) < 1e-7, "grad_quadratic disagrees with the numerical gradient"
W = rng.normal(size=(3, 4)); xx = rng.normal(size=4); y = rng.normal(size=3)
gW = grad_lsq_W(W, xx, y)
assert gW.shape == W.shape, "gradient wrt W must have W's shape"
assert rel_error(gW, num_grad(lambda M: ((M @ xx - y) ** 2).sum(), W.copy())) < 1e-7
z = rng.normal(size=6) * 3
loss, gz = softmax_xent(z, 2)
assert abs(loss - (-np.log(np.exp(z[2]) / np.exp(z).sum()))) < 1e-10
assert rel_error(gz, num_grad(lambda v: softmax_xent(v, 2)[0], z.copy())) < 1e-7
big_loss, big_g = softmax_xent(np.array([1000.0, 0.0, -1000.0]), 1)
assert np.isfinite(big_loss) and abs(big_loss - 1000) < 1e-9 and np.isfinite(big_g).all(), "softmax_xent must be stable"
assert abs(gz.sum()) < 1e-12, "the softmax gradient sums to zero"
print("all good")
`,
solution:md`import numpy as np

def num_grad(f, x, h=1e-5):
    x = np.array(x, dtype=float)
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + h; fp = f(x)
        x[i] = old - h; fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * h)
    return g

def rel_error(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-12)))

def grad_quadratic(A, x):
    return (A + A.T) @ x

def grad_lsq_W(W, x, y):
    return 2 * np.outer(W @ x - y, x)

def softmax_xent(z, k):
    z = np.asarray(z, float)
    m = z.max()
    lse = m + np.log(np.exp(z - m).sum())
    p = np.exp(z - lse)
    g = p.copy(); g[k] -= 1
    return lse - z[k], g
`}},
{id:"calc5",title:"Curvature, Newton's method and constrained optimisation",
brief:md`
## The Hessian and second-order Taylor

For $f:\mathbb R^n\to\mathbb R$ with continuous second derivatives, the **Hessian** $H_{ij} = \partial^2 f/\partial x_i\partial x_j$ is symmetric (the Schwarz–Clairaut theorem: mixed partials commute), and
$$f(x + h) = f(x) + \nabla f(x)^\top h + \tfrac12h^\top H(x)h + o(\|h\|^2).$$
The Hessian is the Jacobian of the gradient. It describes how the gradient changes as you move, which is to say the *curvature*.

At a critical point ($\nabla f = 0$) the quadratic term decides what you have. $H \succ 0$ gives a strict local minimum, $H \prec 0$ a strict local maximum, and eigenvalues of both signs give a saddle. If $H$ is only semidefinite, the test is inconclusive and higher-order terms decide: $x^4$ and $-x^4$ both have $f'' = 0$ at 0. If $H(x) \succeq 0$ at **every** $x$, then $f$ is convex and every critical point is a global minimum (DE 202).

:::example Classifying critical points
$f(x, y) = x^3 - 3x + y^2$ has $\nabla f = (3x^2 - 3,\ 2y)$, so the critical points are $(\pm1, 0)$. $H = \operatorname{diag}(6x, 2)$. At $(1, 0)$, $H = \operatorname{diag}(6, 2) \succ 0$: a local minimum. At $(-1, 0)$, $H = \operatorname{diag}(-6, 2)$: a saddle. There is no global minimum, since $f \to -\infty$ as $x \to -\infty$. Local information can't tell you that.
:::

## Newton's method

Minimise the local quadratic model exactly. Setting the gradient of $\nabla f^\top h + \tfrac12h^\top Hh$ to zero gives $Hh = -\nabla f$, so
$$x_{k+1} = x_k - H(x_k)^{-1}\nabla f(x_k).$$
In practice, solve $Hh = -\nabla f$ by Cholesky (which also confirms $H \succ 0$) rather than forming $H^{-1}$. This is the multivariate version of DE 101's root finder, applied to the equation $\nabla f = 0$. The same Taylor argument shows **quadratic convergence** near a minimiser with $H \succ 0$ and a Lipschitz Hessian. On a strictly convex quadratic, the model is exact and Newton lands on the minimiser in one step.

Newton is also **affine invariant**. If you reparameterise $x = Ay$ with $A$ invertible, Newton's iterates in $y$ map exactly to its iterates in $x$. Gradient descent has no such property: it uses $x_{k+1} = x_k - \eta\nabla f$, which implicitly approximates $H$ by $\tfrac1\eta I$. On a quadratic with condition number $\kappa = \lambda_{\max}/\lambda_{\min}$, the best fixed step contracts the error by $\frac{\kappa - 1}{\kappa + 1}$ per step, so it needs $O(\kappa\log(1/\varepsilon))$ iterations. Newton's rate doesn't depend on $\kappa$ at all. Rescaling your features changes how gradient descent behaves and leaves Newton untouched.

:::check On $f(x) = \tfrac12(x_1^2 + 100x_2^2)$, how many steps does gradient descent with the best fixed step need to cut the error by $10^{-6}$? And Newton?
$\kappa = 100$, so the contraction factor is $99/101 \approx 0.980$, and you need $\log(10^{-6})/\log(0.980) \approx 690$ steps. Newton needs exactly 1, because $H^{-1}\nabla f$ points straight at the minimiser.
:::

### Why not always use Newton?

- **Cost.** For a model with $n = 10^9$ parameters, the Hessian has $10^{18}$ entries, and solving with it costs $O(n^3)$.
- **Attraction to saddles.** Pure Newton seeks $\nabla f = 0$, so it heads for maxima and saddles as readily as minima. Along a negative-curvature direction, the Newton step points *uphill*.
- **No global guarantee.** Far from a minimiser, the quadratic model can be wildly wrong and the full step can overshoot.

Practical second-order methods address each of these. **Damping** uses a line search or a trust region. **Quasi-Newton** methods such as BFGS and L-BFGS build a curvature estimate from successive gradients. Structured approximations such as diagonal, K-FAC and Shampoo make curvature affordable for neural networks. **Hessian–vector products** $Hv$ come from autodiff at the cost of about two gradients, without ever forming $H$, and they power conjugate-gradient Newton methods.

### Backtracking line search

Start with step $t = 1$ along a descent direction $d$, one with $\nabla f^\top d < 0$, and shrink $t \leftarrow \beta t$ until the **Armijo condition** holds:
$$f(x + td) \le f(x) + \alpha\, t\,\nabla f(x)^\top d,$$
for example with $\alpha = 10^{-4}$ and $\beta = 0.5$. Because $d$ is a descent direction, Taylor's theorem guarantees the condition holds for all small enough $t$, so the loop terminates. It enforces *sufficient* decrease, a fixed fraction of what the linear model promised, which rules out progress so tiny that it stalls. With it, Newton's method converges globally on smooth strictly convex problems, and the unit step is eventually always accepted, recovering the quadratic rate.

## Constrained optimisation and Lagrange multipliers

To optimise $f(x)$ subject to $g(x) = 0$: at a constrained optimum, moving along the constraint surface can't improve $f$ to first order. The directions along the surface are exactly those orthogonal to $\nabla g$. So $\nabla f$ must have no component along the surface, which means it is parallel to $\nabla g$:
$$\nabla f(x^\ast) = \lambda\nabla g(x^\ast),$$
provided $\nabla g(x^\ast) \ne 0$. Equivalently, find stationary points of the **Lagrangian** $\mathcal L(x, \lambda) = f(x) - \lambda g(x)$: setting $\partial\mathcal L/\partial\lambda = 0$ recovers the constraint.

:::example The Rayleigh quotient, again
Maximise $x^\top Sx$ subject to $x^\top x = 1$ for symmetric $S$. The condition $\nabla_x\mathcal L = 2Sx - 2\lambda x = 0$ gives $Sx = \lambda x$: every critical point is an eigenvector. The objective there equals $x^\top Sx = \lambda$, so the maximum is $\lambda_{\max}$. That's the result PCA was built on in DE 102, now derived as a constrained optimisation.
:::

The multiplier has a meaning. If the constraint is relaxed to $g(x) = c$, the optimal value $f^\ast(c)$ changes at rate $df^\ast/dc = \lambda$. Economists call this the **shadow price** of the constraint. Inequality constraints $g(x) \le 0$ lead to the Karush–Kuhn–Tucker conditions and duality (DE 202), which in turn give support vector machines and the KL-constrained policy updates of TRPO and PPO.

:::check Use a Lagrange multiplier to find the maximum-entropy distribution on $\{1, \ldots, n\}$, where entropy is $H(p) = -\sum_i p_i\log p_i$ and the only constraint is $\sum_ip_i = 1$.
$\partial/\partial p_i\big[-\sum p\log p - \lambda(\sum p - 1)\big] = -\log p_i - 1 - \lambda = 0$, so every $p_i$ equals the same constant $e^{-1-\lambda}$. The answer is the uniform distribution. Add a constraint on the mean, $\sum_ip_ix_i = \mu$, and the same calculation gives $p_i \propto e^{\beta x_i}$: a softmax. That's one of the deepest reasons softmax appears everywhere.
:::
`,
read:[
{min:150,t:"Deisenroth et al., Mathematics for Machine Learning, sections 5.7–5.8 and ch. 7.1–7.2 (optimisation, constrained optimisation)",u:"https://mml-book.github.io/",req:true},
{min:180,t:"Boyd and Vandenberghe, Convex Optimization, sections 9.2–9.5 (descent methods, Newton's method)",u:"https://web.stanford.edu/~boyd/cvxbook/",req:true,note:"Free PDF. Backtracking line search is on p. 464; Newton's method and its affine invariance follow."},
{min:600,t:"Nocedal and Wright, Numerical Optimization, 2nd ed., ch. 2–3 and 6",u:"https://link.springer.com/book/10.1007/978-0-387-40065-5",req:false,note:"The standard graduate reference: line searches, Newton, quasi-Newton (BFGS)."},
{min:240,t:"MIT 18.02SC, unit 2 part C (Lagrange multipliers, second derivative test)",u:"https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/",req:false}],
ex:[
{t:"num",q:md`$f(x, y) = x^2 + 3xy + 5y^2$. What is the determinant of its Hessian?`,a:11,tol:1e-9,why:md`$H = \begin{pmatrix}2&3\\3&10\end{pmatrix}$, $\det H = 20 - 9 = 11 > 0$ with positive trace, so $H \succ 0$ and the origin is a strict minimum.`},
{t:"num",q:md`Maximise $xy$ subject to $x + y = 10$. What is the maximum value?`,a:25,tol:1e-9,why:md`$\nabla(xy) = (y, x) = \lambda(1, 1)$ gives $x = y = 5$, so $xy = 25$, with $\lambda = 5$.`},
{t:"num",q:md`Use the second-order Taylor expansion of $f(x, y) = e^{x + y}$ at the origin to approximate $f(0.1, 0.1)$.`,a:1.22,tol:1e-9,why:md`$f \approx 1 + (x + y) + \tfrac12(x+y)^2 = 1 + 0.2 + 0.02 = 1.22$. The true value is $e^{0.2} \approx 1.2214$.`},
{t:"mc",q:md`Newton's method is started near a saddle point of a non-convex function. Pure Newton (no line search, no modification) will typically:`,o:["Converge to the saddle, because it seeks any point with zero gradient","Escape the saddle along the negative-curvature direction","Diverge immediately","Behave exactly like gradient descent"],a:0,why:md`Newton's step solves $\nabla f = 0$ for the local quadratic model. Near a saddle that model's stationary point is the saddle itself. Gradient descent, by contrast, is repelled from strict saddles almost surely.`},
{t:"mc",q:md`Gradient descent with the best fixed step size on $f(x) = \frac12x^\top Hx$ contracts the error per step by a factor of about $\frac{\kappa - 1}{\kappa + 1}$, where $\kappa = \lambda_{\max}/\lambda_{\min}$. For $\kappa = 1000$, roughly how many steps does it take to reduce the error by a factor of $e$?`,o:["About 500","About 3","About 30","About $10^6$"],a:0,why:md`$\left(\frac{999}{1001}\right)^k \approx e^{-2k/1000}$, so $k \approx 500$. Newton needs one step regardless of $\kappa$.`},
{t:"proof",q:md`Let $f(x) = \tfrac12x^\top Ax - b^\top x$ with $A \succ 0$. Show that one Newton step from **any** $x_0$ lands exactly on the unique minimiser $x^* = A^{-1}b$.`,sol:md`$\nabla f(x) = Ax - b$ and $H = A$ (constant). The Newton step gives
$$x_1 = x_0 - A^{-1}(Ax_0 - b) = x_0 - x_0 + A^{-1}b = A^{-1}b.$$
Since $A \succ 0$, $f$ is strictly convex and $\nabla f(x^*) = 0$ only at $x^* = A^{-1}b$, which is therefore the unique global minimiser. ∎`}
],
lab:{title:"Lab: damped Newton versus gradient descent on Rosenbrock",pkgs:["numpy"],
prompt:md`The Rosenbrock function $f(x, y) = (1 - x)^2 + 100(y - x^2)^2$ has a narrow curved valley with its minimum at $(1, 1)$. It is a standard torture test.

1. \`rosen(p)\`, \`rosen_grad(p)\` and \`rosen_hess(p)\` for \`p = np.array([x, y])\`. Derive the gradient and Hessian by hand.
2. \`backtracking(f, g, x, d, alpha=1e-4, beta=0.5)\` returns a step size $t$ satisfying the Armijo condition along direction \`d\` (with \`g\` the gradient at \`x\`).
3. \`newton(f, grad, hess, x0, tol=1e-10, max_iter=100)\` with backtracking. If the Newton direction is not a descent direction ($\nabla f^\top d \ge 0$), fall back to $d = -\nabla f$. Return \`(x, iterations)\`, stopping when $\|\nabla f\| <$ \`tol\`.
4. \`grad_descent(f, grad, x0, tol=1e-6, max_iter=200000)\` with backtracking. Return \`(x, iterations)\`.

Compare the iteration counts from $(-1.2, 1)$. The difference is the whole case for curvature information.`,
starter:md`import numpy as np

def rosen(p):
    pass

def rosen_grad(p):
    pass

def rosen_hess(p):
    pass

def backtracking(f, g, x, d, alpha=1e-4, beta=0.5):
    pass

def newton(f, grad, hess, x0, tol=1e-10, max_iter=100):
    pass

def grad_descent(f, grad, x0, tol=1e-6, max_iter=200000):
    pass
`,
tests:md`import numpy as np
p = np.array([-1.2, 1.0])
assert abs(rosen(p) - 24.2) < 1e-12
num = np.array([(rosen(p + e) - rosen(p - e)) / 2e-6 for e in np.eye(2) * 1e-6])
assert np.allclose(rosen_grad(p), num, rtol=1e-6), "rosen_grad is wrong"
numH = np.array([(rosen_grad(p + e) - rosen_grad(p - e)) / 2e-6 for e in np.eye(2) * 1e-6])
assert np.allclose(rosen_hess(p), numH, rtol=1e-5), "rosen_hess is wrong"
x, k_newton = newton(rosen, rosen_grad, rosen_hess, p)
assert np.allclose(x, [1, 1], atol=1e-8), f"Newton ended at {x}"
assert k_newton <= 40, f"Newton took {k_newton} iterations"
x, k_gd = grad_descent(rosen, rosen_grad, p)
assert np.allclose(x, [1, 1], atol=1e-3), f"gradient descent ended at {x}"
assert k_gd > 20 * k_newton, "gradient descent should need far more iterations"
print(f"Newton: {k_newton} iterations; gradient descent: {k_gd} iterations")
print("all good")
`,
solution:md`import numpy as np

def rosen(p):
    x, y = p
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def rosen_grad(p):
    x, y = p
    return np.array([-2 * (1 - x) - 400 * x * (y - x ** 2), 200 * (y - x ** 2)])

def rosen_hess(p):
    x, y = p
    return np.array([[2 - 400 * (y - x ** 2) + 800 * x ** 2, -400 * x], [-400 * x, 200.0]])

def backtracking(f, g, x, d, alpha=1e-4, beta=0.5):
    t, fx, slope = 1.0, f(x), g @ d
    while f(x + t * d) > fx + alpha * t * slope:
        t *= beta
        if t < 1e-16:
            break
    return t

def newton(f, grad, hess, x0, tol=1e-10, max_iter=100):
    x = np.array(x0, dtype=float)
    for k in range(max_iter):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            return x, k
        d = -np.linalg.solve(hess(x), g)
        if g @ d >= 0:
            d = -g
        x = x + backtracking(f, g, x, d) * d
    return x, max_iter

def grad_descent(f, grad, x0, tol=1e-6, max_iter=200000):
    x = np.array(x0, dtype=float)
    for k in range(max_iter):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            return x, k
        x = x + backtracking(f, g, x, -g) * (-g)
    return x, max_iter
`}},
{id:"calc6",title:"Automatic differentiation: forward and reverse mode",
brief:md`
## Three ways to get a derivative

1. **Symbolic** differentiation manipulates formulas, the way a computer algebra system does. It's exact, but expressions swell: differentiating a product of $n$ factors produces $n$ terms, each with $n-1$ factors, and nested compositions repeat shared subexpressions exponentially. It also can't handle loops, branches or recursion.
2. **Numerical** differentiation uses finite differences. It's easy, but it carries truncation and rounding error, and a gradient in $n$ variables costs $O(n)$ function evaluations. It's fine for checking and useless for training.
3. **Automatic** differentiation (AD) applies the chain rule to the actual sequence of elementary operations a program executes. It's exact up to floating point, handles arbitrary control flow (it differentiates the path the program actually took), and in reverse mode it computes a full gradient for a small constant multiple of the cost of evaluating $f$.

AD is neither symbolic nor numerical. It never builds a formula for $f'$, and it never takes a limit. It evaluates derivatives *numerically at a point*, using *exact* local rules.

## The computational graph

Any program that evaluates $f(x)$ can be written as a sequence of elementary operations $v_i = \phi_i(v_{\text{parents}(i)})$, each with a known local derivative. This list is called the **evaluation trace** (or Wengert list). For $f(x_1, x_2) = x_1x_2 + \sin x_1$ at $(x_1, x_2) = (2, 3)$:

| Node | Definition | Value | Local partials |
|---|---|---|---|
| $v_1$ | $x_1$ | 2 | — |
| $v_2$ | $x_2$ | 3 | — |
| $v_3$ | $v_1v_2$ | 6 | $\partial v_3/\partial v_1 = v_2 = 3$, $\partial v_3/\partial v_2 = v_1 = 2$ |
| $v_4$ | $\sin v_1$ | $0.909$ | $\partial v_4/\partial v_1 = \cos v_1 = -0.416$ |
| $v_5$ | $v_3 + v_4$ | $6.909$ | $1, 1$ |

$v_1$ has two children, $v_3$ and $v_4$. That fan-out is where the "sum over paths" of the multivariable chain rule will show up.

## Forward mode: push tangents forward

Pick one input direction, say $x_1$. Carry alongside each value $v_i$ its **tangent** $\dot v_i = \partial v_i/\partial x_1$, computed in the same forward sweep:
$$\dot v_i = \sum_{p \in \text{parents}(i)}\frac{\partial\phi_i}{\partial v_p}\,\dot v_p.$$
In the example, seed $\dot v_1 = 1$ and $\dot v_2 = 0$. Then $\dot v_3 = 3\cdot1 + 2\cdot 0 = 3$, $\dot v_4 = -0.416$, and $\dot v_5 = 3 - 0.416 = 2.584$, which is $\partial f/\partial x_1 = x_2 + \cos x_1$. ✓

Elegantly, this is just arithmetic with **dual numbers** $a + b\varepsilon$, where $\varepsilon \ne 0$ but $\varepsilon^2 = 0$:
$$(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon,$$
which is the product rule for free. For any smooth $g$, Taylor's theorem gives $g(a + b\varepsilon) = g(a) + g'(a)\,b\,\varepsilon$ exactly, because every higher power of $\varepsilon$ vanishes. Overload the operators on a \`Dual\` class (DE 101 module 4) and *any* Python function built from them returns its own derivative. One forward pass yields one **Jacobian–vector product** $J\dot x$, one directional derivative. The full gradient of $f:\mathbb R^n\to\mathbb R$ needs $n$ passes.

:::check Evaluate $f(x) = x\sin x$ on the dual number $\pi + \varepsilon$. What do you get?
$(\pi + \varepsilon)\sin(\pi + \varepsilon) = (\pi + \varepsilon)(\sin\pi + \cos\pi\,\varepsilon) = (\pi + \varepsilon)(0 - \varepsilon) = -\pi\varepsilon - \varepsilon^2 = 0 - \pi\varepsilon$. So $f(\pi) = 0$ and $f'(\pi) = -\pi$. Check: $f'(x) = \sin x + x\cos x$, and at $\pi$ this is $0 - \pi$.
:::

## Reverse mode: pull adjoints backward

Run the program forward and record the trace. Then define the **adjoint** $\bar v_i = \partial f/\partial v_i$, the sensitivity of the *final output* to each intermediate value. Set $\bar v_{\text{out}} = 1$ and sweep backwards in reverse topological order:
$$\bar v_p \mathrel{+}= \bar v_i\,\frac{\partial\phi_i}{\partial v_p}\quad\text{for each parent } p \text{ of } i.$$
In the example: $\bar v_5 = 1$. Then $\bar v_3 = 1$ and $\bar v_4 = 1$. Node $v_4$ contributes $\bar v_1 \mathrel{+}= 1\cdot(-0.416)$. Node $v_3$ contributes $\bar v_1 \mathrel{+}= 1 \cdot 3$ and $\bar v_2 \mathrel{+}= 1\cdot 2$. Result: $\bar v_1 = 2.584$ and $\bar v_2 = 2$, the **whole gradient** from one backward pass.

The $\mathrel{+}=$ is essential. A value used in several places receives the **sum** of the gradients from every use, which is the multivariable chain rule's sum over paths. Overwriting instead of accumulating is the most common bug in hand-written autograd engines.

One backward pass yields one **vector–Jacobian product** $\bar y^\top J$, one row of the Jacobian. So the entire gradient of a scalar loss costs a single backward pass, whatever the value of $n$. This is the **cheap gradient principle**: for a scalar function, the gradient costs at most a small constant times as much as the function itself, about 4 to 5 times in Griewank's analysis and often about 2 to 3 in practice. Backpropagation (Rumelhart, Hinton and Williams, 1986) is reverse-mode AD on a neural network. It is the single most important algorithm in deep learning, and it was discovered several times before 1986, including by Linnainmaa in 1970.

:::pitfall Memory is the price
Reverse mode must keep every intermediate value from the forward pass that a local derivative needs: $v_2$ to differentiate $v_1v_2$, $v_1$ to differentiate $\sin v_1$. For a large network, these stored activations, not the weights, often dominate GPU memory. **Gradient checkpointing** stores only some activations and recomputes the rest during the backward pass. With $\sqrt L$ checkpoints in an $L$-layer network, memory drops from $O(L)$ to $O(\sqrt L)$ for about one extra forward pass of compute.
:::

## Which mode when

For $f:\mathbb R^n\to\mathbb R^m$, the full Jacobian costs about $n$ forward passes or about $m$ reverse passes.

- **Training** has a scalar loss and billions of parameters ($m = 1$, $n$ huge), so reverse mode wins by a factor of $n$.
- **Few inputs, many outputs**, such as the sensitivity of a whole simulated trajectory to 3 physical parameters, favour forward mode, which also needs no stored trace.
- **Mixing modes** gives cheap higher-order quantities. A Hessian–vector product $Hv$ is a forward-mode directional derivative of the reverse-mode gradient ("forward-over-reverse"), at the cost of a few gradients, without ever forming $H$. That's what makes Newton–CG, influence functions and sharpness measurements feasible for large models.

:::check In PyTorch, why does calling \`loss.backward()\` twice on the same graph raise an error by default, and what does \`retain_graph=True\` change?
By default the backward pass frees the stored intermediate values as soon as they've been used, to save memory. A second backward pass would need them again. \`retain_graph=True\` keeps them, at the cost of memory. Separately, gradients *accumulate* into \`.grad\` across calls, the same \`+=\` rule as in the adjoint sweep. That's why training loops call \`optimizer.zero_grad()\` before each step.
:::

## What you have built across DE 103

Linear approximation (module 1), integrals as expectations (module 2), Jacobians and the chain rule (module 3), matrix gradients (module 4), curvature and constrained optimisation (module 5), and now the algorithm that computes all of it automatically. Together these are the mathematical engine of deep learning. Every later course assumes you can derive a gradient by hand, check it numerically, and say what an autodiff system will compute and what it will cost.
`,
read:[
{min:150,t:"Baydin, Pearlmutter, Radul and Siskind, Automatic Differentiation in Machine Learning: a Survey, JMLR 18 (2018)",u:"https://arxiv.org/abs/1502.05767",req:true,note:"Sections 1–3 are essential: the evaluation trace, forward and reverse mode, and the complexity argument."},
{min:45,t:"Rumelhart, Hinton and Williams, Learning representations by back-propagating errors, Nature 323 (1986)",u:"https://www.nature.com/articles/323533a0",req:true,note:"Four pages that launched modern neural networks. Read it as a historical primary source."},
{min:30,t:"Christopher Olah, Calculus on Computational Graphs: Backpropagation (2015)",u:"https://colah.github.io/posts/2015-08-Backprop/",req:false,note:"The clearest short explanation of why reverse mode is efficient."},
{min:300,t:"Griewank and Walther, Evaluating Derivatives, 2nd ed. (SIAM, 2008), ch. 3–4",u:"https://epubs.siam.org/doi/book/10.1137/1.9780898717761",req:false,note:"The definitive monograph, including the formal cost bounds."}],
ex:[
{t:"num",q:md`Evaluate $f(x) = x^3$ on the dual number $2 + \varepsilon$. What is the coefficient of $\varepsilon$?`,a:12,tol:0,why:md`$(2 + \varepsilon)^3 = 8 + 3\cdot4\varepsilon + O(\varepsilon^2) = 8 + 12\varepsilon$, and $f'(2) = 12$.`},
{t:"num",q:md`$f(x, y) = xy + \sin x$. Compute $\partial f/\partial x$ at $(x, y) = (0, 2)$.`,a:3,tol:1e-9,why:md`In reverse mode, $\bar x$ collects two contributions, $y$ via the product and $\cos x$ via the sine: $2 + 1 = 3$.`},
{t:"mc",q:md`You need the full gradient of a scalar loss with respect to $10^8$ parameters. Compared with one evaluation of the loss, reverse-mode AD costs about:`,o:["A small constant multiple (a few times)","$10^8$ times as much",md`$\sqrt{10^8}$ times as much`,"The same, but with no memory overhead"],a:0,why:md`The cheap gradient principle. The overhead is memory for the stored forward pass, not time.`},
{t:"mc",q:md`For $f:\mathbb R^3\to\mathbb R^{1000}$, which mode computes the full Jacobian more cheaply?`,o:["Forward mode: 3 passes","Reverse mode: 1000 passes","Both cost the same","Neither; you must use finite differences"],a:0,why:md`Forward mode costs one pass per input, reverse mode one per output.`},
{t:"mc",q:md`In reverse-mode AD, a variable $v$ is used by two later operations. Its adjoint $\bar v$ is:`,o:["The sum of the contributions from both uses","The contribution from the last use only","The product of the two contributions","The average of the contributions"],a:0,why:md`Multivariable chain rule: sum over all paths. Forgetting to accumulate (using \`=\` instead of \`+=\`) is the classic autograd bug.`},
{t:"proof",q:md`Define dual-number arithmetic by $(a + b\varepsilon) + (c + d\varepsilon) = (a + c) + (b + d)\varepsilon$ and $(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon$. Prove by induction on the degree that for every polynomial $p$, $p(a + \varepsilon) = p(a) + p'(a)\varepsilon$.`,sol:md`It suffices to prove the claim for monomials $x^n$ and then use linearity: if it holds for $p$ and $q$ and scalars $\alpha, \beta$, then $(\alpha p + \beta q)(a + \varepsilon) = (\alpha p(a) + \beta q(a)) + (\alpha p'(a) + \beta q'(a))\varepsilon$, using the addition rule.

For monomials, induct on $n$. $n = 0$: $1 = 1 + 0\varepsilon$ ✓. $n = 1$: $a + \varepsilon = a + 1\cdot\varepsilon$ ✓. Step: assume $(a + \varepsilon)^n = a^n + na^{n-1}\varepsilon$. Then
$$(a + \varepsilon)^{n+1} = (a^n + na^{n-1}\varepsilon)(a + \varepsilon) = a^{n+1} + (a^n + na^n)\varepsilon = a^{n+1} + (n+1)a^n\varepsilon.$$
∎`}
],
lab:{title:"Lab: forward mode with dual numbers, reverse mode with a tape",pkgs:[],
prompt:md`1. A \`Dual\` class with fields \`val\` and \`der\`, supporting \`+\`, \`-\`, \`*\`, \`/\` (with plain numbers on either side, so define the reflected operators), and functions \`dsin(x)\`, \`dexp(x)\` and \`dlog(x)\` that accept a \`Dual\`. Then \`derivative(f, x)\` returns $f'(x)$ via one forward pass.
2. A reverse-mode \`Var\` class with \`value\` and \`grad\` (initially 0), supporting \`+\` and \`*\` (with plain numbers on either side), plus \`vsin(v)\` and \`vexp(v)\`. Each \`Var\` records its parents and local derivatives. \`v.backward()\` sets \`v.grad = 1\` and propagates adjoints to every ancestor in reverse topological order, **accumulating** with \`+=\`.

The tests use a function in which one variable is used several times.`,
starter:md`import math

class Dual:
    def __init__(self, val, der=0.0):
        self.val, self.der = val, der
    # arithmetic here

def dsin(x): pass
def dexp(x): pass
def dlog(x): pass

def derivative(f, x):
    pass


class Var:
    def __init__(self, value, parents=()):
        self.value = value
        self.grad = 0.0
        self.parents = parents   # tuple of (Var, local_derivative)
    # arithmetic here

    def backward(self):
        pass

def vsin(v): pass
def vexp(v): pass
`,
tests:md`import math
f = lambda x: x * x * x + 2 * x - 1 / x
assert abs(derivative(f, 2.0) - (3 * 4 + 2 + 1 / 4)) < 1e-12, "polynomial derivative"
g = lambda x: dexp(dsin(x)) * dlog(x)
true_g = lambda x: math.exp(math.sin(x)) * (math.cos(x) * math.log(x) + 1 / x)
assert abs(derivative(g, 1.3) - true_g(1.3)) < 1e-12, "composite derivative"
assert abs(derivative(lambda x: 3 - x / 2, 5.0) + 0.5) < 1e-12, "reflected ops"
x, y = Var(0.5), Var(-1.5)
z = x * y + vsin(x) * x + vexp(x * y) + 3 * x
z.backward()
ex = y.value + math.sin(0.5) + 0.5 * math.cos(0.5) + y.value * math.exp(0.5 * -1.5) + 3
ey = x.value + x.value * math.exp(0.5 * -1.5)
assert abs(x.grad - ex) < 1e-12, f"x.grad = {x.grad}, expected {ex}"
assert abs(y.grad - ey) < 1e-12, f"y.grad = {y.grad}, expected {ey}"
a = Var(3.0)
b = a * a
c = b * b + b
c.backward()
assert abs(a.grad - (4 * 27 + 6)) < 1e-12, "shared subexpression must be visited once, with accumulated adjoint"
print("all good")
`,
solution:md`import math

class Dual:
    def __init__(self, val, der=0.0):
        self.val, self.der = val, der
    @staticmethod
    def lift(o):
        return o if isinstance(o, Dual) else Dual(o, 0.0)
    def __add__(self, o):
        o = Dual.lift(o); return Dual(self.val + o.val, self.der + o.der)
    __radd__ = __add__
    def __sub__(self, o):
        o = Dual.lift(o); return Dual(self.val - o.val, self.der - o.der)
    def __rsub__(self, o):
        return Dual.lift(o) - self
    def __mul__(self, o):
        o = Dual.lift(o); return Dual(self.val * o.val, self.val * o.der + self.der * o.val)
    __rmul__ = __mul__
    def __truediv__(self, o):
        o = Dual.lift(o)
        return Dual(self.val / o.val, (self.der * o.val - self.val * o.der) / o.val ** 2)
    def __rtruediv__(self, o):
        return Dual.lift(o) / self

def dsin(x): return Dual(math.sin(x.val), math.cos(x.val) * x.der)
def dexp(x): e = math.exp(x.val); return Dual(e, e * x.der)
def dlog(x): return Dual(math.log(x.val), x.der / x.val)

def derivative(f, x):
    return f(Dual(x, 1.0)).der


class Var:
    def __init__(self, value, parents=()):
        self.value = value
        self.grad = 0.0
        self.parents = parents
    @staticmethod
    def lift(o):
        return o if isinstance(o, Var) else Var(o)
    def __add__(self, o):
        o = Var.lift(o); return Var(self.value + o.value, ((self, 1.0), (o, 1.0)))
    __radd__ = __add__
    def __mul__(self, o):
        o = Var.lift(o); return Var(self.value * o.value, ((self, o.value), (o, self.value)))
    __rmul__ = __mul__
    def backward(self):
        order, seen = [], set()
        def visit(v):
            if id(v) in seen:
                return
            seen.add(id(v))
            for p, _ in v.parents:
                visit(p)
            order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            for p, d in v.parents:
                p.grad += v.grad * d

def vsin(v): return Var(math.sin(v.value), ((v, math.cos(v.value)),))
def vexp(v): e = math.exp(v.value); return Var(e, ((v, e),))
`}}
],
exam:{intro:"Closed book. Show your working on paper; enter final answers. Pass at 80%.",problems:[
{t:"num",q:md`Compute $\dfrac{d}{dx}\left[\log(1 + e^{x})\right]$ at $x = 0$. (This function is called softplus.)`,a:0.5,tol:1e-9,why:md`The derivative is $e^x/(1 + e^x) = \sigma(x)$, the logistic sigmoid, which is $1/2$ at 0.`},
{t:"num",q:md`$\sigma(x) = 1/(1 + e^{-x})$. Express $\sigma'(x)$ in terms of $\sigma$ and evaluate the maximum value of $\sigma'$.`,a:0.25,tol:1e-9,why:md`$\sigma' = \sigma(1 - \sigma)$, maximised at $\sigma = 1/2$, giving $1/4$. A chain of $L$ sigmoid layers can therefore shrink gradients by up to $4^{-L}$: the vanishing gradient problem.`},
{t:"mc",q:md`$f(X) = \operatorname{tr}(AX)$ for square matrices. What is $\nabla_X f$?`,o:[md`$A^\top$`,"$A$",md`$X^\top A$`,md`$\operatorname{tr}(A)I$`],a:0,why:md`$df = \operatorname{tr}(A\,dX) = \langle A^\top, dX\rangle$, so the gradient is $A^\top$.`},
{t:"num",q:md`For logits $z = (\ln 3, 0)$ and true class 2 (the second), compute the second component of $\nabla_z L$ for softmax cross-entropy.`,a:-0.75,tol:1e-9,why:md`$p = (3/4, 1/4)$, $y = (0, 1)$, so $\nabla_zL = (0.75, -0.75)$.`},
{t:"num",q:md`One Newton step for $f(x) = x^4$ from $x_0 = 1$. What is $x_1$?`,a:2/3,tol:1e-9,why:md`$x_1 = x_0 - f'(x_0)/f''(x_0) = 1 - 4/12 = 2/3$. At this degenerate minimum ($f''(0) = 0$) Newton only converges linearly, with ratio $2/3$.`},
{t:"multi",q:md`Which statements about automatic differentiation are true? Select all that apply.`,o:["Reverse mode computes a vector–Jacobian product per pass","Forward mode can be implemented with dual numbers","AD suffers from truncation error like finite differences","Reverse mode must store (or recompute) intermediate values from the forward pass"],a:[0,1,3],why:md`AD is exact up to floating-point rounding; there is no step size and no truncation error.`},
{t:"num",q:md`Monte Carlo with $N = 10{,}000$ samples estimates an expectation with standard error $0.02$. About how many samples are needed for standard error $0.005$?`,a:160000,tol:0,why:md`The error scales as $N^{-1/2}$; quartering it requires $16\times$ the samples.`},
{t:"proof",q:md`Let $f:\mathbb R^n\to\mathbb R$ be differentiable, and let $x^*$ minimise $f$ subject to $a^\top x = c$ (with $a \ne 0$). Using the fact that every direction $d$ with $a^\top d = 0$ keeps you on the constraint, prove that $\nabla f(x^*) = \lambda a$ for some scalar $\lambda$.`,sol:md`For any $d$ with $a^\top d = 0$, the points $x^* + td$ satisfy the constraint for all $t$, so $\phi(t) = f(x^* + td)$ has a minimum at $t = 0$, giving $\phi'(0) = \nabla f(x^*)^\top d = 0$. Hence $\nabla f(x^*)$ is orthogonal to the subspace $a^\perp = \{d : a^\top d = 0\}$. The orthogonal complement of $a^\perp$ is the line spanned by $a$ (it has dimension $n - (n-1) = 1$ and contains $a$). Therefore $\nabla f(x^*) = \lambda a$. ∎`}
]},
project:{hours:10,title:"Optimisation landscapes, visualised",
brief:md`Build a small, well-documented laboratory for watching optimisers move on two-dimensional functions, and connect what you see to the Hessian.

**Requirements**

1. Implement plain gradient descent, gradient descent with momentum (heavy ball), Nesterov's accelerated gradient, and damped Newton with backtracking, all sharing one interface. Use your own derivative code: either hand-derived gradients checked with your gradient checker, or your reverse-mode \`Var\` from the lab.
2. Test functions: an ill-conditioned quadratic $\tfrac12x^\top\operatorname{diag}(1, \kappa)x$ for $\kappa \in \{1, 10, 100, 1000\}$; Rosenbrock; and a function with a saddle, such as $x^2 - y^2 + \tfrac14y^4$.
3. Produce contour plots with each optimiser's trajectory overlaid, and log-scale plots of $f(x_k) - f^*$ against iteration.
4. For the quadratic, measure the empirical convergence rate of gradient descent as a function of $\kappa$ and compare it with the theoretical rate $\frac{\kappa - 1}{\kappa + 1}$ at the optimal step size. Do the same for momentum with its optimal parameters, whose rate is $\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}$.
5. Start each method near the saddle point. Which escape, which get stuck, and why? Relate your answer to the eigenvalues of the Hessian there.

**Write-up (two to three pages)** with figures, ending with a paragraph on what these toy experiments do and do not tell you about training a neural network with $10^9$ parameters.`,
rubric:["Four optimisers implemented behind one interface, with gradients verified","Contour plots with trajectories for all test functions","Measured gradient-descent rate versus kappa matches theory","Momentum's square-root-of-kappa improvement demonstrated","Saddle-point behaviour explained in terms of Hessian eigenvalues","Write-up includes an honest discussion of what transfers to deep learning"]}
});
