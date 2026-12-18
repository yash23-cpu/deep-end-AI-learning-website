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
