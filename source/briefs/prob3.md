## Densities

A continuous random variable has a probability density function (PDF) $f \ge 0$ with $\int f = 1$ and
$$P(a \le X \le b) = \int_a^bf(x)\,dx.$$
A density is not a probability. $f(x)$ can exceed 1 (Uniform$(0, 0.1)$ has density 10), and $P(X = x) = 0$ for every single point. The right reading is $P(X \in [x, x + dx]) \approx f(x)\,dx$: probability per unit length. The CDF and the PDF are linked by $F' = f$.

| Distribution | Density | Mean | Variance |
|---|---|---|---|
| Uniform($a,b$) | $\frac{1}{b-a}$ on $[a,b]$ | $\frac{a+b}2$ | $\frac{(b-a)^2}{12}$ |
| Exponential($\lambda$) | $\lambda e^{-\lambda x}$, $x\ge0$ | $1/\lambda$ | $1/\lambda^2$ |
| Normal($\mu,\sigma^2$) | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/2\sigma^2}$ | $\mu$ | $\sigma^2$ |
| Beta($a, b$) | $\propto x^{a-1}(1-x)^{b-1}$ on $[0,1]$ | $\frac{a}{a+b}$ | $\frac{ab}{(a+b)^2(a+b+1)}$ |
| Gamma($a, \lambda$) | $\propto x^{a-1}e^{-\lambda x}$, $x \ge 0$ | $a/\lambda$ | $a/\lambda^2$ |

The exponential distribution is the unique continuous **memoryless** distribution:
$$P(X > s + t\mid X > s) = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(X > t).$$
A component with exponential lifetime that has survived 10 years is as good as new. That's realistic for radioactive atoms and unrealistic for hard drives, which wear out, and choosing a distribution is a modelling claim of exactly this kind.

## Universality of the uniform

**Theorem.** Let $F$ be a continuous, strictly increasing CDF and $U\sim\text{Unif}(0,1)$. Then $X = F^{-1}(U)$ has CDF $F$. Conversely, if $X$ has CDF $F$, then $F(X)\sim\text{Unif}(0,1)$.

The first half is this module's proof problem, and it is two lines. It's how random number generators turn uniform bits into any distribution with an invertible CDF (**inverse-transform sampling**). The second half is the **probability integral transform**, and it underlies calibration checks: if a model's predictive CDFs are correct, then the values $F(y_{\text{observed}})$ should look uniform, and a histogram of them that isn't flat diagnoses over- or under-confidence.

The **reparameterisation trick** of variational autoencoders is the same idea. Write a random variable as a *deterministic, differentiable* function of parameter-free noise, $z = \mu + \sigma\varepsilon$ with $\varepsilon\sim\mathcal N(0,1)$, so gradients can flow through $\mu$ and $\sigma$.

## The Gaussian, and why it is everywhere

Three independent reasons explain the Gaussian's ubiquity.

1. **Sums.** Sums of many small independent effects are approximately Gaussian, by the central limit theorem (module 4).
2. **Closure.** Affine maps of Gaussians are Gaussian, and so are marginals and conditionals of joint Gaussians. The algebra never leaves the family.
3. **Maximum entropy.** Among all distributions on $\mathbb R$ with a given mean and variance, the Gaussian has the largest entropy. It's the least committal choice consistent with two moments.

If $Z\sim\mathcal N(0,1)$ then $\mu + \sigma Z\sim\mathcal N(\mu,\sigma^2)$, so every Gaussian question reduces to the standard normal CDF $\Phi$. Keep these numbers in your head: $P(|Z| \le 1) \approx 0.683$, $P(|Z| \le 1.96) \approx 0.95$, $P(|Z| \le 3) \approx 0.997$. The tails decay like $e^{-z^2/2}$, extremely fast. A 6-sigma event under a Gaussian model has probability about $2\times10^{-9}$. When "6-sigma" events keep happening, as they do in financial returns, your model has the wrong tails.

### Box–Muller

$\Phi^{-1}$ has no closed form, so inverse-transform sampling is awkward for the Gaussian. Box and Muller found a way around it. Take two independent standard normals $(Z_1, Z_2)$ and write them in polar coordinates $(R, \Theta)$. The joint density $\frac1{2\pi}e^{-(z_1^2+z_2^2)/2}$ depends only on $r$, so $\Theta$ is uniform on $[0, 2\pi)$. The change of variables gives $R^2/2 \sim \text{Exponential}(1)$. Both of those are easy to sample from uniforms, which gives the lab's method:
$$Z_1 = \sqrt{-2\ln U_1}\cos(2\pi U_2),\qquad Z_2 = \sqrt{-2\ln U_1}\sin(2\pi U_2).$$

## Joint distributions

A pair $(X, Y)$ has a joint density $f(x,y)$. The **marginal** is $f_X(x) = \int f(x, y)\,dy$ (integrate out what you don't care about), and the **conditional** is $f_{Y\mid X}(y\mid x) = f(x,y)/f_X(x)$ (slice at $X = x$ and renormalise). Independence means $f(x,y) = f_X(x)f_Y(y)$ for all $x, y$.

Covariance measures *linear* association. The correlation $\rho = \operatorname{Cov}(X,Y)/(\sigma_X\sigma_Y)$ is its scale-free version, and $\rho \in [-1, 1]$ by Cauchy–Schwarz applied to the centred variables. Zero correlation does **not** imply independence. If $X\sim\mathcal N(0,1)$ and $Y = X^2$, then $\operatorname{Cov}(X, Y) = \mathbb E[X^3] = 0$, yet $Y$ is a deterministic function of $X$.

:::check $X$ and $Y$ are independent Uniform$(0, 1)$ variables. What is $P(X + Y \le 1.5)$?
The region $x + y > 1.5$ in the unit square is a triangle with legs $0.5$, so it has area $0.125$. The answer is $0.875$. With a joint uniform density, probabilities are areas, and drawing the picture is faster than integrating.
:::

## The multivariate Gaussian

$X\sim\mathcal N(\mu,\Sigma)$ in $\mathbb R^d$, with $\Sigma \succ 0$, has density
$$f(x) = \frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\Big(-\tfrac12(x-\mu)^\top\Sigma^{-1}(x-\mu)\Big).$$
The exponent is a quadratic form, so the level sets are ellipsoids with axes along the eigenvectors of $\Sigma$ and semi-axes proportional to $\sqrt{\lambda_i}$ (DE 102 module 5). The quantity $(x - \mu)^\top\Sigma^{-1}(x-\mu)$ is the squared **Mahalanobis distance**: distance measured in units of the data's own spread.

**Affine maps preserve it:** $AX + b\sim\mathcal N(A\mu + b,\ A\Sigma A^\top)$. Marginals are Gaussian (drop coordinates), and so are conditionals. Partition $x = (x_1, x_2)$, with blocks of $\mu$ and $\Sigma$ to match. Then
$$x_1\mid x_2 \sim \mathcal N\big(\mu_1 + \Sigma_{12}\Sigma_{22}^{-1}(x_2 - \mu_2),\ \ \Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}\big).$$
Two features deserve attention. The conditional mean is *linear* in the observation: Gaussian conditioning is linear regression. And the conditional covariance (a **Schur complement**) does *not* depend on the observed value $x_2$: you know in advance how much an observation will reduce your uncertainty. This one formula is the core of Gaussian process regression, the Kalman filter and linear-Gaussian latent variable models such as factor analysis and probabilistic PCA.

:::example Conditioning in two dimensions
For a standard bivariate normal with correlation $\rho$, the formula reduces to $X_1\mid X_2 = x \sim\mathcal N(\rho x,\ 1 - \rho^2)$. With $\rho = 0.8$, observing $X_2$ cuts the variance of $X_1$ from 1 to $0.36$, whatever value you observe. Galton's "regression to the mean" is the fact that $|\rho x| < |x|$: children of very tall parents are, on average, tall but less extreme.
:::

## Transformations

If $Y = g(X)$ with $g$ differentiable and strictly monotone, then
$$f_Y(y) = f_X(x)\left|\frac{dx}{dy}\right|,\qquad x = g^{-1}(y).$$
Mass is conserved, so density thins out where $g$ stretches. In several dimensions the factor becomes $|\det J_{g^{-1}}(y)|$, the change-of-variables formula from DE 103, now applied to densities. For a non-monotone $g$, sum over every preimage. For example, $Y = X^2$ with $X\sim\mathcal N(0,1)$ gives $f_Y(y) = \frac{1}{\sqrt{y}}\varphi(\sqrt y)$ for $y > 0$, the $\chi^2_1$ density.
