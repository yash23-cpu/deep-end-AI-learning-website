## The supervised learning problem

You are given $n$ examples $(x_i, y_i)$ drawn independently from an unknown distribution $\mathcal D$, and you want a function $f$ whose **risk** $R(f) = \mathbb E_{(x, y)\sim\mathcal D}[\ell(f(x), y)]$ is small for some loss $\ell$. You cannot compute $R$, because you don't know $\mathcal D$, so you minimise the **empirical risk** instead,
$$\hat R(f) = \frac1n\sum_{i=1}^n\ell(f(x_i), y_i),$$
over a **hypothesis class** $\mathcal F$ that you choose in advance. This is **empirical risk minimisation** (ERM), and almost everything in this course, and in deep learning, is a variation on it. The central tension is already visible: $\hat R$ is an estimate of $R$ computed from the same data you optimised on, so it is biased downward, and the richer $\mathcal F$ is, the worse that bias gets. Module 7 quantifies this. Modules 1 and 6 teach you to manage it in practice.

## Least squares

For regression with squared loss and linear functions $f(x) = w^\top x$, ERM is **ordinary least squares**: minimise $\|y - Xw\|^2$, where the rows of the $n\times d$ matrix $X$ are the inputs. The gradient is $-2X^\top(y - Xw)$, and setting it to zero gives the **normal equations**
$$X^\top X\hat w = X^\top y.$$
Geometrically, $X\hat w$ is the orthogonal projection of $y$ onto the column space of $X$: the residual $y - X\hat w$ is perpendicular to every feature. Probabilistically (CS229, chapter 1), least squares is maximum likelihood under Gaussian noise $y = w^\top x + \varepsilon$, $\varepsilon\sim\mathcal N(0, \sigma^2)$.

"Linear" means linear in $w$, not in $x$. Replacing $x$ by features $\phi(x)$, such as the polynomials $x, x^2, \ldots, x^d$, gives curved fits with exactly the same algebra.

:::pitfall Never invert $X^\top X$ explicitly
Forming $X^\top X$ squares the condition number of $X$ (DE 102), so if $X$ has condition number $10^6$, the normal equations have $10^{12}$ and lose about twelve digits. Solve least squares with a QR decomposition or the SVD, which is what `np.linalg.lstsq` does. With polynomial features the columns $x^9$ and $x^{10}$ are nearly parallel on $[-1, 1]$, and this matters immediately.
:::

## Overfitting and the bias–variance decomposition

Fit a degree-12 polynomial to 40 noisy points and the training error is tiny, while the curve oscillates wildly between the points. The model has learned the noise. To see why this happens, fix a test input $x$, and think of the fitted function $\hat f$ as random, because it depends on the random training set. With $y = f(x) + \varepsilon$ and noise variance $\sigma^2$,
$$\mathbb E\big[(y - \hat f(x))^2\big] = \underbrace{\big(f(x) - \mathbb E\hat f(x)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\hat f(x)}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}.$$
(Expand the square around $\mathbb E\hat f(x)$; the cross terms vanish because the test noise is independent of the training set.) Simple models have high bias: they cannot represent $f$. Flexible models have high variance: they change a lot from one training set to the next. The noise term is a floor that no model can beat.

:::check A model's squared bias is 0.04 and its variance is 0.09 at a point where the noise variance is 0.25. What is the expected squared error there, and which term could a better model reduce?
$0.04 + 0.09 + 0.25 = 0.38$. Better models can only attack the first two terms: $0.25$ is irreducible.
:::

## Regularisation

Rather than restricting the class, you can penalise complexity within it. **Ridge regression** minimises
$$\|y - Xw\|^2 + \lambda\|w\|^2,\qquad\hat w = (X^\top X + \lambda I)^{-1}X^\top y.$$
The matrix $X^\top X + \lambda I$ is positive definite for every $\lambda > 0$, so the solution is unique and stable even when $d > n$. In the SVD $X = U\Sigma V^\top$, ridge shrinks the component along the $j$-th singular direction by the factor $\sigma_j^2/(\sigma_j^2 + \lambda)$: directions in which the data say little (small $\sigma_j$) are shrunk the most. Ridge is also the MAP estimate under a Gaussian prior on $w$, with $\lambda = \sigma^2/\tau^2$, as the proof exercise shows.

The **lasso** replaces $\|w\|^2$ by $\|w\|_1$. The corners of the $\ell_1$ ball make exact zeros likely, so the lasso selects features; it is the MAP estimate under a Laplace prior and is solved by the proximal methods of DE 202.

Two practical details matter. First, **don't penalise the intercept**: shrinking it toward zero would make predictions depend on where the origin of $y$ happens to be. Centre $X$ and $y$, solve without an intercept, and recover $b = \bar y - \bar x^\top w$. Second, ridge is not scale-invariant, so **standardise** features before penalising them equally.

## Choosing λ: cross-validation

The training error always prefers $\lambda = 0$. To choose $\lambda$ honestly, estimate the risk on data the model didn't see. **$k$-fold cross-validation** splits the data into $k$ folds, trains on $k - 1$ of them, measures the error on the held-out fold, and averages over the $k$ choices. Five or ten folds is standard. Leave-one-out ($k = n$) is nearly unbiased but has high variance, and for linear smoothers it is free: with hat matrix $H = X(X^\top X + \lambda I)^{-1}X^\top$, the leave-one-out residual is $(y_i - \hat y_i)/(1 - H_{ii})$.

:::example Regularisation in action
Fit degree-12 polynomials to 40 noisy samples of $\sin3x$ on $[-1, 1]$. With $\lambda = 10^{-9}$, cross-validated error is high because the fit oscillates; with $\lambda = 10^3$ it is high because the fit is nearly flat. Somewhere around $\lambda = 10^{-3}$ the curve is smooth and close to the truth. The lab checks that your cross-validation finds this.
:::

## Why this still matters

Large neural networks are regularised too, by weight decay (ridge on every weight), early stopping (which for linear models behaves much like ridge), data augmentation and dropout. And module 7 shows that very large models break the classical U-shaped bias–variance picture in a way that this module's tools let you reproduce: double descent.

## In the lab

You will implement least squares, ridge with an unpenalised intercept, $k$-fold cross-validation, and a simulation that measures bias and variance directly by refitting on 200 fresh training sets. The tests check that strong regularisation cuts variance at least fivefold while raising bias.
