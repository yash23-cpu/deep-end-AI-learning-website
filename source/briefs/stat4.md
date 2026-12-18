## The model

DE 102 treated least squares as geometry. Now treat it as **inference**. The linear model is
$$y = X\beta + \varepsilon,\qquad X\in\mathbb R^{n\times p}\ \text{fixed, full column rank},\quad \mathbb E[\varepsilon] = 0,\quad \operatorname{Cov}(\varepsilon) = \sigma^2I.$$
Ordinary least squares gives $\hat\beta = (X^\top X)^{-1}X^\top y$. Substitute the model: $\hat\beta = \beta + (X^\top X)^{-1}X^\top\varepsilon$. Everything follows from that one line.

- **Unbiased:** $\mathbb E[\hat\beta] = \beta + (X^\top X)^{-1}X^\top\mathbb E[\varepsilon] = \beta$.
- **Covariance:** with $A = (X^\top X)^{-1}X^\top$, $\operatorname{Cov}(\hat\beta) = A\,\sigma^2I\,A^\top = \sigma^2(X^\top X)^{-1}$.
- **Estimating $\sigma^2$:** $\hat\sigma^2 = \frac{\|y - X\hat\beta\|^2}{n - p}$ is unbiased. The residual lives in the $(n-p)$-dimensional orthogonal complement of $C(X)$, so it has only $n-p$ "degrees of freedom" of noise, and dividing by $n$ would underestimate. This is the regression version of the $n-1$ in the sample variance.
- **Inference:** with Gaussian errors, $\hat\beta$ is exactly Gaussian, and $\frac{\hat\beta_j - \beta_j}{\widehat{\operatorname{se}}_j}\sim t_{n-p}$ with $\widehat{\operatorname{se}}_j = \hat\sigma\sqrt{[(X^\top X)^{-1}]_{jj}}$. That gives confidence intervals and tests for each coefficient. Without Gaussianity, the CLT makes this approximately right for large $n$.

**Gauss–Markov theorem.** Under these assumptions (no Gaussianity needed), OLS is the **best linear unbiased estimator** (BLUE). For any other estimator $\tilde\beta = Cy$ with $\mathbb E\tilde\beta = \beta$ for all $\beta$, the difference $\operatorname{Cov}(\tilde\beta) - \operatorname{Cov}(\hat\beta)$ is positive semidefinite.

*Proof sketch.* Unbiasedness for all $\beta$ forces $CX = I$. Write $C = A + D$, where $A$ is the OLS matrix. Then $DX = 0$, so $AD^\top = (X^\top X)^{-1}X^\top D^\top = 0$, the cross terms vanish, and $\operatorname{Cov}(\tilde\beta) = \sigma^2(AA^\top + DD^\top) \succeq \sigma^2AA^\top$. $\blacksquare$

:::example A standard error by hand
Fit $y = a + bx$ to $(0, 1), (1, 1), (2, 3), (3, 3)$. Here $\bar x = 1.5$, $\bar y = 2$, $S_{xx} = \sum(x_i - \bar x)^2 = 5$ and $S_{xy} = \sum(x_i-\bar x)(y_i - \bar y) = 4$. So $\hat b = 4/5 = 0.8$ and $\hat a = 2 - 0.8\cdot1.5 = 0.8$. The residuals are $(0.2, -0.6, 0.6, -0.2)$, with $\text{RSS} = 0.8$, so $\hat\sigma^2 = 0.8/(4-2) = 0.4$. Then $\operatorname{se}(\hat b) = \hat\sigma/\sqrt{S_{xx}} = \sqrt{0.4/5} \approx 0.283$. The 95% interval uses $t_2$, whose 97.5% quantile is $4.30$: $0.8 \pm 1.22$, which includes 0. With four points, even a visible trend isn't established.
:::

## Reading the covariance

$\operatorname{se}(\hat\beta_j)$ depends on $[(X^\top X)^{-1}]_{jj}$, and that entry explodes when column $j$ is nearly a linear combination of the others. Precisely, $[(X^\top X)^{-1}]_{jj} = \frac{1}{\|x_j\|^2(1 - R_j^2)}$ for centred columns, where $R_j^2$ is the $R^2$ from regressing $x_j$ on the other columns. The factor $1/(1 - R_j^2)$ is the **variance inflation factor**. **Multicollinearity** therefore inflates standard errors, and individual coefficients become unstable and uninterpretable, even while predictions stay accurate, since predictions depend only on the well-determined combinations. That's why "the coefficient on feature 7" is rarely meaningful in a model with many correlated features, and why "feature importance" read from raw coefficients is fragile.

$R^2 = 1 - \text{RSS}/\text{TSS}$ is the fraction of variance explained. It can never decrease when you add a feature, even pure noise, so it can't guide model selection by itself. Held-out error can.

:::pitfall Coefficients are not causal effects
$\hat\beta_j$ estimates how $\mathbb E[y]$ changes with $x_j$ *holding the other included features fixed* in the observed data. If a confounder is omitted, $\hat\beta_j$ absorbs its effect (**omitted-variable bias**). If you include a variable that is itself caused by the treatment, you can manufacture an effect from nothing. Regression answers predictive questions. Causal questions need a causal design or explicit causal assumptions.
:::

## Regularisation as shrinkage

Gauss–Markov is about **unbiased** estimators, and that's exactly its limitation. **Ridge regression**
$$\hat\beta_\lambda = \arg\min_\beta\|y - X\beta\|^2 + \lambda\|\beta\|^2 = (X^\top X + \lambda I)^{-1}X^\top y$$
is biased, but it is well-defined for every $\lambda > 0$, even when $p > n$, and for a suitable $\lambda$ it has strictly lower MSE than OLS whenever $\sigma^2 > 0$ (Hoerl and Kennard, 1970).

The SVD makes it transparent. With $X = UDV^\top$, OLS fits the component of $y$ along each $u_j$ and divides by $d_j$, while ridge multiplies that component by
$$\frac{d_j}{d_j^2 + \lambda}\quad\text{instead of}\quad\frac{1}{d_j}.$$
Equivalently, each fitted component is *shrunk* by the factor $\frac{d_j^2}{d_j^2 + \lambda}$. Directions in which the data vary a lot (large $d_j$) are barely touched. Directions the data barely inform (small $d_j$, which is where the variance explodes) are shrunk towards 0. The **effective degrees of freedom**, $\sum_j\frac{d_j^2}{d_j^2+\lambda}$, slide from $p$ at $\lambda = 0$ down to 0 as $\lambda\to\infty$.

The **lasso** ($\lambda\|\beta\|_1$) produces exact zeros, and hence feature selection, because the $\ell_1$ ball has corners on the axes. Both are MAP estimates: ridge under a Gaussian prior and lasso under a Laplace prior (DE 104 module 5).

:::check In ridge regression with $\lambda = 10$, a direction with singular value $d = 1$ is shrunk by what factor? One with $d = 30$?
$1/(1 + 10) \approx 0.09$, so it's almost eliminated. $900/910 \approx 0.99$, so it's almost untouched. Ridge is a soft, data-adaptive version of truncating small singular values.
:::

## Choosing $\lambda$: cross-validation

Split the data into $K$ folds. For each candidate $\lambda$, fit on $K-1$ folds, measure the error on the held-out fold, and average across folds. Pick the $\lambda$ with the lowest average error, then refit on all the data. $K = 5$ or $10$ is standard, and it trades bias (each fit uses less data) against variance and compute. Search $\lambda$ on a **log grid**, such as $10^{-4}$ to $10^{4}$, because its effect is multiplicative.

Two rules are not optional.

1. Every data-dependent preprocessing step (standardisation, feature selection, imputation, PCA) must be **fitted inside each training fold** and then applied to the held-out fold. Fitting it on all the data first leaks held-out information into training. A pipeline that selects the 100 features most correlated with $y$ on the full dataset, then cross-validates, can show excellent accuracy on pure noise.
2. The CV error of the *selected* $\lambda$ is optimistically biased, because you took a minimum over noisy estimates. A final untouched test set, or nested cross-validation, is still needed to report performance honestly.

> In modern overparameterised regimes ($p > n$), the minimum-norm interpolating solution can generalise well, and test error can *decrease* as $p$ grows past $n$. This is **double descent**. Ridge with $\lambda\to0^+$ converges to exactly that minimum-norm solution, the same one gradient descent from zero finds (DE 102 module 2). The classical U-shaped bias–variance curve is the left half of a larger picture.
