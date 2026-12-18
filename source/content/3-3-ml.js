DE.course({
id:"ml",code:"DE 303",zone:3,order:3,title:"Machine Learning",
tagline:"Supervised and unsupervised learning from first principles: linear models, kernels, trees and ensembles, clustering and PCA, rigorous evaluation, and the theory of generalisation.",
modeled:[["Stanford CS229 Machine Learning","https://cs229.stanford.edu/"],["CMU 10-701 Introduction to Machine Learning","https://www.cs.cmu.edu/~10701/"]],
texts:[["Hastie, Tibshirani and Friedman, The Elements of Statistical Learning (free PDF)","https://hastie.su.domains/ElemStatLearn/"],["Stanford CS229 lecture notes (free PDF)","https://cs229.stanford.edu/main_notes.pdf"],["Shalev-Shwartz and Ben-David, Understanding Machine Learning (free PDF)","https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/"],["James, Witten, Hastie and Tibshirani, An Introduction to Statistical Learning (free PDF)","https://www.statlearning.com/"]],
prereq:["stat","opt"],
intro:md`Machine learning is the study of algorithms that improve with data. Before deep learning, the field had already worked out most of what matters: how to fit a model, how to stop it fitting noise, how to tell whether it works, and why it should work at all. Every one of those lessons still applies to a trillion-parameter language model, and gradient-boosted trees still win most tabular problems.

The course follows Stanford's CS229, with *The Elements of Statistical Learning* as the main text and Shalev-Shwartz and Ben-David for theory. It assumes DE 201 Statistical Inference and DE 202 Optimization: you will use maximum likelihood, the bootstrap, convexity and gradient methods constantly.

**Format.** Seven modules, each with a lab you implement in NumPy from scratch and that is tested against exact answers: ridge and cross-validation, logistic and softmax regression with gradient checks, the SVM dual with its KKT conditions, AdaBoost and gradient boosting, k-means++ and PCA, the metrics and the wrong way to cross-validate, and double descent.`,
modules:[
{id:"ml1",title:"Supervised learning, least squares and regularisation",
brief:md`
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
Forming $X^\top X$ squares the condition number of $X$ (DE 102), so if $X$ has condition number $10^6$, the normal equations have $10^{12}$ and lose about twelve digits. Solve least squares with a QR decomposition or the SVD, which is what \`np.linalg.lstsq\` does. With polynomial features the columns $x^9$ and $x^{10}$ are nearly parallel on $[-1, 1]$, and this matters immediately.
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
`,
read:[
{min:180,t:"Stanford CS229 lecture notes, ch. 1 (linear regression, the normal equations, the probabilistic interpretation)",u:"https://cs229.stanford.edu/main_notes.pdf",req:true},
{min:240,t:"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, ch. 2 and sections 3.1–3.4 (overview of supervised learning; linear methods, ridge and lasso)",u:"https://hastie.su.domains/ElemStatLearn/",req:true},
{min:120,t:"James, Witten, Hastie and Tibshirani, An Introduction to Statistical Learning, ch. 5–6 (resampling; regularisation)",u:"https://www.statlearning.com/",req:true,note:"The gentler companion to ESL. Read it first if ESL's notation slows you down."},
{min:60,t:"Domingos, A Few Useful Things to Know About Machine Learning (2012)",u:"https://doi.org/10.1145/2347736.2347755",req:false},
{min:120,t:"Bishop, Pattern Recognition and Machine Learning, sections 1.1, 3.1–3.2 (curve fitting; the bias–variance decomposition)",u:"https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/",req:false}],
ex:[
{t:"num",q:md`Fit $y = a + bx$ by least squares to the points $(0, 0)$, $(1, 1)$, $(2, 1)$ and $(3, 3)$. What is the slope $b$?`,a:0.9,tol:1e-9,why:md`$b = \sum(x_i - \bar x)(y_i - \bar y)/\sum(x_i - \bar x)^2 = 4.5/5 = 0.9$.`},
{t:"num",q:md`One-dimensional ridge regression without an intercept has $\sum x_i^2 = 10$ and $\sum x_iy_i = 8$. What is $\hat w$ when $\lambda = 6$?`,a:0.5,tol:1e-9,why:md`$\hat w = \sum x_iy_i/(\sum x_i^2 + \lambda) = 8/16$. Least squares would give $0.8$: ridge shrinks toward zero.`},
{t:"mc",q:md`As the ridge penalty $\lambda$ increases from 0, what typically happens?`,o:["Bias rises and variance falls","Bias falls and variance rises","Both fall","Both rise"],a:0,why:md`Shrinkage makes the fit less sensitive to the particular sample (lower variance) at the price of pulling it away from the truth (higher bias).`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`Ridge regression has a unique solution for every $\lambda > 0$, even when $d > n$`,"The lasso can set coefficients exactly to zero","Adding a feature to a least-squares model never increases the training error","Ridge regression gives the same predictions if you rescale a feature","Leave-one-out cross-validation for least squares needs n separate fits"],a:[0,1,2],why:md`$X^\top X + \lambda I$ is positive definite. Ridge penalises all coefficients equally, so it is not scale-invariant: standardise features first. For linear smoothers, LOOCV has a closed form using the diagonal of the hat matrix.`},
{t:"num",q:md`At a test point, a model's squared bias is 0.04 and its variance is 0.09, and the noise variance is 0.25. What is the expected squared prediction error?`,a:0.38,tol:1e-9,why:md`Bias squared plus variance plus irreducible noise: $0.04 + 0.09 + 0.25$.`},
{t:"proof",q:md`Assume $y_i = w^\top x_i + \varepsilon_i$ with $\varepsilon_i\sim\mathcal N(0, \sigma^2)$ independent, and a prior $w\sim\mathcal N(0, \tau^2I)$. Prove that the maximum a posteriori estimate of $w$ is the ridge estimate with $\lambda = \sigma^2/\tau^2$.`,sol:md`By Bayes' rule, $\log p(w\mid\mathcal D) = \log p(\mathcal D\mid w) + \log p(w) + \text{const}$, and
$$\log p(w\mid\mathcal D) = -\frac1{2\sigma^2}\sum_i(y_i - w^\top x_i)^2 - \frac1{2\tau^2}\|w\|^2 + \text{const}.$$
Multiplying by $-2\sigma^2$ (which turns maximisation into minimisation and does not move the optimum), the MAP estimate minimises
$$\sum_i(y_i - w^\top x_i)^2 + \frac{\sigma^2}{\tau^2}\|w\|^2,$$
which is the ridge objective with $\lambda = \sigma^2/\tau^2$. Setting the gradient to zero gives $\hat w = (X^\top X + \lambda I)^{-1}X^\top y$. A Laplace prior gives the lasso in the same way. ∎`}
],
lab:{title:"Lab: least squares, ridge, cross-validation and the bias–variance trade-off",pkgs:["numpy"],
prompt:md`1. \`poly_features(x, d)\`: an $n\times d$ array with columns $x, x^2, \ldots, x^d$.
2. \`ols(X, y)\`: least-squares weights (use \`np.linalg.lstsq\`, not an explicit inverse).
3. \`ridge(X, y, lam)\`: return \`(b, w)\`, where the intercept \`b\` is **not** penalised. Centre \`X\` and \`y\`, solve the penalised normal equations, then recover \`b\`.
4. \`kfold_cv_mse(X, y, lam, k, seed)\`: shuffle with \`np.random.default_rng(seed).permutation\`, split with \`np.array_split\`, and return the mean of the \`k\` fold mean squared errors.
5. \`bias_variance(f, x_test, n, sigma, d, lam, trials, seed)\`: for each trial, draw \`n\` inputs uniformly from $[-1, 1]$ and noisy targets $f(x) + \sigma\varepsilon$, fit ridge on degree-\`d\` polynomial features, and predict at \`x_test\`. Return \`(bias2, variance)\`, each averaged over the test points.`,
starter:md`import numpy as np

def poly_features(x, d):
    pass

def ols(X, y):
    pass

def ridge(X, y, lam):
    pass

def kfold_cv_mse(X, y, lam, k, seed):
    pass

def bias_variance(f, x_test, n, sigma, d, lam, trials, seed):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(50, 4)); wt = np.array([1.0, -2.0, 0.5, 3.0])
assert np.allclose(ols(X, X @ wt), wt), "ols should recover noiseless weights"
assert poly_features([2.0, 3.0], 3).tolist() == [[2, 4, 8], [3, 9, 27]], "poly_features: columns x, x^2, ..., x^d"
y = X @ wt + 4.0 + 0.1 * rng.normal(size=50)
b0, w0 = ridge(X, y, 0.0)
assert np.allclose(ols(np.hstack([np.ones((50, 1)), X]), y), np.r_[b0, w0]), "ridge with lam = 0 should equal least squares with an intercept"
norms = [np.linalg.norm(ridge(X, y, l)[1]) for l in (0.0, 1.0, 10.0, 100.0)]
assert all(a > b for a, b in zip(norms, norms[1:])), "the weight norm should shrink as lam grows"
bh, wh = ridge(X, y, 1e9)
assert np.allclose(wh, 0, atol=1e-5) and abs(bh - y.mean()) < 1e-4, "the intercept must not be penalised: huge lam gives w = 0 and b = mean(y)"
f = lambda x: np.sin(3 * x)
x = rng.uniform(-1, 1, 40); yy = f(x) + 0.3 * rng.normal(size=40)
P = poly_features(x, 12)
cv = {l: kfold_cv_mse(P, yy, l, 5, 1) for l in (1e-9, 1e-3, 1e3)}
assert cv[1e-3] < cv[1e-9] and cv[1e-3] < cv[1e3], f"moderate regularisation should win cross-validation: {cv}"
assert abs(kfold_cv_mse(P, yy, 1e-3, 5, 1) - cv[1e-3]) < 1e-12, "use the seed so results are reproducible"
xt = np.linspace(-0.9, 0.9, 25)
b_lo, v_lo = bias_variance(f, xt, 30, 0.3, 10, 1e-6, 200, 2)
b_hi, v_hi = bias_variance(f, xt, 30, 0.3, 10, 10.0, 200, 2)
assert v_hi < v_lo / 5, f"strong regularisation should cut variance: {v_lo} vs {v_hi}"
assert b_hi > b_lo * 5, f"strong regularisation should raise bias: {b_lo} vs {b_hi}"
print("all good")
`,
solution:md`import numpy as np

def poly_features(x, d):
    x = np.asarray(x, float)
    return np.stack([x ** k for k in range(1, d + 1)], axis=1)

def ols(X, y):
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return w

def ridge(X, y, lam):
    xm = X.mean(axis=0)
    ym = y.mean()
    Xc = X - xm
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    b = ym - xm @ w
    return b, w

def kfold_cv_mse(X, y, lam, k, seed):
    idx = np.random.default_rng(seed).permutation(len(y))
    errs = []
    for test in np.array_split(idx, k):
        train = np.setdiff1d(idx, test)
        b, w = ridge(X[train], y[train], lam)
        errs.append(np.mean((y[test] - b - X[test] @ w) ** 2))
    return float(np.mean(errs))

def bias_variance(f, x_test, n, sigma, d, lam, trials, seed):
    rng = np.random.default_rng(seed)
    Pt = poly_features(x_test, d)
    preds = np.empty((trials, len(x_test)))
    for t in range(trials):
        x = rng.uniform(-1, 1, n)
        y = f(x) + sigma * rng.normal(size=n)
        b, w = ridge(poly_features(x, d), y, lam)
        preds[t] = b + Pt @ w
    mean = preds.mean(axis=0)
    bias2 = float(np.mean((mean - f(x_test)) ** 2))
    var = float(np.mean(preds.var(axis=0)))
    return bias2, var
`}},
{id:"ml2",title:"Linear classification: logistic regression and generative classifiers",
brief:md`
## From regression to classification

Now $y$ takes one of finitely many values. You could run least squares on 0/1 labels, but its predictions leave $[0, 1]$, and a few far-away points can drag the boundary badly. The better idea is to model the **probability** of each class and fit it by maximum likelihood. There are two ways to do that, and the contrast between them is one of the oldest lessons in machine learning.

- **Discriminative** models learn $p(y\mid x)$ directly. Logistic regression is the canonical example.
- **Generative** models learn $p(x\mid y)$ and $p(y)$, then classify with Bayes' rule. Naive Bayes and Gaussian discriminant analysis are the canonical examples.

## Logistic regression

Model the log-odds as linear: $\log\frac{p(y = 1\mid x)}{p(y = 0\mid x)} = w^\top x$, so that
$$p(y = 1\mid x) = \sigma(w^\top x),\qquad\sigma(z) = \frac1{1 + e^{-z}}.$$
The negative log-likelihood of the data, averaged over examples, is the **log-loss** or **cross-entropy**:
$$\ell(w) = \frac1n\sum_i\big[\log(1 + e^{z_i}) - y_iz_i\big],\qquad z_i = w^\top x_i.$$
Its gradient has the same shape as least squares' gradient, $\frac1nX^\top(p - y)$, with predicted probabilities $p$ in place of predictions. Its Hessian $\frac1nX^\top SX$, with $S = \operatorname{diag}(p_i(1 - p_i))$, is positive semidefinite, so $\ell$ is convex (the proof exercise) and any local minimum is global. **Newton's method** converges in a handful of iterations; because each step solves a weighted least-squares problem, statisticians call it **iteratively reweighted least squares**.

In DE 204 terms, the log-loss is the cross-entropy between the labels and the model's predictions, measured in nats. That is exactly the loss used to train every language model, one token at a time.

:::pitfall Separable data and runaway weights
If some $w$ separates the classes perfectly, then $cw$ for larger and larger $c$ drives the loss toward zero, and there is no finite minimiser: gradient descent sends $\|w\|\to\infty$. Add an $\ell_2$ penalty $\frac\lambda2\|w\|^2$ (it is almost always worth having) and the optimum becomes finite and unique. The lab checks this on separable data.
:::

:::pitfall Numerical stability
$\log(1 + e^z)$ overflows for $z$ around 710 in double precision. Use \`np.logaddexp(0, z)\`, and compute $\sigma$ separately for positive and negative inputs so that you never evaluate $e^{\text{large}}$.
:::

## Many classes: softmax regression

With $K$ classes, give each class a weight vector $w_k$ (the columns of a $d\times K$ matrix $W$) and set
$$p(y = k\mid x) = \frac{e^{w_k^\top x}}{\sum_je^{w_j^\top x}}.$$
The cross-entropy loss has gradient $\frac1nX^\top(P - Y)$, where $P$ holds the predicted probabilities and $Y$ the one-hot labels. Adding the same vector to every column of $W$ changes nothing, so the parameters are redundant; regularisation picks a unique representative. Compute the normaliser with the **log-sum-exp trick**, subtracting the row maximum before exponentiating. The final layer of an image classifier or a language model is exactly this model, applied to learned features.

:::check Why should you check a hand-derived gradient against finite differences before trusting it?
A wrong gradient often still decreases the loss for a while, so training "works" but converges to the wrong place. The central difference $(\ell(w + he_j) - \ell(w - he_j))/2h$ has error $O(h^2)$; with $h\approx10^{-6}$, an analytic gradient should agree to about six or more digits. The lab does this check for both of your gradients.
:::

## Generative classifiers

**Gaussian discriminant analysis** models each class as a Gaussian, $x\mid y = k\sim\mathcal N(\mu_k, \Sigma_k)$, with prior $\pi_k$, estimated by class means, covariances and frequencies. Classify by the largest $\log\pi_k + \log\mathcal N(x; \mu_k, \Sigma_k)$. With a shared covariance $\Sigma$, the quadratic terms $x^\top\Sigma^{-1}x$ cancel between classes and the boundary is linear: this is **linear discriminant analysis**. With separate covariances, the boundary is quadratic.

**Naive Bayes** assumes the features are independent given the class, so $p(x\mid y) = \prod_jp(x_j\mid y)$. With Gaussian features this is GDA with diagonal covariances; with word counts it is the classic spam filter. The assumption is almost always false, yet naive Bayes often classifies well, because a ranking can be right even when the probabilities are badly miscalibrated.

:::example The Bayes boundary moves away from the likely class
Two unit-variance Gaussians at 0 and 4 with equal priors meet halfway, at 2. If class 0 has prior 0.8, the boundary is where $\ln0.8 - x^2/2 = \ln0.2 - (x - 4)^2/2$, which is $x = 2 + \ln4/4\approx2.35$. More of the line goes to the more probable class.
:::

## Generative or discriminative?

Here's the connection: if the class-conditional densities are Gaussian with a shared covariance, then $p(y\mid x)$ is exactly logistic. So logistic regression assumes less, and is more robust when the Gaussian model is wrong. Ng and Jordan (2001) made the trade-off precise: generative models approach their (higher) asymptotic error with far fewer examples, roughly $O(\log d)$ against $O(d)$, so naive Bayes can win with little data and logistic regression wins with a lot. The same tension returns in the Abyssal zone, where generative models of images and text (DE 405) are trained for their own sake.

## In the lab

You will implement a stable sigmoid, the logistic loss and gradient with a finite-difference check, Newton's method, softmax regression trained by gradient descent, and Gaussian naive Bayes. The softmax and naive Bayes models must each classify three Gaussian blobs with over 95% accuracy.
`,
read:[
{min:150,t:"Stanford CS229 lecture notes, ch. 2–4 (classification and logistic regression, generalised linear models, generative learning algorithms)",u:"https://cs229.stanford.edu/main_notes.pdf",req:true},
{min:180,t:"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, ch. 4 (linear methods for classification)",u:"https://hastie.su.domains/ElemStatLearn/",req:true},
{min:60,t:"Ng and Jordan, On Discriminative vs. Generative Classifiers: A comparison of logistic regression and naive Bayes (NeurIPS 2001)",u:"https://papers.nips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html",req:true},
{min:150,t:"Murphy, Probabilistic Machine Learning: An Introduction, ch. 9–10 (linear discriminant analysis; logistic regression)",u:"https://probml.github.io/pml-book/book1.html",req:false}],
ex:[
{t:"num",q:md`A logistic regression model has bias $-1$ and weight $2$ on its single feature. What probability does it assign to the positive class at $x = 1$? (4 decimal places)`,a:0.731059,tol:2e-4,why:md`$\sigma(-1 + 2) = \sigma(1) = 1/(1 + e^{-1})\approx0.7311$.`},
{t:"num",q:md`The model predicts $0.8$ for an example whose label is positive. What is its log-loss in nats? (4 decimal places)`,a:0.223144,tol:2e-4,why:md`$-\ln0.8\approx0.2231$. Predicting $0.8$ for a negative example would cost $-\ln0.2\approx1.609$.`},
{t:"mc",q:md`Unregularised logistic regression is trained by gradient descent on linearly separable data. What happens?`,o:["The weights grow without bound while the loss approaches zero","It converges to the maximum-margin separator in finitely many steps","It converges to a finite minimiser","The loss increases"],a:0,why:md`Scaling up any separating $w$ lowers the loss, so no finite minimiser exists. (Soudry et al., 2018, showed that the direction of $w$ converges to the max-margin direction, but the norm diverges.) Regularisation restores a finite optimum.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The mean logistic loss is convex in the weights",md`Its gradient is $X^\top(p - y)/n$, where $p$ holds the predicted probabilities`,"Naive Bayes assumes the features are independent given the class","Gaussian discriminant analysis with a shared covariance matrix has a quadratic decision boundary","Adding the same vector to every class's weights leaves softmax probabilities unchanged"],a:[0,1,2,4],why:md`With a shared covariance the quadratic terms cancel and the boundary is linear (LDA); separate covariances give QDA's quadratic boundary.`},
{t:"num",q:md`One-dimensional Gaussian classes with unit variance: class A has mean 0 and prior 0.8, class B has mean 4 and prior 0.2. Where is the Bayes decision boundary? (3 decimal places)`,a:2.346574,tol:1e-3,why:md`Set $\ln0.8 - x^2/2 = \ln0.2 - (x - 4)^2/2$. Then $-4x + 8 = -\ln4$, so $x = (8 + \ln4)/4\approx2.347$. The boundary moves away from the more probable class.`},
{t:"proof",q:md`Let $\ell(w) = \frac1n\sum_i\big[\log(1 + e^{z_i}) - y_iz_i\big]$ with $z_i = w^\top x_i$ and $y_i\in\{0, 1\}$. Derive its gradient and Hessian, and prove that $\ell$ is convex.`,sol:md`For one term, $\frac{d}{dz}\big[\log(1 + e^z) - yz\big] = \frac{e^z}{1 + e^z} - y = \sigma(z) - y$, and $\nabla_wz_i = x_i$. By the chain rule,
$$\nabla\ell(w) = \frac1n\sum_i(\sigma(z_i) - y_i)x_i = \frac1nX^\top(p - y).$$
Differentiating again, using $\sigma'(z) = \sigma(z)(1 - \sigma(z))$,
$$\nabla^2\ell(w) = \frac1n\sum_i\sigma(z_i)(1 - \sigma(z_i))x_ix_i^\top = \frac1nX^\top SX,$$
where $S$ is diagonal with entries $p_i(1 - p_i)\in(0, \tfrac14]$. For any $v$, $v^\top X^\top SXv = \sum_iS_{ii}(x_i^\top v)^2\ge0$, so the Hessian is positive semidefinite everywhere and $\ell$ is convex. Newton's method on $\ell$ is iteratively reweighted least squares. ∎`}
],
lab:{title:"Lab: logistic regression, softmax and naive Bayes",pkgs:["numpy"],
prompt:md`Labels are \`0/1\` for binary problems and \`0..K-1\` for multiclass. Bias terms are columns of ones already in \`X\`.

1. \`sigmoid(z)\`: numerically stable for large positive and negative inputs.
2. \`logistic_loss_grad(w, X, y, lam)\`: return \`(loss, grad)\` for the mean log-loss plus $\tfrac\lambda2\|w\|^2$. Use \`np.logaddexp\`.
3. \`logistic_newton(X, y, lam, iters=25)\`: Newton's method from $w = 0$.
4. \`softmax_loss_grad(W, X, y, lam)\`: \`W\` is $d\times K$. Mean cross-entropy plus $\tfrac\lambda2\|W\|_F^2$, computed with the log-sum-exp trick.
5. \`softmax_fit(X, y, K, lam, lr, iters)\`: gradient descent from zero.
6. \`gnb_fit(X, y, K)\` returns \`(prior, mu, var)\` (add \`1e-9\` to the variances), and \`gnb_predict(params, X)\` returns the most probable class for each row.

The tests check your gradients against finite differences, a habit worth keeping for life.`,
starter:md`import numpy as np

def sigmoid(z):
    pass

def logistic_loss_grad(w, X, y, lam):
    pass

def logistic_newton(X, y, lam, iters=25):
    pass

def softmax_loss_grad(W, X, y, lam):
    pass

def softmax_fit(X, y, K, lam, lr, iters):
    pass

def gnb_fit(X, y, K):
    pass

def gnb_predict(params, X):
    pass
`,
tests:md`import numpy as np
s = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
assert np.all(np.isfinite(s)) and np.allclose(s, [0, 0.5, 1]), "sigmoid must not overflow for large |z|"
rng = np.random.default_rng(3)
n = 400
X = np.hstack([np.ones((n, 1)), rng.normal(size=(n, 2))])
wt = np.array([-0.5, 2.0, -1.0])
y = (rng.random(n) < sigmoid(X @ wt)).astype(float)
w = np.array([0.3, -0.2, 0.1])
L, g = logistic_loss_grad(w, X, y, 0.1)
num = np.array([(logistic_loss_grad(w + e, X, y, 0.1)[0] - logistic_loss_grad(w - e, X, y, 0.1)[0]) / 2e-6 for e in 1e-6 * np.eye(3)])
assert np.allclose(g, num, atol=1e-6), f"logistic gradient fails the finite-difference check: {g} vs {num}"
wn = logistic_newton(X, y, 0.01)
assert np.linalg.norm(logistic_loss_grad(wn, X, y, 0.01)[1]) < 1e-8, "Newton should reach a stationary point"
assert np.allclose(wn, wt, atol=0.5), f"the fitted weights should be near the truth: {wn}"
Xs = np.hstack([np.ones((20, 1)), np.r_[rng.normal(-3, 0.5, (10, 1)), rng.normal(3, 0.5, (10, 1))]])
ys = np.r_[np.zeros(10), np.ones(10)]
assert np.linalg.norm(logistic_newton(Xs, ys, 0.1)) < 20, "with lam > 0 the weights stay finite even on separable data"
K = 3
C = np.array([[0, 3], [3, -2], [-3, -2]])
yk = rng.integers(0, K, 600)
Xk = C[yk] + rng.normal(size=(600, 2))
Xb = np.hstack([np.ones((600, 1)), Xk])
W = rng.normal(size=(3, K))
L, G = softmax_loss_grad(W, Xb, yk, 0.05)
E = np.zeros_like(W); E[1, 2] = 1e-6
num = (softmax_loss_grad(W + E, Xb, yk, 0.05)[0] - softmax_loss_grad(W - E, Xb, yk, 0.05)[0]) / 2e-6
assert abs(G[1, 2] - num) < 1e-6, "softmax gradient fails the finite-difference check"
assert np.isfinite(softmax_loss_grad(1000 * W, Xb, yk, 0.0)[0]), "use the log-sum-exp trick"
Wf = softmax_fit(Xb, yk, K, 1e-3, 0.5, 500)
acc = np.mean(np.argmax(Xb @ Wf, axis=1) == yk)
assert acc > 0.95, f"softmax regression accuracy {acc}"
prior, mu, var = gnb_fit(Xk, yk, K)
assert np.allclose(prior.sum(), 1) and np.allclose(mu, C, atol=0.2) and np.allclose(var, 1, atol=0.25), "naive Bayes parameters"
acc2 = np.mean(gnb_predict((prior, mu, var), Xk) == yk)
assert acc2 > 0.95, f"naive Bayes accuracy {acc2}"
print("all good")
`,
solution:md`import numpy as np

def sigmoid(z):
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1 + e)
    return out

def logistic_loss_grad(w, X, y, lam):
    z = X @ w
    n = len(y)
    loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * lam * w @ w
    grad = X.T @ (sigmoid(z) - y) / n + lam * w
    return float(loss), grad

def logistic_newton(X, y, lam, iters=25):
    n, d = X.shape
    w = np.zeros(d)
    for _ in range(iters):
        p = sigmoid(X @ w)
        g = X.T @ (p - y) / n + lam * w
        H = (X.T * (p * (1 - p))) @ X / n + lam * np.eye(d)
        w = w - np.linalg.solve(H, g)
    return w

def softmax_loss_grad(W, X, y, lam):
    n = len(y)
    Z = X @ W
    Z = Z - Z.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    loss = -logP[np.arange(n), y].mean() + 0.5 * lam * np.sum(W * W)
    G = np.exp(logP)
    G[np.arange(n), y] -= 1
    grad = X.T @ G / n + lam * W
    return float(loss), grad

def softmax_fit(X, y, K, lam, lr, iters):
    W = np.zeros((X.shape[1], K))
    for _ in range(iters):
        W -= lr * softmax_loss_grad(W, X, y, lam)[1]
    return W

def gnb_fit(X, y, K):
    prior = np.array([np.mean(y == k) for k in range(K)])
    mu = np.array([X[y == k].mean(axis=0) for k in range(K)])
    var = np.array([X[y == k].var(axis=0) for k in range(K)]) + 1e-9
    return prior, mu, var

def gnb_predict(params, X):
    prior, mu, var = params
    ll = -0.5 * (np.log(2 * np.pi * var)[None] + (X[:, None, :] - mu[None]) ** 2 / var[None]).sum(axis=2)
    return np.argmax(ll + np.log(prior)[None], axis=1)
`}},
{id:"ml3",title:"Kernels and support vector machines",
brief:md`
## The widest street

Suppose two classes can be separated by a hyperplane. Infinitely many hyperplanes do the job; which one generalises best? Vapnik's answer is the one with the **largest margin**: the widest empty street between the classes. Intuitively, a wide margin means small perturbations of the data don't change any prediction; formally, margin bounds on generalisation don't depend on the dimension of the space, which is what makes the next step possible.

For labels $y_i\in\{-1, +1\}$ and classifier $\operatorname{sign}(w^\top x + b)$, rescale $(w, b)$ so that the closest points satisfy $y_i(w^\top x_i + b) = 1$. The distance from the hyperplane to those points is then $1/\|w\|$, and the **hard-margin SVM** is
$$\min_{w, b}\ \tfrac12\|w\|^2\quad\text{subject to}\quad y_i(w^\top x_i + b)\ge1\text{ for all }i.$$
Real data are rarely separable, so the **soft-margin SVM** allows violations at a price:
$$\min_{w, b}\ \tfrac12\|w\|^2 + C\sum_i\max\big(0, 1 - y_i(w^\top x_i + b)\big).$$
The second term is the **hinge loss**, a convex upper bound on the 0–1 loss. Dividing by $Cn$ shows this is regularised ERM with $\lambda = 1/(Cn)$: large $C$ means little regularisation.

:::check A point with label $+1$ has score $0.3$. Is it misclassified, and what is its hinge loss?
It is classified correctly (positive score) but lies inside the margin, so its hinge loss is $1 - 0.3 = 0.7$. Points with $y\cdot\text{score}\ge1$ pay nothing, which is why the solution depends only on a subset of the data.
:::

## The dual and support vectors

Introduce a multiplier $\alpha_i\ge0$ for each constraint and apply the Lagrangian duality of DE 202. Eliminating $w$ and $b$ gives the **dual problem**
$$\max_\alpha\ \sum_i\alpha_i - \tfrac12\sum_{i, j}\alpha_i\alpha_jy_iy_jx_i^\top x_j\quad\text{subject to}\quad0\le\alpha_i\le C,\ \sum_i\alpha_iy_i = 0,$$
with $w = \sum_i\alpha_iy_ix_i$. The **KKT conditions** sort the training points into three groups:

- $\alpha_i = 0$: the point is outside the margin and doesn't affect the solution;
- $0 < \alpha_i < C$: the point is exactly on the margin, $y_i(w^\top x_i + b) = 1$;
- $\alpha_i = C$: the point violates the margin.

Points with $\alpha_i > 0$ are the **support vectors**. Strong duality holds (the problem is convex and strictly feasible), so the primal and dual optima are equal, and the gap between a primal value and a dual value certifies how close to optimal you are.

## The kernel trick

The dual touches the data only through inner products $x_i^\top x_j$, and so does prediction: $w^\top x = \sum_i\alpha_iy_ix_i^\top x$. Replace every inner product with a **kernel** $k(x, z) = \phi(x)^\top\phi(z)$ and you have trained a linear classifier in the feature space of $\phi$, without ever computing $\phi$. For $x\in\mathbb R^d$, the polynomial kernel $(x^\top z + 1)^p$ corresponds to all monomials up to degree $p$, about $d^p$ features, at a cost of $O(d)$ per evaluation. The **RBF kernel** $k(x, z) = \exp(-\gamma\|x - z\|^2)$ corresponds to an infinite-dimensional feature space.

**Mercer's condition** says which functions are kernels: $k$ is a valid kernel exactly when every Gram matrix $K_{ij} = k(x_i, x_j)$ is symmetric positive semidefinite. Sums, products and positive multiples of kernels are kernels. The tempting "sigmoid kernel" $\tanh(ax^\top z + c)$ is not PSD in general, which the lab demonstrates.

:::pitfall Kernels don't scale
An exact kernel method stores the $n\times n$ Gram matrix and typically solves an $n\times n$ system: quadratic memory and roughly cubic time. At $n = 10^6$ that's about 8 terabytes. **Random Fourier features** (Rahimi and Recht, 2007) approximate the RBF kernel with an explicit feature map of a few thousand dimensions, turning a kernel machine back into a linear one.
:::

## Kernel ridge regression and the representer theorem

Any regularised objective of the form $\sum_i\ell(y_i, f(x_i)) + \lambda\|f\|^2$ over a reproducing-kernel Hilbert space has a minimiser $f = \sum_i\alpha_ik(x_i, \cdot)$: the **representer theorem**. For squared loss this gives **kernel ridge regression**, $\alpha = (K + \lambda I)^{-1}y$. With the linear kernel $K = XX^\top$, the identity $X^\top(XX^\top + \lambda I)^{-1} = (X^\top X + \lambda I)^{-1}X^\top$ shows that it reproduces primal ridge exactly, which the lab tests. Gaussian process regression (DE 302's Gaussian machinery) has the same posterior mean.

## Two ways to train an SVM

- **Pegasos** (Shalev-Shwartz et al., 2011) runs stochastic subgradient descent on the primal with step size $1/(\lambda t)$, one random example per step. It needs about $O(1/(\lambda\varepsilon))$ steps for accuracy $\varepsilon$, independent of $n$.
- **Dual coordinate ascent** (Hsieh et al., 2008, the algorithm in LIBLINEAR) optimises one $\alpha_i$ at a time in closed form, clipped to $[0, C]$, while maintaining $w$. Each update costs $O(d)$, and it converges fast to high accuracy.

:::example Where kernels went
From the late 1990s to about 2012, SVMs with hand-designed kernels were the state of the art in text classification, bioinformatics and much of vision. Deep networks won by *learning* the feature map instead of fixing it. But the ideas came back: in the infinite-width limit, training a neural network by gradient descent is kernel regression with the **neural tangent kernel** (Jacot et al., 2018), and attention in a transformer (DE 404) can be read as a kernel smoother over the tokens.
:::

## In the lab

You will implement a vectorised RBF kernel, a positive-semidefiniteness check, kernel ridge regression (tested against primal ridge through the representer theorem), Pegasos, and dual coordinate ascent. The tests check the KKT conditions, require a duality gap below 0.1%, and require Pegasos to come within 2% of the dual solution's objective.
`,
read:[
{min:150,t:"Stanford CS229 lecture notes, ch. 5–6 (kernel methods; support vector machines)",u:"https://cs229.stanford.edu/main_notes.pdf",req:true},
{min:180,t:"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, sections 4.5 and 12.1–12.3 (separating hyperplanes; support vector machines and kernels)",u:"https://hastie.su.domains/ElemStatLearn/",req:true},
{min:60,t:"Cortes and Vapnik, Support-Vector Networks (1995)",u:"https://doi.org/10.1007/BF00994018",req:true},
{min:45,t:"Shalev-Shwartz, Singer, Srebro and Cotter, Pegasos: Primal Estimated sub-GrAdient SOlver for SVM (2011)",u:"https://doi.org/10.1007/s10107-010-0420-4",req:false},
{min:45,t:"Rahimi and Recht, Random Features for Large-Scale Kernel Machines (NeurIPS 2007)",u:"https://papers.nips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html",req:false},
{min:150,t:"Shalev-Shwartz and Ben-David, Understanding Machine Learning, ch. 15–16 (support vector machines; kernel methods)",u:"https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/",req:false}],
ex:[
{t:"num",q:md`A hard-margin SVM in canonical form has $w = (3, 4)$. What is the full width of its margin, $2/\|w\|$?`,a:0.4,tol:1e-9,why:md`$\|w\| = 5$, so the margin is $2/5$. The canonical form fixes $y_i(w^\top x_i + b) = 1$ for the closest points.`},
{t:"num",q:md`How many dimensions does the feature space of the kernel $k(x, z) = (x^\top z + 1)^2$ have, for $x\in\mathbb R^3$?`,a:10,tol:0,why:md`All monomials of degree at most 2 in 3 variables: $\binom{3 + 2}{2} = 10$ (one constant, three linear, three squares, three cross terms).`},
{t:"mc",q:md`What property of an algorithm lets you apply the kernel trick to it?`,o:["It touches the inputs only through inner products between them","It uses a convex loss","It is trained by stochastic gradient descent","Its decision boundary is linear in the input space"],a:0,why:md`Replace every $x^\top z$ by $k(x, z)$ and the algorithm runs implicitly in the feature space of $k$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Every RBF Gram matrix is positive semidefinite",md`In a soft-margin SVM, points with $0 < \alpha_i < C$ lie exactly on the margin`,md`Increasing $C$ in a soft-margin SVM increases the amount of regularisation`,md`The representer theorem puts the minimiser in the span of $k(x_i, \cdot)$ for the training points`,"Exact kernel methods train in time linear in the number of examples"],a:[0,1,3],why:md`Larger $C$ punishes margin violations harder, which means less regularisation. Exact kernel methods need the $n\times n$ Gram matrix, so memory is quadratic and solving is typically cubic in $n$; this is why random features and Nyström approximations exist.`},
{t:"num",q:md`What is the hinge loss of an example with label $+1$ and score $w^\top x + b = 0.3$?`,a:0.7,tol:1e-9,why:md`$\max(0, 1 - 0.3)$. It is correctly classified but inside the margin, so it still pays.`},
{t:"proof",q:md`Prove that $k(x, z) = (x^\top z)^2$ is a valid kernel on $\mathbb R^d$ by exhibiting a feature map $\phi$ with $k(x, z) = \phi(x)^\top\phi(z)$.`,sol:md`Expand:
$$(x^\top z)^2 = \Big(\sum_ix_iz_i\Big)\Big(\sum_jx_jz_j\Big) = \sum_{i, j}(x_ix_j)(z_iz_j).$$
Let $\phi(x)\in\mathbb R^{d^2}$ have entries $\phi(x)_{ij} = x_ix_j$, that is, $\phi(x) = \operatorname{vec}(xx^\top)$. Then $\phi(x)^\top\phi(z) = \sum_{i, j}x_ix_jz_iz_j = (x^\top z)^2$. Hence every Gram matrix $K_{ab} = k(x_a, x_b) = \phi(x_a)^\top\phi(x_b)$ is a matrix of inner products, which is positive semidefinite, so $k$ is a valid (Mercer) kernel. Computing $k$ costs $O(d)$, while $\phi$ has $d^2$ coordinates: that gap is the whole point of the kernel trick. ∎`}
],
lab:{title:"Lab: kernel ridge regression, the SVM dual and Pegasos",pkgs:["numpy"],
prompt:md`Labels for the SVM are $\pm1$, and a constant feature stands in for the bias.

1. \`rbf_kernel(A, B, gamma)\`: the matrix of $\exp(-\gamma\|a - b\|^2)$, vectorised (no Python loops).
2. \`is_psd(K, tol=1e-8)\`: True if the smallest eigenvalue of the symmetrised matrix is at least \`-tol\`.
3. \`kernel_ridge_fit(K, y, lam)\`: the dual coefficients $\alpha = (K + \lambda I)^{-1}y$.
4. \`svm_objective(w, X, y, lam)\`: $\tfrac\lambda2\|w\|^2 + \frac1n\sum_i\max(0, 1 - y_iw^\top x_i)$.
5. \`pegasos(X, y, lam, T, seed)\`: Pegasos with step size $1/(\lambda t)$ and one random example per step.
6. \`svm_dual_cd(X, y, C, epochs, seed=0)\`: dual coordinate ascent for the linear SVM (Hsieh et al., 2008), visiting examples in a random order each epoch. Maintain $w = \sum_i\alpha_iy_ix_i$ as you go. Return \`(w, alpha)\`.

The tests check the representer theorem, the KKT conditions and the duality gap.`,
starter:md`import numpy as np

def rbf_kernel(A, B, gamma):
    pass

def kernel_ridge_fit(K, y, lam):
    pass

def svm_objective(w, X, y, lam):
    pass

def pegasos(X, y, lam, T, seed):
    pass

def svm_dual_cd(X, y, C, epochs, seed=0):
    pass

def is_psd(K, tol=1e-8):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(5)
A = rng.normal(size=(6, 3)); B = rng.normal(size=(4, 3))
ref = np.array([[np.exp(-0.7 * np.sum((a - b) ** 2)) for b in B] for a in A])
assert np.allclose(rbf_kernel(A, B, 0.7), ref), "rbf_kernel"
assert is_psd(rbf_kernel(A, A, 0.7)), "an RBF Gram matrix is positive semidefinite"
P = rng.normal(size=(30, 2))
assert not is_psd(np.tanh(2 * P @ P.T - 1)), "the sigmoid kernel is not PSD for these parameters"
X = rng.normal(size=(40, 3)); y = X @ np.array([1.0, -1.0, 2.0]) + 0.1 * rng.normal(size=40)
alpha = kernel_ridge_fit(X @ X.T, y, 2.0)
assert np.allclose(X.T @ alpha, np.linalg.solve(X.T @ X + 2.0 * np.eye(3), X.T @ y)), "representer theorem: linear-kernel ridge must equal primal ridge"
x = np.sort(rng.uniform(-3, 3, 80))[:, None]; t = np.sin(2 * x[:, 0]) + 0.1 * rng.normal(size=80)
al = kernel_ridge_fit(rbf_kernel(x, x, 2.0), t, 0.1)
xt = np.linspace(-2.8, 2.8, 50)[:, None]
mse = np.mean((rbf_kernel(xt, x, 2.0) @ al - np.sin(2 * xt[:, 0])) ** 2)
assert mse < 0.01, f"RBF kernel ridge should fit sin(2x): mse {mse}"
n = 300
Xs = rng.normal(size=(n, 2)); ys = np.where(Xs @ np.array([1.0, 1.0]) + 0.3 * rng.normal(size=n) > 0, 1.0, -1.0)
Xs = np.hstack([Xs, np.ones((n, 1))])
C = 1.0; lam = 1 / (C * n)
w, a = svm_dual_cd(Xs, ys, C, 200)
assert np.all(a >= -1e-12) and np.all(a <= C + 1e-12), "dual variables must stay in [0, C]"
assert np.allclose(w, (a * ys) @ Xs), "w must equal the sum of alpha_i y_i x_i"
primal = 0.5 * w @ w + C * np.sum(np.maximum(0, 1 - ys * (Xs @ w)))
dual = a.sum() - 0.5 * w @ w
assert primal - dual < 1e-3 * primal, f"duality gap too large: primal {primal}, dual {dual}"
m = ys * (Xs @ w)
assert np.all(m[(a > 1e-6) & (a < C - 1e-6)] - 1 < 1e-3) and np.all(m[(a > 1e-6) & (a < C - 1e-6)] - 1 > -1e-3), "free support vectors lie exactly on the margin"
assert np.all(m[a < 1e-9] >= 1 - 1e-3), "points with alpha = 0 are on or outside the margin"
opt = svm_objective(w, Xs, ys, lam)
wp = pegasos(Xs, ys, lam, 100000, 1)
gap = svm_objective(wp, Xs, ys, lam) - opt
assert gap < 0.02 * opt + 1e-3, f"Pegasos should get close to the optimum: {svm_objective(wp, Xs, ys, lam)} vs {opt}"
print("all good")
`,
solution:md`import numpy as np

def rbf_kernel(A, B, gamma):
    sq = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(sq, 0))

def kernel_ridge_fit(K, y, lam):
    return np.linalg.solve(K + lam * np.eye(len(y)), y)

def svm_objective(w, X, y, lam):
    return float(0.5 * lam * w @ w + np.mean(np.maximum(0, 1 - y * (X @ w))))

def pegasos(X, y, lam, T, seed):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = np.zeros(d)
    for t in range(1, T + 1):
        i = rng.integers(n)
        eta = 1 / (lam * t)
        if y[i] * (X[i] @ w) < 1:
            w = (1 - eta * lam) * w + eta * y[i] * X[i]
        else:
            w = (1 - eta * lam) * w
    return w

def svm_dual_cd(X, y, C, epochs, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    a = np.zeros(n)
    w = np.zeros(d)
    Q = (X * X).sum(axis=1)
    for _ in range(epochs):
        for i in rng.permutation(n):
            g = y[i] * (X[i] @ w) - 1
            new = min(max(a[i] - g / Q[i], 0.0), C)
            w += (new - a[i]) * y[i] * X[i]
            a[i] = new
    return w, a

def is_psd(K, tol=1e-8):
    return bool(np.linalg.eigvalsh((K + K.T) / 2).min() >= -tol)
`}},
{id:"ml4",title:"Trees, bagging and boosting",
brief:md`
## Decision trees

A decision tree asks a sequence of yes-or-no questions about single features, "is $x_j\le t$?", and predicts a constant in each resulting region. Trees handle mixed feature types, missing values and interactions naturally, are invariant to monotone transformations of each feature (no standardising needed), and can be read by a human. On their own they are mediocre predictors. Combined in ensembles they are, two decades on, still the strongest method for most **tabular** data (Grinsztajn et al., 2022).

Finding the optimal tree is NP-hard, so **CART** (Breiman, Friedman, Olshen and Stone, 1984) grows trees greedily: at each node, try every feature and every threshold between consecutive sorted values, and keep the split that most reduces an impurity measure.

- For regression, the impurity is the sum of squared errors around the node mean.
- For classification, it is the **Gini impurity** $1 - \sum_kp_k^2$ (the chance that two random draws from the node disagree) or the entropy $-\sum_kp_k\log p_k$ (DE 204).

With features sorted once, the impurity of every split of a feature can be computed from **cumulative sums** in a single pass, using $\text{SSE} = \sum y^2 - (\sum y)^2/m$ on each side. That turns $O(n^2)$ per feature into $O(n\log n)$, and the lab requires it.

Grown to full depth, a tree memorises the training set: low bias, very high variance. Change a few examples and the top split can change, and with it the whole tree. Depth limits, minimum leaf sizes and cost-complexity pruning control this, but the better idea is to average.

## Bagging and random forests

**Bagging** (bootstrap aggregating, Breiman 1996) trains $B$ trees on bootstrap resamples (DE 201) and averages their predictions. If each tree has variance $\sigma^2$ and pairwise correlation $\rho$, the average has variance
$$\rho\sigma^2 + \frac{1 - \rho}B\sigma^2.$$
More trees remove the second term, but the first is a floor that only **decorrelation** can lower. **Random forests** (Breiman, 2001) decorrelate the trees by considering only a random subset of features at each split, typically $\sqrt d$ of them for classification. Each bootstrap sample leaves out about $(1 - 1/n)^n\approx1/e\approx37\%$ of the examples, and predicting each example with only the trees that didn't see it gives a free **out-of-bag** error estimate.

:::check Why does a random forest not overfit as you add more trees, while gradient boosting eventually does?
Adding trees to a forest only reduces the variance of an average of identically distributed trees; the limit is the expected tree. Each boosting round instead fits the residual errors of the current model, so with enough rounds it starts fitting noise. Boosting needs a learning rate and early stopping; a forest needs neither.
:::

## Boosting

Bagging averages strong, unstable learners to cut variance. **Boosting** combines weak learners, barely better than chance, sequentially to cut bias. Schapire (1990) answered Kearns and Valiant's question of whether weak learnability implies strong learnability with a yes, and **AdaBoost** (Freund and Schapire, 1997) made it practical:

1. Start with uniform weights $D_1(i) = 1/n$.
2. For $t = 1, \ldots, T$: fit a weak learner $h_t$ (often a one-split **stump**) to minimise the weighted error $\varepsilon_t$; set $\alpha_t = \frac12\ln\frac{1 - \varepsilon_t}{\varepsilon_t}$; reweight $D_{t+1}(i)\propto D_t(i)e^{-\alpha_ty_ih_t(x_i)}$, so that misclassified examples gain weight.
3. Predict $\operatorname{sign}\sum_t\alpha_th_t(x)$.

The proof exercise shows that the training error is at most $\prod_t2\sqrt{\varepsilon_t(1 - \varepsilon_t)}$, which falls exponentially as long as every weak learner beats chance by some margin $\gamma$. Friedman, Hastie and Tibshirani (2000) later showed that AdaBoost is greedy stagewise minimisation of the **exponential loss** $e^{-yF(x)}$.

## Gradient boosting

That reinterpretation generalises. To minimise any differentiable loss $\sum_iL(y_i, F(x_i))$, take steps in function space: at each round, compute the **pseudo-residuals** $r_i = -\partial L/\partial F(x_i)$, fit a small regression tree to them, and add it with a small learning rate $\eta$:
$$F_{t+1}(x) = F_t(x) + \eta\,h_t(x).$$
For squared loss the pseudo-residuals are literally the residuals $y_i - F(x_i)$. For log-loss they are $y_i - p_i$, and the same machinery does classification. This is Friedman's **gradient boosting machine** (2001), and XGBoost, LightGBM and CatBoost add second-order steps, regularised leaf values, histogram-based split finding and careful engineering.

:::pitfall Shrinkage beats speed
A learning rate of 1 lets each tree fit the residuals completely and overfits quickly. Small rates such as 0.05 to 0.1, with many more trees and early stopping on a validation set, almost always generalise better. Friedman called this **shrinkage**. Row and column subsampling (stochastic gradient boosting) help further.
:::

:::example Stumps and interactions
A sum of depth-1 stumps is an **additive model**: $F(x) = \sum_jg_j(x_j)$, with no interactions between features. Depth-$d$ trees allow interactions among up to $d$ features. On the lab's disc-shaped class, $x_1^2 + x_2^2 < r^2$, the boundary is additive in $x_1^2$ and $x_2^2$, which is why boosted stumps can approximate it well.
:::

## In the lab

You will implement Gini impurity, a weighted stump search with cumulative sums, AdaBoost (the tests verify the training-error bound on every run), regression trees with depth and leaf-size limits, and gradient boosting, which must fit $\sin x$ from noisy samples with test error below 0.02.
`,
read:[
{min:240,t:"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, section 9.2 and ch. 10, 15 (trees; boosting and additive trees; random forests)",u:"https://hastie.su.domains/ElemStatLearn/",req:true},
{min:60,t:"Breiman, Random Forests (2001)",u:"https://doi.org/10.1023/A:1010933404324",req:true},
{min:90,t:"Friedman, Greedy Function Approximation: A Gradient Boosting Machine (2001)",u:"https://doi.org/10.1214/aos/1013203451",req:true},
{min:60,t:"Freund and Schapire, A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting (1997)",u:"https://doi.org/10.1006/jcss.1997.1504",req:false},
{min:45,t:"Chen and Guestrin, XGBoost: A Scalable Tree Boosting System (2016)",u:"https://arxiv.org/abs/1603.02754",req:false},
{min:45,t:"Grinsztajn, Oyallon and Varoquaux, Why do tree-based models still outperform deep learning on tabular data? (2022)",u:"https://arxiv.org/abs/2207.08815",req:false}],
ex:[
{t:"num",q:md`A node holds 10 examples from three classes, with counts 5, 3 and 2. What is its Gini impurity?`,a:0.62,tol:1e-9,why:md`$1 - (0.5^2 + 0.3^2 + 0.2^2) = 1 - 0.38$.`},
{t:"num",q:md`An AdaBoost weak learner has weighted error 0.2. What weight $\alpha$ does it receive? (4 decimal places)`,a:0.693147,tol:2e-4,why:md`$\alpha = \tfrac12\ln\frac{1 - 0.2}{0.2} = \tfrac12\ln4 = \ln2$.`},
{t:"num",q:md`A bootstrap sample of size 100 is drawn from 100 examples. What is the probability that a given example is left out? (4 decimal places)`,a:0.366032,tol:2e-4,why:md`$(1 - 1/100)^{100}\approx0.366$, close to $1/e$. These left-out examples give the out-of-bag error estimate.`},
{t:"mc",q:md`What does a random forest add to plain bagging of trees?`,o:["A random subset of features is considered at each split, which decorrelates the trees","Each tree is trained on the residuals of the previous trees","Trees are pruned more aggressively","Examples are reweighted after each tree"],a:0,why:md`Averaging $B$ trees with pairwise correlation $\rho$ leaves variance $\rho\sigma^2 + (1 - \rho)\sigma^2/B$; feature subsampling lowers $\rho$. The other options describe boosting.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Gradient boosting with squared loss fits each new tree to the current residuals","Bagging mainly reduces variance","Boosting with depth-1 stumps produces an additive model with no feature interactions","A single deep, unpruned tree has low variance","Out-of-bag error estimation needs a separate validation set"],a:[0,1,2],why:md`Deep trees are the classic low-bias, high-variance learner, which is why averaging them works. Out-of-bag estimates reuse the examples each tree didn't see.`},
{t:"proof",q:md`AdaBoost starts with weights $D_1(i) = 1/n$ and updates $D_{t+1}(i) = D_t(i)e^{-\alpha_ty_ih_t(x_i)}/Z_t$, where $Z_t$ normalises. Let $F(x) = \sum_t\alpha_th_t(x)$. Prove that the training error of $\operatorname{sign}F$ is at most $\prod_tZ_t$, and that choosing $\alpha_t = \frac12\ln\frac{1 - \varepsilon_t}{\varepsilon_t}$ gives $Z_t = 2\sqrt{\varepsilon_t(1 - \varepsilon_t)}$.`,sol:md`Unrolling the update, $D_{T+1}(i) = \frac{e^{-y_iF(x_i)}}{n\prod_tZ_t}$. Since $D_{T+1}$ sums to 1, $\frac1n\sum_ie^{-y_iF(x_i)} = \prod_tZ_t$. A training mistake has $y_iF(x_i)\le0$, so $\mathbf 1[\text{mistake}]\le e^{-y_iF(x_i)}$, and
$$\text{training error}\le\frac1n\sum_ie^{-y_iF(x_i)} = \prod_tZ_t.$$
For the second part, $Z_t = (1 - \varepsilon_t)e^{-\alpha} + \varepsilon_te^{\alpha}$, summing the weight of correct and incorrect examples. This is convex in $\alpha$, and setting the derivative to zero gives $e^{2\alpha} = (1 - \varepsilon_t)/\varepsilon_t$, the stated $\alpha_t$. Substituting, $Z_t = (1 - \varepsilon_t)\sqrt{\tfrac{\varepsilon_t}{1 - \varepsilon_t}} + \varepsilon_t\sqrt{\tfrac{1 - \varepsilon_t}{\varepsilon_t}} = 2\sqrt{\varepsilon_t(1 - \varepsilon_t)}$. If every $\varepsilon_t\le\tfrac12 - \gamma$, then $Z_t\le\sqrt{1 - 4\gamma^2}\le e^{-2\gamma^2}$, and the training error falls exponentially in $T$. ∎`}
],
lab:{title:"Lab: decision trees, AdaBoost and gradient boosting",pkgs:["numpy"],
prompt:md`1. \`gini(y)\`: the Gini impurity of a label array.
2. \`best_stump(X, y, w)\`: labels $\pm1$ with example weights \`w\`. A stump predicts \`s\` when \`x[j] > t\` and \`-s\` otherwise. Search every feature, every midpoint between distinct sorted values (and $\pm\infty$), and both polarities, using cumulative sums rather than a loop over thresholds. Return \`(j, t, s, weighted_error)\`.
3. \`stump_predict(stump, X)\`, where \`stump\` starts with \`(j, t, s)\`.
4. \`adaboost(X, y, T)\`: return a list of \`(alpha, (j, t, s), error)\`; and \`adaboost_predict(model, X)\`.
5. \`fit_tree(X, y, max_depth, min_leaf=1)\`: a regression tree minimising squared error. A leaf is \`{"leaf": value}\`; an internal node is \`{"j", "t", "l", "r"}\`, sending \`x[j] <= t\` left. Never create a leaf with fewer than \`min_leaf\` examples. \`predict_tree(tree, X)\`.
6. \`gradient_boost(X, y, T, lr, depth)\`: squared loss, starting from the mean. Return \`(f0, trees)\`; and \`gb_predict(model, X, lr)\`.`,
starter:md`import numpy as np

def gini(y):
    pass

def best_stump(X, y, w):
    pass

def stump_predict(stump, X):
    pass

def adaboost(X, y, T):
    pass

def adaboost_predict(model, X):
    pass

def fit_tree(X, y, max_depth, min_leaf=1):
    pass

def predict_tree(tree, X):
    pass

def gradient_boost(X, y, T, lr, depth):
    pass

def gb_predict(model, X, lr):
    pass
`,
tests:md`import numpy as np
assert abs(gini([0, 0, 1, 1]) - 0.5) < 1e-12 and gini([2, 2, 2]) == 0 and abs(gini([0, 1, 2]) - 2 / 3) < 1e-12, "gini"
X = np.array([[1.0], [2.0], [3.0], [4.0]]); y = np.array([-1.0, -1.0, 1.0, 1.0])
j, t, s, err = best_stump(X, y, np.full(4, 0.25))
assert j == 0 and 2 < t < 3 and s == 1 and err == 0, "best_stump on a separable line"
j, t, s, err = best_stump(X, -y, np.full(4, 0.25))
assert s == -1 and err == 0, "best_stump must consider both polarities"
rng = np.random.default_rng(7)
n = 300
Xc = rng.uniform(-1, 1, (n, 2)); yc = np.where((Xc ** 2).sum(axis=1) < 0.45, 1.0, -1.0)
model = adaboost(Xc, yc, 60)
bound = np.prod([2 * np.sqrt(e * (1 - e)) for _, _, e in model])
train_err = np.mean(adaboost_predict(model, Xc) != yc)
assert train_err <= bound + 1e-12, f"the training error {train_err} must respect the bound {bound}"
assert train_err < 0.08, f"AdaBoost on a disc: training error {train_err}"
assert all(e < 0.5 for _, _, e in model), "every weak learner should beat chance on the reweighted data"
Xr = rng.uniform(-3, 3, (200, 1)); yr = np.sin(Xr[:, 0]) + 0.1 * rng.normal(size=200)
assert np.allclose(predict_tree(fit_tree(Xr, yr, 0), Xr), yr.mean()), "a depth-0 tree predicts the mean"
assert np.allclose(predict_tree(fit_tree(Xr, yr, 30), Xr), yr), "an unlimited tree memorises distinct training points"
tr = fit_tree(Xr, yr, 3, min_leaf=20)
def leaves(t): return [t] if "leaf" in t else leaves(t["l"]) + leaves(t["r"])
assert len(leaves(tr)) <= 8, "depth 3 means at most 8 leaves"
counts = np.unique(predict_tree(tr, Xr), return_counts=True)[1]
assert counts.min() >= 20, "respect min_leaf"
gb = gradient_boost(Xr, yr, 80, 0.1, 2)
mses = [np.mean((yr - gb_predict((gb[0], gb[1][:k]), Xr, 0.1)) ** 2) for k in (0, 10, 40, 80)]
assert all(a > b for a, b in zip(mses, mses[1:])), f"training loss should fall: {mses}"
xt = np.linspace(-2.8, 2.8, 100)[:, None]
test = np.mean((gb_predict(gb, xt, 0.1) - np.sin(xt[:, 0])) ** 2)
assert test < 0.02, f"gradient boosting test mse {test}"
print("all good")
`,
solution:md`import numpy as np

def gini(y):
    _, c = np.unique(y, return_counts=True)
    p = c / c.sum()
    return float(1 - np.sum(p * p))

def best_stump(X, y, w):
    best = (np.inf, 0, -np.inf, 1)
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j], kind="stable")
        xs, ys, ws = X[o, j], y[o], w[o]
        pos_left = np.r_[0, np.cumsum(ws * (ys > 0))]
        neg_left = np.r_[0, np.cumsum(ws * (ys < 0))]
        neg_right = neg_left[-1] - neg_left
        err = pos_left + neg_right
        thr = np.r_[-np.inf, (xs[:-1] + xs[1:]) / 2, np.inf]
        ok = np.r_[True, xs[:-1] < xs[1:], True]
        for s, e in ((1, err), (-1, ws.sum() - err)):
            e = np.where(ok, e, np.inf)
            k = int(np.argmin(e))
            if e[k] < best[0]:
                best = (float(e[k]), j, float(thr[k]), s)
    err, j, t, s = best
    return j, t, s, err

def stump_predict(stump, X):
    j, t, s = stump[:3]
    return np.where(X[:, j] > t, s, -s).astype(float)

def adaboost(X, y, T):
    n = len(y)
    w = np.full(n, 1 / n)
    model = []
    for _ in range(T):
        j, t, s, err = best_stump(X, y, w)
        err = min(max(err, 1e-12), 1 - 1e-12)
        a = 0.5 * np.log((1 - err) / err)
        h = stump_predict((j, t, s), X)
        w = w * np.exp(-a * y * h)
        w /= w.sum()
        model.append((a, (j, t, s), err))
    return model

def adaboost_predict(model, X):
    return np.sign(sum(a * stump_predict(st, X) for a, st, _ in model))

def fit_tree(X, y, max_depth, min_leaf=1):
    if max_depth == 0 or len(y) < 2 * min_leaf:
        return {"leaf": float(y.mean())}
    n = len(y)
    best = (np.sum((y - y.mean()) ** 2) - 1e-12, None, None)
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j], kind="stable")
        xs, ys = X[o, j], y[o]
        s1, s2 = np.cumsum(ys), np.cumsum(ys * ys)
        k = np.arange(1, n)
        sse_l = s2[:-1] - s1[:-1] ** 2 / k
        sse_r = (s2[-1] - s2[:-1]) - (s1[-1] - s1[:-1]) ** 2 / (n - k)
        sse = sse_l + sse_r
        ok = (xs[:-1] < xs[1:]) & (k >= min_leaf) & (n - k >= min_leaf)
        if ok.any():
            sse = np.where(ok, sse, np.inf)
            i = int(np.argmin(sse))
            if sse[i] < best[0]:
                best = (sse[i], j, (xs[i] + xs[i + 1]) / 2)
    _, j, t = best
    if j is None:
        return {"leaf": float(y.mean())}
    m = X[:, j] <= t
    return {"j": j, "t": float(t), "l": fit_tree(X[m], y[m], max_depth - 1, min_leaf), "r": fit_tree(X[~m], y[~m], max_depth - 1, min_leaf)}

def predict_tree(tree, X):
    out = np.empty(len(X))
    for i, x in enumerate(X):
        node = tree
        while "leaf" not in node:
            node = node["l"] if x[node["j"]] <= node["t"] else node["r"]
        out[i] = node["leaf"]
    return out

def gradient_boost(X, y, T, lr, depth):
    f0 = float(y.mean())
    F = np.full(len(y), f0)
    trees = []
    for _ in range(T):
        tr = fit_tree(X, y - F, depth)
        F = F + lr * predict_tree(tr, X)
        trees.append(tr)
    return f0, trees

def gb_predict(model, X, lr):
    f0, trees = model
    return f0 + lr * sum(predict_tree(t, X) for t in trees)
`}},
{id:"ml5",title:"Unsupervised learning: clustering and dimensionality reduction",
brief:md`
## Learning without labels

Most data have no labels. Unsupervised learning looks for structure anyway: groups (clustering), low-dimensional coordinates (dimensionality reduction), or the full density (DE 302's mixtures and, later, the generative models of DE 405). Without labels there is no test error to settle arguments, so each method is defined by the objective it optimises, and it is worth knowing exactly what that objective rewards.

## k-means

Given $k$, **k-means** chooses centres $\mu_1, \ldots, \mu_k$ and an assignment $c(i)$ of points to centres to minimise the **inertia**
$$J = \sum_i\|x_i - \mu_{c(i)}\|^2.$$
Minimising $J$ exactly is NP-hard, even for $k = 2$. **Lloyd's algorithm** alternates two steps, each of which solves its own subproblem exactly:

- **assign** each point to its nearest centre;
- **update** each centre to the mean of its points.

Neither step increases $J$ (the exam asks you to prove it), and there are finitely many assignments, so the algorithm terminates, at a local optimum that depends heavily on the starting centres. Each iteration costs $O(nkd)$.

k-means is the limit of EM for a Gaussian mixture (DE 302) with shared covariance $\sigma^2I$ as $\sigma\to0$: the soft responsibilities become hard assignments. That tells you what k-means assumes: roughly spherical clusters of similar size.

## Careful seeding: k-means++

Random initial centres often land two in one true cluster and none in another, and Lloyd's algorithm cannot recover. **k-means++** (Arthur and Vassilvitskii, 2007) picks the first centre uniformly at random, then each subsequent centre with probability proportional to $D(x)^2$, its squared distance to the nearest centre chosen so far. Far-away points are likely to be chosen, so the seeds spread out, and the expected inertia of the seeding alone is within a factor $O(\log k)$ of optimal. Every major library uses it by default.

:::check Why square the distance in k-means++, rather than sampling proportionally to $D(x)$?
Squaring matches the objective, which is a sum of squared distances, and it is what the $O(\log k)$ proof uses. It also favours far-away points more strongly. The lab measures how often your seeding places one centre in each of four separated clusters, and compares with about 9% for uniform seeding.
:::

:::pitfall Choosing k
Inertia always decreases as $k$ grows (with $k = n$ it is zero), so it cannot choose $k$ by itself. Use an "elbow" in the inertia curve, the silhouette score, a likelihood-based criterion like BIC on a Gaussian mixture, or, best of all, the downstream task the clusters are for.
:::

## Principal component analysis

PCA finds orthogonal directions of maximal variance. Centre the data matrix $X$ ($n\times d$) and form the sample covariance $\Sigma = \frac1{n-1}X^\top X$. The first principal direction maximises $u^\top\Sigma u$ over unit vectors $u$, and the proof exercise shows that it is the top eigenvector of $\Sigma$; the next directions are the following eigenvectors. Equivalently, in the **SVD** $X = USV^\top$, the principal directions are the rows of $V^\top$ and the variances are $s_j^2/(n-1)$. The SVD route is more accurate, because it never forms $X^\top X$.

PCA has a second, equivalent characterisation: projecting onto the top $k$ directions gives the best rank-$k$ approximation of the data in squared error (the **Eckart–Young theorem**, DE 102). The mean squared reconstruction error per example is exactly the sum of the discarded eigenvalues, scaled by $(n-1)/n$. So the "fraction of variance explained", $\sum_{j\le k}\lambda_j/\sum_j\lambda_j$, is also one minus the relative reconstruction error.

:::example Eigenfaces and the curse of dimensionality
Turk and Pentland (1991) ran PCA on face images of tens of thousands of pixels and found that a few dozen components captured most of the variation: the **eigenfaces**. Natural data typically lie near a much lower-dimensional set than their ambient dimension suggests, the **manifold hypothesis**, which is part of why learning in high dimensions is possible at all.
:::

PCA is linear and scale-sensitive. If one feature is in metres and another in millimetres, the second dominates; standardise first unless the units are comparable. Probabilistic PCA (Tipping and Bishop, 1999) recasts it as a latent-variable model fitted by EM, and its nonlinear descendants are autoencoders and the variational autoencoders of DE 405.

## Beyond linear: spectral clustering and t-SNE

k-means cannot separate two interleaved crescents, because no centre-based rule can. **Spectral clustering** builds a similarity graph on the points, takes the bottom eigenvectors of its **graph Laplacian**, and runs k-means in that embedding, which follows the shape of the data rather than straight-line distances (von Luxburg's tutorial is the reference).

For visualisation, **t-SNE** and **UMAP** map points to two dimensions so that neighbours stay neighbours. They are excellent for spotting clusters, and dangerous to over-read: cluster sizes and distances between clusters in the plot mean little, and the picture changes with the perplexity setting. Read the Distill article before trusting any such plot, including the ones in interpretability papers.

## In the lab

You will implement vectorised squared distances, k-means++ seeding, Lloyd's algorithm with a recorded objective that must never increase, PCA by the SVD, and reconstruction. The tests check the eigenvalue identity and the exact reconstruction-error formula.
`,
read:[
{min:120,t:"Stanford CS229 lecture notes, ch. 10–12 (clustering and k-means, EM, principal components analysis)",u:"https://cs229.stanford.edu/main_notes.pdf",req:true},
{min:180,t:"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, sections 14.3 and 14.5 (cluster analysis; principal components, curves and surfaces)",u:"https://hastie.su.domains/ElemStatLearn/",req:true},
{min:45,t:"Arthur and Vassilvitskii, k-means++: The Advantages of Careful Seeding (2007)",u:"https://dl.acm.org/doi/10.5555/1283383.1283494",req:true},
{min:60,t:"Shlens, A Tutorial on Principal Component Analysis (2014)",u:"https://arxiv.org/abs/1404.1100",req:false},
{min:30,t:"Wattenberg, Viégas and Johnson, How to Use t-SNE Effectively (Distill, 2016)",u:"https://distill.pub/2016/misread-tsne/",req:false},
{min:60,t:"von Luxburg, A Tutorial on Spectral Clustering (2007)",u:"https://arxiv.org/abs/0711.0189",req:false}],
ex:[
{t:"num",q:md`Run k-means with $k = 2$ on the one-dimensional points 0, 2, 10 and 12. What is the inertia (the sum of squared distances to the assigned centres) of the optimal clustering?`,a:4,tol:0,why:md`Clusters $\{0, 2\}$ and $\{10, 12\}$ with centres 1 and 11: four squared distances of 1 each.`},
{t:"num",q:md`A covariance matrix has eigenvalues 5, 3, 1.5 and 0.5. What fraction of the variance do the first two principal components explain?`,a:0.8,tol:1e-9,why:md`$(5 + 3)/(5 + 3 + 1.5 + 0.5) = 8/10$.`},
{t:"num",q:md`With the same eigenvalues, what is the mean squared reconstruction error per example after projecting onto the first two components?`,a:2,tol:1e-9,why:md`The discarded eigenvalues, $1.5 + 0.5$. PCA's reconstruction error is exactly the variance in the directions it drops.`},
{t:"mc",q:md`What does k-means++ seeding guarantee?`,o:[md`An expected objective within $O(\log k)$ of the optimum, before any Lloyd iterations`,"The global optimum after Lloyd's iterations","One centre in every true cluster","Linear running time in k"],a:0,why:md`Sampling each new centre with probability proportional to its squared distance from the existing ones gives an $O(\log k)$-competitive solution in expectation (Arthur and Vassilvitskii, 2007).`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Each step of Lloyd's algorithm never increases the k-means objective","Lloyd's algorithm always finds the global optimum","Principal directions are eigenvectors of the sample covariance matrix","PCA's components do not change when you rescale one feature","Distances between well-separated clusters in a t-SNE plot are reliable","k-means is a limit of EM for a Gaussian mixture with shared isotropic variance tending to zero"],a:[0,2,5],why:md`k-means minimisation is NP-hard and Lloyd's finds local optima. PCA is scale-sensitive, so standardise features measured in different units. t-SNE preserves neighbourhoods, not global distances.`},
{t:"proof",q:md`Let $\Sigma$ be a symmetric positive semidefinite covariance matrix. Prove that the unit vector $u$ maximising the projected variance $u^\top\Sigma u$ is an eigenvector for the largest eigenvalue $\lambda_1$, and that the maximum is $\lambda_1$.`,sol:md`Write $\Sigma = Q\Lambda Q^\top$ with orthonormal eigenvectors $q_1, \ldots, q_d$ and $\lambda_1\ge\cdots\ge\lambda_d\ge0$. Any unit vector is $u = \sum_ic_iq_i$ with $\sum_ic_i^2 = 1$, and
$$u^\top\Sigma u = \sum_i\lambda_ic_i^2\le\lambda_1\sum_ic_i^2 = \lambda_1.$$
Equality holds at $u = q_1$ ($c_1 = 1$), so the maximum is $\lambda_1$, attained by an eigenvector of $\lambda_1$ (and only by vectors in its eigenspace). Alternatively, the Lagrangian $u^\top\Sigma u - \lambda(u^\top u - 1)$ has stationarity condition $\Sigma u = \lambda u$, so stationary points are eigenvectors and the objective there equals the eigenvalue. Repeating under orthogonality constraints gives the later components. ∎`}
],
lab:{title:"Lab: k-means++ and principal component analysis",pkgs:["numpy"],
prompt:md`1. \`sq_dists(X, C)\`: the $n\times k$ matrix of squared Euclidean distances, vectorised and clipped at zero.
2. \`kmeans_pp_init(X, k, rng)\`: choose the first centre uniformly, then each next one with probability proportional to its squared distance from the nearest chosen centre. \`rng\` is a NumPy \`Generator\`.
3. \`kmeans(X, k, seed, iters=100)\`: Lloyd's algorithm from k-means++ seeding with \`np.random.default_rng(seed)\`. Record the inertia at each assignment step and stop when the centres stop moving. Return \`(centres, labels, history)\`.
4. \`pca(X, k)\`: centre the data and use the SVD. Return \`(components, explained_variance, mean)\`, where \`components\` is $k\times d$ with orthonormal rows and the variances use the $n - 1$ denominator.
5. \`reconstruct(X, components, mean)\`: project onto the components and map back.`,
starter:md`import numpy as np

def sq_dists(X, C):
    pass

def kmeans_pp_init(X, k, rng):
    pass

def kmeans(X, k, seed, iters=100):
    pass

def pca(X, k):
    pass

def reconstruct(X, comps, mean):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(9)
centers = np.array([[0, 0], [6, 0], [0, 6], [6, 6]], float)
X = np.vstack([c + rng.normal(size=(100, 2)) for c in centers])
C0 = kmeans_pp_init(X, 4, np.random.default_rng(0))
assert C0.shape == (4, 2) and all(any(np.allclose(c, x) for x in X) for c in C0), "k-means++ picks data points as initial centres"
hits = 0
for s in range(100):
    Ci = kmeans_pp_init(X, 4, np.random.default_rng(s))
    hits += len(set(sq_dists(Ci, centers).argmin(axis=1))) == 4
assert hits > 40, f"k-means++ should often seed one centre per cluster; did so {hits} times in 100 (uniform seeding manages about 9)"
C, lab, hist = kmeans(X, 4, 1)
assert all(b <= a + 1e-9 for a, b in zip(hist, hist[1:])), "Lloyd's algorithm never increases the inertia"
assert sorted(map(tuple, np.round(C[np.lexsort(C.T[::-1])]))) == sorted(map(tuple, centers)), f"should recover the four centres: {C}"
assert len(np.unique(lab)) == 4
cov = np.array([[3.0, 1.2, 0.0], [1.2, 1.0, 0.3], [0.0, 0.3, 0.5]])
Y = rng.multivariate_normal([1, -2, 0.5], cov, size=2000)
comps, ev, mean = pca(Y, 3)
assert np.allclose(comps @ comps.T, np.eye(3), atol=1e-10), "principal components are orthonormal"
lam = np.sort(np.linalg.eigvalsh(np.cov(Y.T)))[::-1]
assert np.allclose(ev, lam), "explained variances are the eigenvalues of the sample covariance"
assert np.all(np.diff(ev) <= 0), "sorted by decreasing variance"
c1, ev1, m1 = pca(Y, 1)
err = np.mean(np.sum((Y - reconstruct(Y, c1, m1)) ** 2, axis=1))
assert abs(err - lam[1:].sum() * (len(Y) - 1) / len(Y)) < 1e-8, "reconstruction error = sum of the discarded eigenvalues (times (n-1)/n)"
assert np.allclose(reconstruct(Y, comps, mean), Y), "keeping every component reconstructs perfectly"
print("all good")
`,
solution:md`import numpy as np

def sq_dists(X, C):
    return np.maximum((X * X).sum(axis=1)[:, None] + (C * C).sum(axis=1)[None, :] - 2 * X @ C.T, 0)

def kmeans_pp_init(X, k, rng):
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d = sq_dists(X, np.array(C)).min(axis=1)
        C.append(X[rng.choice(len(X), p=d / d.sum())])
    return np.array(C)

def kmeans(X, k, seed, iters=100):
    rng = np.random.default_rng(seed)
    C = kmeans_pp_init(X, k, rng)
    hist = []
    for _ in range(iters):
        D = sq_dists(X, C)
        lab = D.argmin(axis=1)
        hist.append(float(D[np.arange(len(X)), lab].sum()))
        newC = np.array([X[lab == j].mean(axis=0) if np.any(lab == j) else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return C, lab, hist

def pca(X, k):
    mean = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    return Vt[:k], S[:k] ** 2 / (len(X) - 1), mean

def reconstruct(X, comps, mean):
    Z = (X - mean) @ comps.T
    return Z @ comps + mean
`}},
{id:"ml6",title:"Evaluation, validation and the craft of machine learning",
brief:md`
## The question behind every result

"The model gets 94%." On what data, by what metric, compared with what, and with what uncertainty? Most failed machine-learning projects fail here, not in the model: the reported number didn't measure what mattered, or was contaminated by information the model would not have in deployment. This module is about producing numbers you can defend.

## Metrics for classification

From the **confusion matrix** (true and false positives and negatives) come:

- **precision** $= TP/(TP + FP)$: of the alarms, how many were real;
- **recall** (sensitivity) $= TP/(TP + FN)$: of the real cases, how many were caught;
- **F1**, the harmonic mean of the two.

**Accuracy** is misleading under class imbalance: if 99% of transactions are legitimate, "never fraud" scores 99%. And base rates dominate precision: a test with 99% sensitivity and 99% specificity, for a condition with prevalence 0.1%, has precision of only about 9%. Most of its alarms are false, because there are a thousand times more healthy people to raise false alarms.

These metrics depend on a threshold. **Threshold-free** metrics evaluate the ranking of the scores instead:

- The **ROC curve** plots the true-positive rate against the false-positive rate as the threshold moves. Its area, **ROC AUC**, is the probability that a random positive is scored above a random negative, which is the Mann–Whitney $U$ statistic. It ignores class balance, so it can look excellent on rare-event problems.
- The **precision–recall curve** and its summary, **average precision**, focus on the positive class and drop sharply when false positives swamp a rare class. Prefer them when positives are rare and what you care about is the quality of the alarms.

:::check A model's scores are all multiplied by 10 and passed through a sigmoid. What happens to its ROC AUC, average precision and log-loss?
AUC and average precision depend only on the ranking, which a strictly increasing transformation doesn't change. Log-loss depends on the probabilities themselves, so it changes, usually a lot.
:::

## Calibration

A classifier is **calibrated** if, among examples it gives probability 0.8, about 80% are positive. Calibration matters whenever probabilities feed a decision: medical triage, bidding, or a language model deciding whether to answer. The **reliability diagram** bins predictions by confidence and plots accuracy in each bin; the **expected calibration error** is the bin-weighted average gap,
$$\text{ECE} = \sum_b\frac{|B_b|}n\,\big|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\big|.$$
Guo et al. (2017) showed that modern deep networks are overconfident, and that a single scalar, a **temperature** dividing the logits and fitted on validation data, fixes most of it. Platt scaling (a logistic fit on the scores) and isotonic regression are the classical recalibrators. AUC is blind to all of this: a perfectly ranked but badly calibrated model has AUC 1.

## Validation protocols

**Hold out a test set first and look at it once.** Every decision made after looking at test performance, such as which model, which features, which threshold, quietly fits the test set. Use cross-validation (module 1) on the remaining data for all choices.

**Stratify** folds so that each contains the same class proportions, which matters for small or imbalanced data. **Group** folds when examples are not independent: all scans from one patient, all sentences from one document, must be on the same side of every split. **Respect time**: for forecasting, train on the past and validate on the future, never the reverse.

**Model selection biases the winning score.** Choose the best of 50 settings by cross-validation and the best CV score is optimistic, because you picked the luckiest. **Nested cross-validation** (an inner loop to select, an outer loop to assess the whole selection procedure) or a final untouched test set gives an honest estimate (Varma and Simon, 2006).

## Leakage

**Leakage** is any path by which information unavailable at prediction time reaches training (Kaufman et al., 2012). Classic forms:

- a feature that is recorded after the outcome, such as "treatment given" when predicting diagnosis;
- preprocessing fitted on all the data, such as scaling, imputation or, worst of all, **feature selection**;
- duplicates or near-duplicates across the train/test boundary, a pervasive problem in web-scale text and image datasets.

:::pitfall The wrong way to cross-validate
Hastie, Tibshirani and Friedman (ESL section 7.10.2) describe a real mistake from published genomics work: with thousands of features and few samples, select the features most correlated with the label **on all the data**, then cross-validate a classifier on those features. On pure noise, this reports accuracy near 100%. The selection step saw every label, including those in the test folds. The fix is to treat selection as part of the model, repeated inside each training fold. The lab makes you run both versions on random data and watch the difference.
:::

:::example Benchmarks wear out
Recht et al. (2019) built a fresh test set for ImageNet following the original procedure, and every model's accuracy dropped by 11 to 14 percentage points. The ranking of models was largely preserved, so adaptive overfitting to the old test set was small, but the absolute numbers didn't transfer even to a near-identical distribution. For language models, test sets leaking into web-scale pretraining data ("contamination") is a live problem, and it is the reason serious evaluations hold back private test sets (the Hadal zone returns to this).
:::

## Uncertainty

A test set of 1,000 examples gives accuracy with a standard error of about $\sqrt{0.9\times0.1/1000}\approx1\%$, so a difference of half a point between two models means little. Report bootstrap confidence intervals (DE 201), and compare models on the same examples with a paired test.

## In the lab

You will implement the confusion matrix, precision, recall and F1, rank-based AUC with correct ties, the ROC curve (whose trapezoidal area must equal your AUC), average precision, ECE, stratified $k$-fold splitting, and both the wrong and the right way to cross-validate with feature selection, on pure noise.
`,
read:[
{min:120,t:"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, ch. 7 (model assessment and selection), especially section 7.10.2 (the wrong and right way to do cross-validation)",u:"https://hastie.su.domains/ElemStatLearn/",req:true},
{min:60,t:"Fawcett, An Introduction to ROC Analysis (2006)",u:"https://doi.org/10.1016/j.patrec.2005.10.010",req:true},
{min:45,t:"Kaufman, Rosset, Perlich and Stitelman, Leakage in Data Mining: Formulation, Detection, and Avoidance (2012)",u:"https://doi.org/10.1145/2382577.2382579",req:true},
{min:45,t:"Guo, Pleiss, Sun and Weinberger, On Calibration of Modern Neural Networks (2017)",u:"https://arxiv.org/abs/1706.04599",req:false},
{min:45,t:"Varma and Simon, Bias in error estimation when using cross-validation for model selection (2006)",u:"https://doi.org/10.1186/1471-2105-7-91",req:false},
{min:45,t:"Recht, Roelofs, Schmidt and Shankar, Do ImageNet Classifiers Generalize to ImageNet? (2019)",u:"https://arxiv.org/abs/1902.10811",req:false}],
ex:[
{t:"num",q:md`A classifier has 30 true positives, 10 false positives and 20 false negatives. What is its F1 score? (4 decimal places)`,a:0.666667,tol:2e-4,why:md`Precision $30/40 = 0.75$, recall $30/50 = 0.6$, and F1 $= 2(0.75)(0.6)/(0.75 + 0.6) = 2/3$.`},
{t:"num",q:md`A screening test has sensitivity 0.99 and specificity 0.99, and the condition has prevalence 0.001. What is the precision (positive predictive value)? (4 decimal places)`,a:0.090164,tol:2e-4,why:md`True positives $0.001\times0.99 = 0.00099$; false positives $0.999\times0.01 = 0.00999$. Precision $= 0.00099/0.01098\approx0.090$: over 90% of alarms are false. Base rates matter.`},
{t:"mc",q:md`What does the area under the ROC curve equal?`,o:["The probability that a randomly chosen positive is scored above a randomly chosen negative (ties count half)","The accuracy at the best threshold","The average precision","The fraction of examples ranked correctly"],a:0,why:md`This is the Mann–Whitney U statistic, normalised. The lab computes AUC this way and checks it against the area under the curve.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Accuracy is a good headline metric when 99% of examples are negative","AUC is unchanged by any strictly increasing transformation of the scores","Tuning hyperparameters on the test set makes the test estimate optimistic","Selecting features on the full dataset before cross-validation leaks label information","A model with high AUC is necessarily well calibrated","Random train/test splits are appropriate for evaluating a time-series forecaster"],a:[1,2,3],why:md`A constant "negative" classifier scores 99% accuracy. AUC depends only on the ranking, so it says nothing about calibration. Time series need splits that respect time order, or the future leaks into training.`},
{t:"num",q:md`Calibration with two bins: 400 examples with mean confidence 0.9 and accuracy 0.8, and 600 examples with mean confidence 0.6 and accuracy 0.65. What is the expected calibration error?`,a:0.07,tol:1e-9,why:md`$0.4\times|0.9 - 0.8| + 0.6\times|0.6 - 0.65| = 0.04 + 0.03$.`},
{t:"proof",q:md`Scores have no ties. Let the ROC curve be traced by lowering a threshold through the sorted scores, so that each positive moves the curve up by $1/n_+$ and each negative moves it right by $1/n_-$. Prove that the area under this curve equals the fraction of (positive, negative) pairs in which the positive has the higher score.`,sol:md`The curve is a staircase. Each negative contributes a horizontal step of width $1/n_-$, taken at the height reached so far, which is $(\text{number of positives scored above it})/n_+$. The area is the sum of these rectangles:
$$\text{AUC} = \sum_{j\in\text{neg}}\frac1{n_-}\cdot\frac{\#\{i\in\text{pos}: s_i > s_j\}}{n_+} = \frac1{n_+n_-}\sum_{i\in\text{pos}}\sum_{j\in\text{neg}}\mathbf 1[s_i > s_j].$$
That is the fraction of correctly ordered pairs, $P(S_+ > S_-)$ for a random positive and negative. With ties, the curve takes a diagonal step, whose trapezoid contributes half of each tied pair, matching the convention that ties count $\tfrac12$. ∎`}
],
lab:{title:"Lab: metrics, calibration and honest cross-validation",pkgs:["numpy"],
prompt:md`Binary labels may be booleans or \`0/1\`.

1. \`confusion(y, yhat)\` returns \`(tp, fp, fn, tn)\`; \`precision_recall_f1(y, yhat)\` (use 0 when undefined).
2. \`ranks(s)\` (1-based, ties get their average rank) and \`roc_auc(y, s)\` via the rank-sum formula.
3. \`roc_curve(y, s)\`: arrays \`(fpr, tpr)\` starting at $(0, 0)$, with one point per distinct threshold.
4. \`average_precision(y, s)\`: $\sum_k(R_k - R_{k-1})P_k$ over distinct thresholds.
5. \`ece(p, y, bins=10)\`: expected calibration error with equal-width bins.
6. \`stratified_kfold(y, k, seed)\`: a list of \`k\` sorted test-index arrays that partition the data, with each class spread as evenly as possible.
7. \`nearest_centroid(Xtr, ytr, Xte)\`, \`top_features(X, y, m)\` (the \`m\` features with the largest absolute correlation with \`y\`) and \`cv_accuracy(X, y, m, k, seed, select_inside)\`. With \`select_inside=False\`, select features once on all the data before cross-validating (the wrong way); with \`True\`, select inside each training fold. The test runs both on pure noise.`,
starter:md`import numpy as np

def confusion(y, yhat):
    pass

def precision_recall_f1(y, yhat):
    pass

def ranks(s):
    pass

def roc_auc(y, s):
    pass

def roc_curve(y, s):
    pass

def average_precision(y, s):
    pass

def ece(p, y, bins=10):
    pass

def stratified_kfold(y, k, seed):
    pass

def nearest_centroid(Xtr, ytr, Xte):
    pass

def top_features(X, y, m):
    pass

def cv_accuracy(X, y, m, k, seed, select_inside):
    pass
`,
tests:md`import numpy as np
y = np.array([1, 1, 1, 0, 0, 0, 0, 1]); yh = np.array([1, 0, 1, 1, 0, 0, 0, 1])
assert confusion(y, yh) == (3, 1, 1, 3), "confusion returns (tp, fp, fn, tn)"
assert np.allclose(precision_recall_f1(y, yh), (0.75, 0.75, 0.75))
rng = np.random.default_rng(4)
yy = rng.random(200) < 0.3
s = np.round(yy * 0.8 + rng.normal(size=200), 1)
pairs = np.mean([(a > b) + 0.5 * (a == b) for a in s[yy] for b in s[~yy]])
assert abs(roc_auc(yy, s) - pairs) < 1e-12, "AUC = P(score of a random positive > score of a random negative), ties count half"
fpr, tpr = roc_curve(yy, s)
assert fpr[0] == 0 and tpr[0] == 0 and fpr[-1] == 1 and tpr[-1] == 1 and np.all(np.diff(fpr) >= 0)
assert abs(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2) - roc_auc(yy, s)) < 1e-12, "the trapezoidal area under roc_curve must equal roc_auc"
assert abs(roc_auc(yy, -s) - (1 - roc_auc(yy, s))) < 1e-12
assert abs(average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) - (1 + 2 / 3) / 2) < 1e-12, "average precision on a small example"
assert abs(average_precision(yy, s) - yy.mean()) > 0.1 and average_precision(yy, yy.astype(float)) == 1.0
p = rng.random(5000); lab = rng.random(5000) < p
assert ece(p, lab) < 0.03, "calibrated probabilities have small ECE"
assert abs(ece(np.full(1000, 0.9), np.r_[np.ones(500), np.zeros(500)]) - 0.4) < 1e-12, "always saying 0.9 when the rate is 0.5 gives ECE 0.4"
yc = np.r_[np.zeros(37, int), np.ones(13, int)]
folds = stratified_kfold(yc, 5, 0)
assert sorted(np.concatenate(folds).tolist()) == list(range(50)), "folds must partition the indices"
for c, tot in ((0, 37), (1, 13)):
    cnt = [np.sum(yc[f] == c) for f in folds]
    assert max(cnt) - min(cnt) <= 1, f"class {c} is not spread evenly: {cnt}"
X = rng.normal(size=(60, 3000)); yn = np.r_[np.zeros(30, int), np.ones(30, int)]
wrong = cv_accuracy(X, yn, 20, 5, 0, select_inside=False)
right = cv_accuracy(X, yn, 20, 5, 0, select_inside=True)
assert wrong > 0.85, f"selecting features on all the data leaks the labels: accuracy {wrong} on pure noise"
assert 0.25 < right < 0.75, f"selecting inside each fold gives honest chance-level accuracy on noise: {right}"
print("all good")
`,
solution:md`import numpy as np

def confusion(y, yhat):
    y, yhat = np.asarray(y, bool), np.asarray(yhat, bool)
    return int(np.sum(y & yhat)), int(np.sum(~y & yhat)), int(np.sum(y & ~yhat)), int(np.sum(~y & ~yhat))

def precision_recall_f1(y, yhat):
    tp, fp, fn, tn = confusion(y, yhat)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f

def ranks(s):
    s = np.asarray(s, float)
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    ss = s[o]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r

def roc_auc(y, s):
    y = np.asarray(y, bool)
    r = ranks(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def roc_curve(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    ys, ss = y[o], s[o]
    last = np.r_[ss[1:] != ss[:-1], True]
    tp = np.cumsum(ys)[last]; fp = np.cumsum(~ys)[last]
    return np.r_[0, fp / (~y).sum()], np.r_[0, tp / y.sum()]

def average_precision(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    ys, ss = y[o], s[o]
    last = np.r_[ss[1:] != ss[:-1], True]
    tp = np.cumsum(ys)[last]; k = np.arange(1, len(y) + 1)[last]
    prec = tp / k; rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))

def ece(p, y, bins=10):
    p = np.asarray(p, float); y = np.asarray(y, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    tot = 0.0
    for i in range(bins):
        m = b == i
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)

def stratified_kfold(y, k, seed):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    start = 0
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        for i, v in enumerate(idx):
            folds[(start + i) % k].append(v)
        start += len(idx)
    return [np.array(sorted(f)) for f in folds]

def nearest_centroid(Xtr, ytr, Xte):
    cs = np.unique(ytr)
    M = np.array([Xtr[ytr == c].mean(axis=0) for c in cs])
    d = ((Xte[:, None, :] - M[None]) ** 2).sum(axis=2)
    return cs[d.argmin(axis=1)]

def top_features(X, y, m):
    Xc = X - X.mean(axis=0); yc = y - y.mean()
    corr = np.abs(Xc.T @ yc) / (np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc) + 1e-12)
    return np.argsort(-corr)[:m]

def cv_accuracy(X, y, m, k, seed, select_inside):
    folds = stratified_kfold(y, k, seed)
    if not select_inside:
        X = X[:, top_features(X, y, m)]
    accs = []
    for te in folds:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Xtr, Xte = X[tr], X[te]
        if select_inside:
            f = top_features(Xtr, y[tr], m)
            Xtr, Xte = Xtr[:, f], Xte[:, f]
        accs.append(np.mean(nearest_centroid(Xtr, y[tr], Xte) == y[te]))
    return float(np.mean(accs))
`}},
{id:"ml7",title:"Learning theory: PAC learning, VC dimension and generalisation",
brief:md`
## Why should learning work at all?

A model fits 10,000 training examples. Why should it predict example 10,001? Without assumptions, it shouldn't: the **no-free-lunch theorem** says that, averaged over all possible target functions, every learning algorithm has the same expected error on unseen points. Learning works because we restrict attention to a **hypothesis class** $H$ (or put a prior over functions), betting that the truth is close to something in it. Learning theory asks how many examples that bet needs to pay off, and the answers explain the practices of modules 1 and 6.

## The PAC framework

Valiant (1984) defined **probably approximately correct** learning: a class $H$ is PAC-learnable if there is an algorithm that, for every distribution and every $\varepsilon, \delta > 0$, given enough examples, returns with probability at least $1 - \delta$ ("probably") a hypothesis with error at most $\varepsilon$ ("approximately correct"). The number of examples needed is the **sample complexity**.

**Finite classes, realisable case.** If the target is in $H$, any hypothesis consistent with
$$n\ge\frac1\varepsilon\Big(\ln|H| + \ln\frac1\delta\Big)$$
examples has error at most $\varepsilon$ with probability $1 - \delta$. The proof exercise derives this from one inequality, $(1 - \varepsilon)^n\le e^{-\varepsilon n}$, and the union bound. Note what it says: the cost of a class grows only **logarithmically** with its size. A class of $2^{20}$ hypotheses costs about $20\ln2\approx14$ "units", not a million.

**Agnostic case.** Usually nothing in $H$ is perfect. Hoeffding's inequality (DE 104) bounds the gap between empirical and true error for one fixed hypothesis by $\sqrt{\ln(2/\delta)/(2n)}$, and the union bound over $H$ gives, simultaneously for all $h\in H$,
$$R(h)\le\hat R(h) + \sqrt{\frac{\ln|H| + \ln(2/\delta)}{2n}}.$$
This **uniform convergence** is what justifies ERM: if every empirical risk is close to its true risk, minimising one approximately minimises the other. The gap shrinks like $1/\sqrt n$, slower than the realisable $1/n$.

:::check Why is the union bound needed? Isn't Hoeffding enough?
Hoeffding applies to a hypothesis chosen **before** seeing the data. ERM chooses $h$ **using** the data, which selects for hypotheses whose empirical error happens to be low. Bounding all hypotheses at once removes the dependence on which one was chosen. This is also why a test set must be used only once.
:::

## Infinite classes: VC dimension

Linear classifiers form an infinite class, but on $n$ fixed points they can produce only finitely many labellings. The **growth function** $\Pi_H(n)$ is the largest number of distinct labellings $H$ can produce on $n$ points. $H$ **shatters** a set if it produces all $2^n$ labellings, and the **VC dimension** $d_{VC}$ is the size of the largest shattered set.

- Thresholds on the line: $d_{VC} = 1$. Intervals: $2$ (no interval labels $1, 0, 1$).
- Half-planes in $\mathbb R^2$: $3$; half-spaces in $\mathbb R^d$: $d + 1$.
- Axis-aligned rectangles: $4$.
- $\{x\mapsto\operatorname{sign}\sin(\theta x)\}$: infinite, with a single parameter. VC dimension is not a parameter count.

**Sauer's lemma** says that if $d_{VC} = d$, then $\Pi_H(n)\le\sum_{i=0}^d\binom ni\le(en/d)^d$: past the VC dimension, growth is polynomial rather than exponential. Replacing $|H|$ with the growth function in the bound above (with some technical care) gives the **fundamental theorem of statistical learning**: a binary class is PAC-learnable if and only if its VC dimension is finite, with sample complexity $\Theta\big((d_{VC} + \ln(1/\delta))/\varepsilon^2\big)$ in the agnostic case.

**Rademacher complexity** refines this by measuring how well $H$ can correlate with random signs on the actual sample, $\hat{\mathfrak R}(H) = \mathbb E_\sigma\sup_{h\in H}\frac1n\sum_i\sigma_ih(x_i)$. It adapts to the data distribution and gives tighter, data-dependent bounds, such as margin bounds for SVMs that don't depend on the dimension.

:::pitfall Bounds versus practice
These bounds are worst-case over distributions and are usually loose by orders of magnitude. Their value is in the **scaling**: why more data helps like $1/\sqrt n$, why richer classes need more data, why selection on a test set invalidates it. Don't expect them to predict your validation error.
:::

## The puzzle of modern deep learning

A ResNet has millions of parameters and far more than its training-set size in VC dimension. Zhang et al. (2017) showed that standard image networks reach zero training error on CIFAR-10 with **completely random labels**, so the class can fit anything, and every bound based on the capacity of the class alone is vacuous. Yet on real labels the same networks generalise well. Something other than class capacity is doing the work: the implicit bias of gradient descent toward particular solutions, the structure of real data, or both.

**Double descent** (Belkin et al., 2019) sharpened the puzzle. As model size grows, test error first follows the classical U-curve, then **peaks** near the **interpolation threshold**, where the model has just enough capacity to fit the training data exactly, and then **decreases again** as the model grows further. The explanation in the linear case is clean: past the threshold there are many interpolating solutions, and the minimum-norm one, which gradient descent from zero finds, gets smoother as features are added. At the threshold itself, exactly one solution exists, and the near-singular system amplifies noise enormously. Nakkiran et al. (2019) found the same peak in deep networks, as a function of width, of training time and even of the amount of data.

:::example Reproducing double descent in a few lines
Take 40 noisy training examples of a linear function in 10 dimensions, map them through $p$ random ReLU features, and fit the minimum-norm least-squares solution. Test error with $p = 20$ is moderate, explodes at $p = 40$, and falls again by $p = 400$, below the $p = 20$ level. The lab asks you to build exactly this experiment.
:::

Learning theory for overparameterised models remains an open research area (PAC-Bayes bounds, implicit regularisation, neural tangent kernels and benign overfitting), and the Hadal zone's learning-theory course picks it up again.

## In the lab

You will compute PAC sample complexities and agnostic bounds, enumerate interval labellings to confirm Sauer-type polynomial growth, test whether point sets are shattered by rectangles (and confirm that no five random points are), estimate the Rademacher complexity of thresholds exactly with prefix sums, and reproduce double descent.
`,
read:[
{min:360,t:"Shalev-Shwartz and Ben-David, Understanding Machine Learning, ch. 2–6 (a gentle start, PAC learning, uniform convergence, the bias–complexity trade-off, VC dimension)",u:"https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/",req:true,note:"The standard modern text for this module. Chapter 26 covers Rademacher complexity."},
{min:90,t:"Stanford CS229 lecture notes, ch. 8 (generalisation and regularisation, including double descent)",u:"https://cs229.stanford.edu/main_notes.pdf",req:true},
{min:45,t:"Zhang, Bengio, Hardt, Recht and Vinyals, Understanding deep learning requires rethinking generalization (2017)",u:"https://arxiv.org/abs/1611.03530",req:true},
{min:45,t:"Belkin, Hsu, Ma and Mandal, Reconciling modern machine learning practice and the bias–variance trade-off (2019)",u:"https://arxiv.org/abs/1812.11118",req:true},
{min:60,t:"Valiant, A Theory of the Learnable (1984)",u:"https://doi.org/10.1145/1968.1972",req:false},
{min:90,t:"Nakkiran, Kaplun, Bansal, Yang, Barak and Sutskever, Deep Double Descent: Where Bigger Models and More Data Hurt (2019)",u:"https://arxiv.org/abs/1912.02292",req:false}],
ex:[
{t:"num",q:md`A finite hypothesis class has 1,000 hypotheses, and the target is in the class. How many examples guarantee, with probability at least 0.99, that every consistent hypothesis has true error at most 0.05? Use $n\ge(\ln|H| + \ln(1/\delta))/\varepsilon$.`,a:231,tol:0,why:md`$(\ln1000 + \ln100)/0.05\approx230.26$, rounded up to 231.`},
{t:"num",q:md`What is the VC dimension of linear classifiers (half-planes with a bias) in $\mathbb R^2$?`,a:3,tol:0,why:md`Three points in general position can be shattered, but no four points can: either one lies in the triangle of the other three, or they form a convex quadrilateral whose diagonals cannot be split (the XOR labelling). In general, $d + 1$ in $\mathbb R^d$.`},
{t:"num",q:md`Sauer's lemma bounds the growth function of a class with VC dimension $d$ by $\sum_{i=0}^d\binom ni$. Evaluate the bound for $d = 3$ and $n = 10$.`,a:176,tol:0,why:md`$1 + 10 + 45 + 120 = 176$, far below $2^{10} = 1024$. Polynomial growth is what makes uniform convergence possible.`},
{t:"mc",q:md`What does the no-free-lunch theorem say?`,o:["Averaged over all possible target functions, every learner has the same expected error off the training set","No learner can reach zero training error","Deep networks need more data than linear models","Every hypothesis class with infinite VC dimension is useless in practice"],a:0,why:md`Learning is only possible because we assume something about the target: an inductive bias. Theory makes the assumption explicit through the hypothesis class or a prior.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A class with d real parameters always has VC dimension d","For binary classification, finite VC dimension is necessary and sufficient for PAC learnability","Standard image networks can fit completely random labels on their training set","Hoeffding's inequality bounds the generalisation gap of a single hypothesis fixed before seeing the data","In double descent, test error peaks near the interpolation threshold","Classical VC bounds explain why very large neural networks generalise well"],a:[1,2,3,4],why:md`$\{x\mapsto\operatorname{sign}\sin(\theta x)\}$ has one parameter and infinite VC dimension. VC bounds for networks with millions of parameters are vacuous, and explaining their generalisation remains open: Zhang et al. (2017) is the famous demonstration.`},
{t:"proof",q:md`Let $H$ be finite and the target $f\in H$ (the realisable case). Prove that if $n\ge\frac1\varepsilon\big(\ln|H| + \ln\frac1\delta\big)$, then with probability at least $1 - \delta$ over an i.i.d. sample of size $n$, every $h\in H$ consistent with the sample has true error at most $\varepsilon$.`,sol:md`Call $h$ bad if its true error exceeds $\varepsilon$. A fixed bad $h$ agrees with the label of one random example with probability less than $1 - \varepsilon$, so it is consistent with all $n$ independent examples with probability at most $(1 - \varepsilon)^n\le e^{-\varepsilon n}$. By the union bound over at most $|H|$ bad hypotheses,
$$P(\text{some bad }h\text{ is consistent})\le|H|e^{-\varepsilon n}.$$
This is at most $\delta$ when $\varepsilon n\ge\ln|H| + \ln\frac1\delta$, which is the stated condition. On the complementary event, which has probability at least $1 - \delta$, every consistent hypothesis has error at most $\varepsilon$. ∎`}
],
lab:{title:"Lab: sample complexity, shattering, Rademacher complexity and double descent",pkgs:["numpy"],
prompt:md`1. \`pac_sample_complexity(h_size, eps, delta)\` (realisable case, rounded up) and \`agnostic_bound(h_size, n, delta)\` $= \sqrt{(\ln|H| + \ln(2/\delta))/(2n)}$.
2. \`interval_labelings(xs)\`: the set of 0/1 tuples (in sorted order of \`xs\`) that intervals $[a, b]$ can produce, labelling points inside as 1.
3. \`rect_shatters(points)\`: True if axis-aligned rectangles shatter the given 2-D points. Hint: a labelling is achievable if and only if the bounding box of the positives contains no negative.
4. \`rademacher_thresholds(x, trials, seed)\`: the empirical Rademacher complexity of $\{x\mapsto s\cdot\operatorname{sign}(x - t)\}$ (both orientations), estimated with \`trials\` random sign vectors drawn by \`np.random.default_rng(seed)\`. Compute each supremum exactly with prefix sums.
5. \`double_descent(n, p_list, d, noise, trials, seed)\`: a linear target $\beta\sim\mathcal N(0, I/d)$; for each \`p\`, fit the **minimum-norm** least-squares solution (\`np.linalg.pinv\`) on \`p\` random ReLU features $\max(0, Vx)$ with $V_{ij}\sim\mathcal N(0, 1/d)$, from \`n\` noisy training examples, and measure the test error against the noiseless target on 500 fresh inputs. Return the median over trials for each \`p\`.`,
starter:md`import numpy as np
from itertools import product

def pac_sample_complexity(h_size, eps, delta):
    pass

def agnostic_bound(h_size, n, delta):
    pass

def interval_labelings(xs):
    pass

def rect_shatters(points):
    pass

def rademacher_thresholds(x, trials, seed):
    pass

def double_descent(n, p_list, d, noise, trials, seed):
    pass
`,
tests:md`import numpy as np
assert pac_sample_complexity(2 ** 20, 0.01, 0.05) == 1686, "(ln|H| + ln(1/delta)) / eps, rounded up"
assert abs(agnostic_bound(1000, 10000, 0.05) - np.sqrt((np.log(1000) + np.log(40)) / 20000)) < 1e-12
assert len(interval_labelings([0.3, 0.1])) == 4, "intervals shatter any two distinct points"
L3 = interval_labelings([1, 2, 3])
assert len(L3) == 7 and (1, 0, 1) not in L3, "intervals cannot produce the labelling 1, 0, 1"
assert len(interval_labelings(list(range(6)))) == 1 + 6 * 7 // 2, "1 + n(n+1)/2 labellings, the polynomial growth Sauer's lemma predicts"
assert rect_shatters([(0, 1), (1, 0), (0, -1), (-1, 0)]), "axis-aligned rectangles shatter a diamond"
assert not rect_shatters([(0, 0), (1, 0), (2, 0), (3, 0)]), "four collinear points cannot be shattered"
rng = np.random.default_rng(2)
assert not any(rect_shatters(rng.normal(size=(5, 2))) for _ in range(30)), "no five points can be shattered: the VC dimension is 4"
r = {n: rademacher_thresholds(rng.normal(size=n), 400, 0) for n in (25, 100, 400)}
assert r[25] > r[100] > r[400], f"Rademacher complexity shrinks with n: {r}"
assert 1.5 < r[25] / r[400] < 6, f"roughly like 1/sqrt(n): ratio {r[25] / r[400]}"
ps = [10, 20, 40, 80, 400]
e = dict(zip(ps, double_descent(40, ps, 10, 0.5, 15, 1)))
assert e[40] > 3 * e[20] and e[40] > 3 * e[400], f"test error should peak at the interpolation threshold p = n: {e}"
assert e[400] < e[80], f"past the threshold, more features should help: {e}"
print("all good")
`,
solution:md`import numpy as np
from itertools import product

def pac_sample_complexity(h_size, eps, delta):
    return int(np.ceil((np.log(h_size) + np.log(1 / delta)) / eps))

def agnostic_bound(h_size, n, delta):
    return float(np.sqrt((np.log(h_size) + np.log(2 / delta)) / (2 * n)))

def interval_labelings(xs):
    xs = sorted(xs)
    n = len(xs)
    labs = {tuple([0] * n)}
    for i in range(n):
        for j in range(i, n):
            labs.add(tuple(1 if i <= k <= j else 0 for k in range(n)))
    return labs

def rect_shatters(points):
    P = np.asarray(points, float)
    for lab in product([0, 1], repeat=len(P)):
        lab = np.array(lab, bool)
        if not lab.any():
            continue
        lo, hi = P[lab].min(axis=0), P[lab].max(axis=0)
        inside = np.all((P >= lo) & (P <= hi), axis=1)
        if np.any(inside & ~lab):
            return False
    return True

def rademacher_thresholds(x, trials, seed):
    rng = np.random.default_rng(seed)
    o = np.argsort(x)
    n = len(x)
    tot = 0.0
    for _ in range(trials):
        sig = rng.choice([-1.0, 1.0], n)[o]
        pre = np.r_[0, np.cumsum(sig)]
        tot += np.max(np.abs(pre[-1] - 2 * pre)) / n
    return tot / trials

def double_descent(n, p_list, d, noise, trials, seed):
    rng = np.random.default_rng(seed)
    beta = rng.normal(size=d) / np.sqrt(d)
    out = []
    for p in p_list:
        errs = []
        for _ in range(trials):
            V = rng.normal(size=(p, d)) / np.sqrt(d)
            X = rng.normal(size=(n, d)); Xt = rng.normal(size=(500, d))
            y = X @ beta + noise * rng.normal(size=n)
            F, Ft = np.maximum(X @ V.T, 0), np.maximum(Xt @ V.T, 0)
            w = np.linalg.pinv(F) @ y
            errs.append(np.mean((Ft @ w - Xt @ beta) ** 2))
        out.append(float(np.median(errs)))
    return out
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`One-dimensional ridge regression without an intercept: $\sum x_i^2 = 4$, $\sum x_iy_i = 6$ and $\lambda = 2$. What is $\hat w$?`,a:1,tol:1e-9,why:md`$6/(4 + 2) = 1$, against $1.5$ for least squares.`},
{t:"num",q:md`A logistic regression model outputs probability 0.9. What is the log-odds $w^\top x$? (4 decimal places)`,a:2.197225,tol:2e-4,why:md`$\ln(0.9/0.1) = \ln9\approx2.1972$.`},
{t:"num",q:md`A random forest averages 100 trees, each with prediction variance 1 and pairwise correlation 0.3. What is the variance of the average?`,a:0.307,tol:1e-9,why:md`$\rho\sigma^2 + (1 - \rho)\sigma^2/B = 0.3 + 0.7/100$. More trees cannot get below $\rho\sigma^2$; only decorrelation can.`},
{t:"num",q:md`AdaBoost's first three weak learners have weighted errors 0.3, 0.25 and 0.2. What upper bound on the training error does $\prod_t2\sqrt{\varepsilon_t(1 - \varepsilon_t)}$ give? (3 decimal places)`,a:0.63498,tol:1e-3,why:md`$0.9165\times0.8660\times0.8\approx0.635$.`},
{t:"mc",q:md`You choose among 50 hyperparameter settings by 5-fold cross-validation and report the best CV score as your expected accuracy. What is wrong, and what is the fix?`,o:["The best score is optimistically biased by the selection; use nested cross-validation or a held-out test set","Nothing, cross-validation is unbiased","5 folds are too few; use 10","The settings should be chosen at random"],a:0,why:md`Taking a maximum over many noisy estimates selects for luck (Varma and Simon, 2006). Assess the whole selection procedure on data it never saw.`},
{t:"num",q:md`What is the VC dimension of axis-aligned rectangles in the plane?`,a:4,tol:0,why:md`A diamond of four points is shattered. Among any five points, label positive the ones with the extreme left, right, top and bottom coordinates (at most four points), and some remaining point lies inside their bounding box and cannot be labelled negative.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The hinge loss and the logistic loss are both convex upper bounds on the 0–1 loss (up to scaling)","PCA should be applied to standardised features when features have different units","k-means can be kernelised because it uses only distances, which are inner products","The test error of minimum-norm least squares can decrease as features are added past the interpolation threshold","Gradient boosting is immune to overfitting as the number of trees grows"],a:[0,1,2,3],why:md`Boosting does overfit eventually; shrinkage (a small learning rate), subsampling, depth limits and early stopping control it.`},
{t:"proof",q:md`Prove that neither step of Lloyd's algorithm increases the k-means objective $J = \sum_i\|x_i - \mu_{c(i)}\|^2$, and conclude that the algorithm terminates.`,sol:md`**Assignment step.** With centres fixed, each $x_i$ is assigned to $\arg\min_j\|x_i - \mu_j\|^2$, which minimises its own term, so $J$ cannot increase.

**Update step.** With assignments fixed, $J$ splits into a sum over clusters of $\sum_{i\in C_j}\|x_i - \mu_j\|^2$. This is convex in $\mu_j$ with gradient $2\sum_{i\in C_j}(\mu_j - x_i)$, which vanishes at the mean of $C_j$, so setting $\mu_j$ to the cluster mean minimises each term and $J$ cannot increase.

**Termination.** $J$ is bounded below by 0 and never increases. There are finitely many assignments ($k^n$), each determining the centres, so if ties are broken consistently and the algorithm stops when no assignment changes, no assignment can repeat with a strictly larger objective, and it terminates after finitely many steps, at a local optimum. (Worst-case iteration counts can be exponential, though in practice convergence is fast.) ∎`}
]},
project:{hours:16,title:"Tabular machine learning, done properly",
brief:md`Take one real tabular prediction problem from raw data to a defensible result, using the models you built in this course and comparing them honestly with professional libraries.

**Data.** Choose a public classification dataset with at least 10,000 rows and mixed feature types: for example UCI Adult (income), the Bank Marketing dataset, or a credit-default dataset from OpenML. Write down the prediction target, who would use the model, and the cost of each kind of error **before** looking at results.

**Requirements**

1. **Protocol.** Hold out a test set once, at the start, and do not touch it until the end. Use stratified $k$-fold cross-validation on the rest, with every preprocessing step (imputation, scaling, encoding, feature selection) fitted inside the folds. Write a short leakage audit: which columns could leak the label, and why you kept or dropped them.
2. **Your models.** Using your own code from the labs: regularised logistic regression (with one-hot encoding), a kernel method on a subsample, and gradient-boosted trees. Tune each with nested cross-validation.
3. **Library models.** Compare with scikit-learn's logistic regression and with XGBoost or LightGBM. Explain any gap between your implementation and the library's.
4. **Evaluation.** Report ROC AUC, average precision and log-loss with bootstrap confidence intervals (DE 201), a reliability diagram with ECE before and after recalibration (Platt or isotonic), and a decision threshold chosen from your stated error costs.
5. **Learning curves.** Plot validation performance against training-set size for two models, and say whether more data or a better model would help more.
6. **Fairness check.** Compare error rates across one sensitive attribute, and discuss what the differences do and do not tell you.

**Write-up (four pages):** the problem framing, the protocol, a results table with uncertainty, the calibration and threshold analysis, learning curves, the fairness check, and what you would do with another month.`,
rubric:["Test set untouched until the end; all preprocessing inside the folds; leakage audit","Own implementations of three model families, tuned with nested CV","Honest comparison with library implementations","Metrics with confidence intervals, calibration and a cost-based threshold","Learning curves with a clear conclusion","Clear write-up, including the fairness check and its limits"]}
});
