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
$\log(1 + e^z)$ overflows for $z$ around 710 in double precision. Use `np.logaddexp(0, z)`, and compute $\sigma$ separately for positive and negative inputs so that you never evaluate $e^{\text{large}}$.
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
