## The algorithm chooses

An over-parameterised model has infinitely many parameter settings that fit the training data exactly. Which one training finds is decided not by the loss, which is zero on all of them, but by the optimiser, the initialisation and the parameterisation. This selection is **implicit bias**, and it is the leading candidate explanation for why interpolating models can generalise. The theme connects to an old idea in numerical analysis: iterative solvers for ill-posed linear systems act as regularisers, and stopping them early is a form of regularisation (Landweber iteration).

## Least squares: minimum norm

For an underdetermined linear system, gradient descent from zero only ever adds multiples of rows of $X$, so it stays in the row space and converges to the unique interpolant there: the **minimum-norm solution** $X^\top(XX^\top)^{-1}y$, which is the proof in this module. From a non-zero start it converges to the interpolant closest to the start. The same reasoning applies to the linearised networks of the previous module: in the lazy regime, gradient descent returns the minimum-RKHS-norm interpolant of the NTK.

Other geometries give other biases. Coordinate descent and boosting are tied to the $\ell_1$ norm; steepest descent with respect to a norm is biased towards that norm's minimiser; and Gunasekar et al. conjectured that gradient descent on a factorised matrix $UV^\top$ from small initialisation finds the minimum nuclear norm solution, a low-rank bias that holds in many but not all settings.

## Classification: maximum margin

On linearly separable data the logistic loss has no minimiser: it keeps decreasing as $\lVert w\rVert\to\infty$. Soudry et al. (2018) proved that the direction nonetheless converges:
$$\frac{w_t}{\lVert w_t\rVert}\to\frac{\hat w}{\lVert\hat w\rVert},\qquad\hat w = \arg\min\lVert w\rVert\ \text{subject to}\ y_ix_i^\top w\ge1,$$
the **hard-margin support vector machine**. The intuition: as $\lVert w\rVert$ grows, the exponential tail of the loss means that the gradient is dominated by the points with the smallest margin, the support vectors, so the update is a positive combination of them, exactly as in the SVM's optimality conditions. The convergence is extremely slow, with angle error of order $1/\ln t$. Training long after the training error reaches zero keeps improving the margin, which is consistent with the empirical observation that test loss can keep falling. Lyu and Li extended the result to homogeneous networks, which converge in direction to a KKT point of a margin-maximisation problem.

:::check Why does the logistic loss produce max-margin directions while the squared loss on the same separable data does not?
The squared loss has a finite minimiser, the least-squares solution, which weighs every point. The logistic loss has an exponential tail, so once points are classified correctly their gradients decay exponentially in their margin; only the points with the smallest margin continue to matter, and in the limit the direction is determined by them alone.
:::

## Double descent

The classical picture of the bias–variance trade-off is a U-shaped test error curve in model size. Belkin et al. (2019) documented a second descent: as the number of parameters passes the number of training examples, test error peaks and then falls again, often below the classical minimum. Nakkiran et al. found the same in deep networks, in model size, training time and even sample size.

Linear regression explains the mechanism exactly. Hastie, Montanari, Rosset and Tibshirani computed the asymptotic risk of the minimum-norm least-squares estimator with $n$ samples, $d$ isotropic features, signal norm $r^2$ and noise $\sigma^2$, as $n, d\to\infty$ with $\gamma = d/n$:
$$R(\gamma) = \begin{cases}\sigma^2\frac{\gamma}{1 - \gamma} & \gamma < 1,\\ r^2\big(1 - \frac1\gamma\big) + \frac{\sigma^2}{\gamma - 1} & \gamma > 1.\end{cases}$$
At $\gamma = 1$ the design matrix is square and nearly singular, its smallest singular values approach zero, and fitting the noise through them makes the variance explode. Past the threshold the extra dimensions give the noise somewhere harmless to go, so the variance falls, while the bias rises because the minimum-norm solution cannot see the part of the signal outside the row space. Optimally tuned ridge regression removes the peak entirely, which shows that double descent is a symptom of interpolating without regularisation, not an inevitable law.

## Benign overfitting

Bartlett, Long, Lugosi and Tsigler characterised when interpolation is **benign**, meaning the minimum-norm interpolant of noisy data is still consistent. The condition is on the eigenvalues of the feature covariance: there must be a few large directions carrying the signal and a long tail of many small directions, numerous enough that the noise, spread thinly across them, contributes vanishing error. Isotropic features in the proportional regime do not qualify, which is why $R(\gamma)$ above never reaches zero; heavily over-parameterised models with decaying spectra can. This is a precise sense in which an interpolating model can memorise noise without harm.

:::pitfall The peak is not always visible
Model-wise double descent is sharpest with label noise and no regularisation. With clean data, weight decay, or data augmentation, the peak is small or absent. Absence of a peak in your experiment says little about the theory.
:::

## The lab

You will show that gradient descent finds the minimum-norm interpolant and keeps the null-space part of its starting point, watch logistic regression's direction creep towards the max-margin separator on a small dataset, and confirm the ridgeless risk formula by simulation on both sides of the interpolation threshold.
