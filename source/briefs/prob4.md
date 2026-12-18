## Tail inequalities

**Markov's inequality.** For a nonnegative random variable $X$ and $a > 0$,
$$P(X\ge a)\le\frac{\mathbb E[X]}{a}.$$
*Proof.* $X \ge a\,\mathbb 1[X\ge a]$ pointwise, because when $X \ge a$ the right side is $a \le X$, and otherwise it's $0 \le X$. Take expectations. $\blacksquare$

The proof is one line, and it is the template for everything that follows. Apply Markov to a cleverly chosen nonnegative function of $X$, and the bound gets better. With $(X - \mu)^2$ you get **Chebyshev's inequality**, $P(|X - \mu|\ge k\sigma)\le 1/k^2$, which is this module's proof problem. With $e^{tX}$ you get the Chernoff bounds below.

These bounds are crude but assume almost nothing. Chebyshev says that *any* distribution with finite variance puts at most $1/9 \approx 11\%$ of its mass beyond 3 standard deviations. The Gaussian puts $0.27\%$ there. Distribution-free guarantees cost you sharpness. They are the first examples of the key idea of this module: a random quantity is unlikely to be far from what you'd expect, and you can say *how* unlikely.

:::check Markov's bound is tight for some distribution. Which one, for $P(X \ge a)$ with $\mathbb E X = \mu < a$?
$X = a$ with probability $\mu/a$ and $X = 0$ otherwise. Then $\mathbb EX = \mu$ and $P(X\ge a) = \mu/a$ exactly. All the mass sits either at 0 or right at the threshold, wasting none above it.
:::

## Modes of convergence

"$X_n \to X$" can mean several things. $X_n \to X$ **in probability** if $P(|X_n - X| > \varepsilon) \to 0$ for every $\varepsilon > 0$. It converges **almost surely** if $P(X_n \to X) = 1$, which is stronger. It converges **in distribution** if the CDFs converge at every continuity point, which is weaker and says nothing about the $X_n$ being close to $X$, only that their histograms look alike. The law of large numbers is a statement of the first two kinds. The central limit theorem is a statement of the third.

## The law of large numbers

For i.i.d. $X_1, X_2,\ldots$ with mean $\mu$, the sample mean $\bar X_n = \frac1n\sum_iX_i$ converges to $\mu$. The weak law, in probability, follows from Chebyshev in one line when $\sigma^2 < \infty$. The strong law, almost surely, needs only $\mathbb E|X| < \infty$, but its proof is harder.

The LLN is why **empirical risk**, the average loss on the training set, approximates **true risk**, the expected loss on the data distribution, for a **fixed** model chosen independently of the data. The moment you choose the model *using* the data, the training points are no longer an independent sample relative to it, and the LLN no longer applies directly. Closing that gap is the job of the last section.

## The central limit theorem

The LLN says $\bar X_n\to\mu$. The CLT says *how* it fluctuates on the way. If $\sigma^2 < \infty$,
$$\frac{\sqrt n(\bar X_n - \mu)}{\sigma}\xrightarrow{d}\mathcal N(0, 1).$$
So $\bar X_n\approx\mathcal N(\mu,\sigma^2/n)$ for large $n$, *whatever the shape* of the original distribution.

*Why, in one paragraph.* Standardise so that $\mu = 0$ and $\sigma = 1$, and let $\varphi(t) = \mathbb E[e^{itX}]$ be the characteristic function. Then the characteristic function of $S_n = \sqrt n\,\bar X_n$ is $\varphi(t/\sqrt n)^n$. Taylor-expanding, $\varphi(s) = 1 - s^2/2 + o(s^2)$, because the mean is 0 and the variance is 1. So
$$\varphi(t/\sqrt n)^n = \Big(1 - \frac{t^2}{2n} + o(1/n)\Big)^n \to e^{-t^2/2},$$
which is the characteristic function of $\mathcal N(0,1)$, and Lévy's continuity theorem finishes the argument. Only the first two moments survive the limit. That's why the Gaussian is universal.

The CLT justifies the confidence interval $\bar X_n\pm1.96\,\hat\sigma/\sqrt n$, and with it the error bars on every experiment you will ever report. Two caveats matter. Convergence can be **slow** for skewed distributions: the Berry–Esseen theorem bounds the CDF error by $C\rho/(\sigma^3\sqrt n)$ with $\rho = \mathbb E|X - \mu|^3$, so a rare-event indicator with $p = 0.001$ needs a huge $n$. And the CLT **fails** outright without finite variance. The sample mean of $n$ standard Cauchy variables is again standard Cauchy, so averaging doesn't help at all.

:::example An error bar you will use
A model gets 870 of 1,000 test questions right. The estimate is $\hat p = 0.87$, with standard error $\sqrt{0.87\cdot0.13/1000} \approx 0.0106$. The 95% interval is $0.87 \pm 0.021$, or $[0.849, 0.891]$. A competitor at $0.88$ on the same 1,000 questions is not distinguishable from this one by this test alone. (A paired comparison on the same questions can do better. That's DE 201.)
:::

## Concentration: Chernoff and Hoeffding

For any $t > 0$, Markov applied to $e^{tS}$ gives $P(S \ge a) \le e^{-ta}\,\mathbb E[e^{tS}]$. For a sum of independent variables, the expectation factorises into a product, and you then optimise over $t$. This is the **Chernoff method**, and it produces exponentially small tails. The key ingredient for bounded variables is **Hoeffding's lemma**: if $X \in [a, b]$ and $\mathbb EX = 0$, then $\mathbb E[e^{tX}] \le e^{t^2(b-a)^2/8}$. Plugging it in and choosing the best $t$ gives

**Hoeffding's inequality.** For independent $X_i\in[a,b]$,
$$P\big(|\bar X_n - \mu|\ge\varepsilon\big)\le2\exp\Big(-\frac{2n\varepsilon^2}{(b-a)^2}\Big).$$

Unlike the CLT, this is **non-asymptotic**: it holds for every $n$, with no "approximately". And it decays **exponentially** in $n$, far faster than Chebyshev's $1/n$. Invert it: to estimate a probability to within $\pm\varepsilon$ with confidence $1 - \delta$, you need
$$n\ge\frac{\ln(2/\delta)}{2\varepsilon^2}$$
samples. The dependence on $\delta$ is only logarithmic: going from 95% to 99.99% confidence costs about 3 times the samples, not 500 times.

:::check Hoeffding with $\varepsilon = 0.01$ and $\delta = 0.05$: how many samples? How does that compare with the CLT answer?
$n \ge \ln(40)/(2\cdot 10^{-4}) \approx 18{,}445$. The CLT, using the worst-case $\sigma = 0.5$, says $1.96^2\cdot0.25/10^{-4} \approx 9{,}604$. Hoeffding pays about a factor of 2 for being a guarantee rather than an approximation.
:::

## Why this is the foundation of learning theory

Hoeffding controls the gap between training and test error for **one** fixed hypothesis $h$. A learning algorithm chooses among many. Take a union bound over a finite class $\mathcal H$:
$$P\big(\exists h\in\mathcal H: |\widehat{\text{err}}(h) - \text{err}(h)|\ge\varepsilon\big)\le\sum_{h\in\mathcal H}P\big(|\widehat{\text{err}}(h) - \text{err}(h)|\ge\varepsilon\big) \le 2|\mathcal H|e^{-2n\varepsilon^2}.$$
Set the right side equal to $\delta$. With
$$n \ \ge\ \frac{\ln|\mathcal H| + \ln(2/\delta)}{2\varepsilon^2}$$
examples, *every* hypothesis's training error is within $\varepsilon$ of its true error at the same time. So whichever $h$ the algorithm picks, its training error is trustworthy. The price of choosing from a richer class grows only **logarithmically** in its size: a class of $2^{1000}$ hypotheses costs about 693 "extra" units of $\ln|\mathcal H|$, not $2^{1000}$.

This is the PAC learning argument in its simplest form. Replacing $\ln|\mathcal H|$ with the VC dimension or the Rademacher complexity, for infinite classes such as linear classifiers or neural networks, is the subject of the learning theory course. Why huge networks generalise *despite* such bounds being vacuous for them is one of the open questions you will meet there.
