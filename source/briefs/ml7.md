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
