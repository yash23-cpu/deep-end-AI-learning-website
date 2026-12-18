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
