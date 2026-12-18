## The logic of a test

A hypothesis test is a decision rule with controlled error rates. Split the possibilities into a **null hypothesis** $H_0$ (typically "no effect": the models are equally good, the coin is fair) and an alternative $H_1$. Choose a test statistic $T$ and a rejection region $R$. Two errors are possible:

| | $H_0$ true | $H_0$ false |
|---|---|---|
| reject | **type I error** (false positive), rate $\alpha$ | correct; probability = **power** |
| don't reject | correct | **type II error** (false negative), rate $\beta$ |

Tests fix $\alpha$ in advance, conventionally at 0.05, and then try to maximise power. Power grows with sample size and with effect size, and it falls as noise increases. The asymmetry is deliberate: $H_0$ is the claim you will abandon only on strong evidence.

### p-values

The **p-value** is the probability, computed under $H_0$, of a test statistic at least as extreme as the one you observed. It measures how surprising the data would be if $H_0$ were true. Three things it is *not*:

1. It is not $P(H_0 \text{ true}\mid\text{data})$. That would need a prior, as in DE 104's base-rate example.
2. It is not the size of the effect. A tiny effect with huge $n$ gives a tiny $p$. Report effect sizes with intervals.
3. A large p-value is not evidence *for* $H_0$. It may only reflect low power.

One fact makes p-values work as a decision rule. If $H_0$ is true and $T$ is continuous, the p-value is **Uniform$(0, 1)$**, so "reject when $p\le\alpha$" has type I error exactly $\alpha$. That's this module's proof problem, and it is the probability integral transform from DE 104 in disguise.

:::example Power, concretely
You test whether a new model's accuracy exceeds a baseline's known 0.80, using a one-sided $z$-test at $\alpha = 0.05$ on $n$ test items. If the true accuracy is 0.82, the standardised effect is $0.02/\sqrt{0.8\cdot0.2/n}$. Power is about $\Phi\big(0.02\sqrt n/0.4 - 1.645\big)$. With $n = 500$ that's $\Phi(-0.53) \approx 0.30$, so the test usually *misses* a real 2-point improvement. With $n = 2{,}500$ it's $\Phi(0.855) \approx 0.80$. Calculations like this, done *before* collecting data, tell you whether an experiment can possibly answer its question.
:::

### Likelihood ratios are the right currency

The **Neyman–Pearson lemma** says that for two simple hypotheses, the most powerful level-$\alpha$ test rejects when the likelihood ratio $\Lambda(x) = p_1(x)/p_0(x)$ exceeds a threshold. Every good test is a likelihood ratio test, at least approximately, and the **generalised likelihood ratio** statistic $2\log\Lambda$ is asymptotically $\chi^2$ under $H_0$ (Wilks' theorem). The same ratio drives sequential testing (**SPRT**), which stops as soon as the evidence is decisive, and it appears as the density ratios in off-policy reinforcement learning and in GAN theory.

## Permutation tests

To test whether two groups differ without assuming any distribution, start from the null hypothesis that the group labels don't matter. Under it, every relabelling of the pooled data is equally likely. So:

1. Compute the observed statistic, say $d_{\text{obs}} = \bar x - \bar y$.
2. Shuffle the labels $B$ times, recomputing the statistic each time.
3. The p-value is $\dfrac{1 + \#\{b : |d^\ast_b| \ge |d_{\text{obs}}|\}}{1 + B}$.

The "+1" counts the observed labelling as one of the permutations. It guarantees the p-value is never exactly 0, and it keeps the test valid at every $B$. Permutation tests are **exact** under exchangeability, they work for any statistic (medians, AUCs, F1 scores), and they are well suited to comparing models. For paired data, such as two models scored on the same items, permute *within* pairs by randomly swapping each item's two scores. That is the **paired permutation** or sign-flip test.

:::check Why does the permutation test assume *exchangeability* rather than independence?
The null must make every relabelling equally likely. That needs the joint distribution to be invariant under permuting units, which is exchangeability. If units are dependent in a way that labels track, for example time-ordered data with the treatment applied later, shuffling breaks the structure and the test becomes invalid.
:::

## Multiple comparisons

Run 20 independent tests at $\alpha = 0.05$ when every null is true, and the chance of at least one false positive is $1 - 0.95^{20}\approx0.64$. This is how most spurious findings are made, in machine learning as elsewhere: try enough architectures, seeds, prompts or hyperparameters, and one will look significantly better by chance.

**Bonferroni** controls the **family-wise error rate** (FWER), the probability of *any* false positive, by testing each of $m$ hypotheses at $\alpha/m$. The proof is just the union bound, so it holds under any dependence. It's simple and safe but conservative: with $m = 10{,}000$, you need $p < 5\times10^{-6}$.

**Benjamini–Hochberg** (BH) controls the **false discovery rate** (FDR), the expected *fraction* of rejections that are false:
$$\text{FDR} = \mathbb E\Big[\frac{V}{\max(R, 1)}\Big],$$
where $V$ is the number of false rejections and $R$ the number of rejections. Sort the p-values $p_{(1)}\le\cdots\le p_{(m)}$, find the largest $k$ with $p_{(k)}\le\frac{k}{m}q$, and reject the hypotheses with the $k$ smallest p-values. The threshold *rises* with rank: the more small p-values there are, the more lenient each comparison becomes. For independent tests, BH guarantees $\text{FDR} \le \frac{m_0}{m}q \le q$, where $m_0$ is the number of true nulls. It is far more powerful than Bonferroni when many hypotheses are tested, and it is standard in genomics.

:::pitfall Step-up, not stop-at-first-failure
BH finds the *largest* $k$ satisfying the condition and rejects everything up to it, even if some smaller-ranked p-values individually miss their own thresholds. Stopping at the first failure gives a different and less powerful procedure. The lab's test case is built to catch exactly this mistake.
:::

> **The garden of forking paths** (Gelman and Loken). Even without explicitly running many tests, every data-dependent analysis choice (which metric, which subset, which checkpoint, which seed to report) is an implicit comparison, and nominal p-values no longer mean what they claim. The defences are to pre-register the analysis, hold out a final test set that is touched exactly once, report all runs, and treat leaderboards built by repeated submission to one test set with suspicion. They overfit to the test set through the analyst.
