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
