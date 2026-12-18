## The three-way split and what each part is for

- **Training set**: fit the parameters.
- **Validation set** (or cross-validation): choose hyperparameters, architectures and early-stopping points. Every choice made by looking at it leaks information into the model, so its error is optimistically biased for the final system.
- **Test set**: estimate the performance of the *final* chosen system, once. If you look at test results and then go back to change the model, the test set has become a validation set, and you no longer have an unbiased estimate of anything.

Why does looking cause bias? Suppose you evaluate 50 configurations that are all truly equal at 80% accuracy on a 1,000-example validation set. Each measured accuracy has a standard error of about 1.3 points. The *maximum* of 50 such noisy measurements is typically about $2.25$ standard errors above the truth, so roughly 83%. Selecting the best looks like an improvement even when there is nothing to find. This is the **winner's curse**, and it is why the selected model must be re-evaluated on fresh data.

**Adaptive overfitting** at community scale happens when a benchmark's test set is reused for years by thousands of researchers. Recht et al. (2019) built new test sets for CIFAR-10 and ImageNet following the original collection protocols, and found accuracy drops of 3 to 15 percentage points. Reassuringly, the *ranking* of models was largely preserved, and the drop came mostly from the new sets being slightly harder, not from overfitting the old test set. The lesson cuts both ways: benchmarks are more robust than feared, and absolute numbers are less portable than claimed.

## Leakage

**Leakage** is information available during training that would not be available at prediction time. It makes a model look far better than it will be. Kapoor and Narayanan (2023) found leakage errors in hundreds of published papers across 17 fields. The common forms:

- **Preprocessing leakage**: scaling, imputation or feature selection fitted on all the data before splitting (module 4).
- **Duplicate leakage**: duplicates or near-duplicates across splits. This is rampant in web-scraped datasets, and it is the core problem of **LLM benchmark contamination**, where test questions appear in pretraining text.
- **Target leakage**: features that encode the label, such as a "received treatment X" flag when predicting the diagnosis that triggers X.
- **Temporal leakage**: random splits of time-ordered data let the model train on the future.
- **Group leakage**: the same patient, user, speaker or document appearing in both train and test. The model can memorise the individual instead of learning the task.

The fix is always the same: **split by the unit you need to generalise across.** If deployment means new patients next year, then the test set must contain different patients, from later.

:::check A model predicting hospital readmission scores 0.93 AUC with a random split of visits and 0.71 with a split by patient. Which number should you report, and what explains the gap?
0.71. With a random split, the same patients appear on both sides, and the model learns patient-specific patterns (chronic conditions, frequent visitors) that won't transfer to new patients. The gap measures how much the first number was memorisation.
:::

## Comparing two models properly

Both models are evaluated on the **same** test examples, so their errors are correlated: hard examples tend to be hard for both. A paired analysis uses that correlation, and an unpaired one throws it away.

**McNemar's test.** Count the disagreements: $n_{01}$ examples where A is wrong and B is right, and $n_{10}$ where A is right and B is wrong. Examples where both are right or both are wrong carry no information about which model is better. Under the null of equal accuracy, each disagreement is equally likely to go either way, so $n_{01}\sim\text{Binomial}(n_{01} + n_{10}, \tfrac12)$, and the continuity-corrected statistic
$$\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}}$$
is approximately $\chi^2_1$. The exact binomial test is better when there are few disagreements.

:::example Why pairing matters
Two models with accuracies 0.85 and 0.87 on 1,000 examples. Unpaired, the difference has a standard error of about $\sqrt{(0.85\cdot0.15 + 0.87\cdot0.13)/1000} \approx 0.0155$, so a 2-point gap is about 1.3 standard errors: not significant. But suppose they disagree on only 60 examples, splitting 20 and 40. McNemar gives $(20 - 1)^2/60 \approx 6.0$, with $p \approx 0.014$. The difference is concentrated where it can be detected. The same data support opposite conclusions depending on whether you use the pairing.
:::

Beyond a single test, report **variance across random seeds**. In deep learning, retraining with a different seed (initialisation, data order, dropout) can move results by more than the claimed improvement. Several seeds, with means and intervals, are the minimum. If compute allows only one run per method, say so, and temper the claims.

## Distribution shift

The train/test paradigm assumes the test data come from the training distribution. In deployment they rarely do. The standard taxonomy:

- **Covariate shift**: $p(x)$ changes but $p(y\mid x)$ doesn't. Example: a model trained on daytime photos is deployed at night.
- **Label shift**: $p(y)$ changes but $p(x\mid y)$ doesn't. Example: disease prevalence rises during an outbreak.
- **Concept drift**: $p(y\mid x)$ itself changes. Example: what counts as spam evolves, and fraudsters adapt to the detector.

Importance weighting by $w(x) = p_{\text{test}}(x)/p_{\text{train}}(x)$ corrects covariate shift in principle, but it has enormous variance when the distributions differ much: the effective sample size $(\sum w)^2/\sum w^2$ collapses. The honest practice is to evaluate on data that resemble deployment, to break results down by subgroup, and to state plainly which distribution your numbers apply to.

## Calibration

A classifier is **calibrated** if its confidence means what it says: among predictions made with confidence 0.8, about 80% are correct. Formally, $P(\hat y = y\mid \hat p = c) = c$. Modern neural networks are often *overconfident* (Guo et al., 2017), and LLMs fine-tuned with RLHF often lose the calibration their base models had.

**Measure it** with a reliability diagram: bin the predictions by confidence and plot accuracy against mean confidence per bin. The **expected calibration error** (ECE) is the bin-size-weighted average gap $\sum_b\frac{|B_b|}{n}|\text{acc}(B_b) - \text{conf}(B_b)|$. Its value depends on the binning, so report the bin count.

**Fix it cheaply** with **temperature scaling**: divide all logits by a single scalar $T > 0$ fitted to minimise validation NLL. $T > 1$ softens overconfident predictions. Because dividing by $T$ preserves the order of the logits, the predicted class never changes, so accuracy is untouched. Only the confidence moves. It's one parameter, so it can't overfit the validation set in any meaningful way, and it usually removes most of the miscalibration.

:::pitfall Calibration is not accuracy, and accuracy is not calibration
A model that always predicts the base rate (say 0.7 for the majority class) on every input is perfectly calibrated and useless. A highly accurate model can be badly overconfident. Report both, and add a **proper scoring rule** such as log loss or the Brier score, which rewards calibration and sharpness together.
:::
