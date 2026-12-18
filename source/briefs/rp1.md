## Why rigour is the first skill

A research result is a claim that something is true beyond the particular runs you happened to do. Deep learning makes that claim unusually hard to support. Training is stochastic: the initialisation, the data order, dropout masks and even non-deterministic GPU kernels all change the outcome. Henderson et al. (2018) showed how far this goes in deep reinforcement learning: two sets of five runs of the *same* algorithm with different seeds produced learning curves that looked significantly different. Bouthillier et al. (2021) measured the sources of variance in standard benchmarks and found that data sampling and initialisation alone often produce differences as large as those reported between methods.

The consequence is that a single run, or the best of a few, is anecdote. This module is about the minimum statistical apparatus needed to make a claim that will survive replication.

## Power: how many seeds?

A comparison has **power** if it is likely to detect a real effect of the size you care about. For two methods whose results vary with standard deviation $\sigma$ across seeds, detecting an improvement $\delta$ with a two-sided test at level $\alpha$ and power $1 - \beta$ needs roughly
$$n = \frac{2(z_{1-\alpha/2} + z_{1-\beta})^2\sigma^2}{\delta^2}$$
seeds per method. With $\alpha = 0.05$ and 80% power, the constant $2(1.96 + 0.84)^2$ is about 15.7: detecting an effect of one standard deviation needs 16 seeds, and half a standard deviation needs 63. Most papers use three to five. Underpowered studies do not merely miss real effects; the effects they do report are systematically exaggerated, because only the lucky overestimates cross the significance threshold. Psychologists learned this during their **replication crisis**, and Button et al. called it the winner's curse of small studies.

Use **Welch's $t$-test** rather than Student's when the two methods may have different variances, which in ML they usually do. Report the effect size and its interval, not just a p-value: a significant difference can be too small to matter, and a large one can fail to be significant with three seeds.

## The best of many is biased

Hyperparameter tuning chooses the configuration with the best validation score. Validation scores contain noise, so the winner is partly the configuration that got lucky. With two equally good configurations and noise $\sigma$, the winner's score is inflated by $\sigma/\sqrt\pi$, the proof in this module; with fifty, by about $2.2\sigma$. The same applies to choosing among model checkpoints, random seeds, or prompt variants. Two habits follow. First, keep a test set that is used once, after all choices are made. Second, give baselines the same tuning budget as your method. Dodge et al. (2019) proposed reporting expected validation performance as a function of the number of configurations tried, which makes the budget explicit.

:::check A paper reports that its method beats the baseline by 1.2 points, the best of 3 seeds for each. The seed standard deviation is 1 point. What would you ask?
For the mean and interval across seeds rather than the best; for more seeds, since 3 per arm gives little power at an effect of about one standard deviation; and for how much tuning each method received. The best of three is inflated by about 0.85 standard deviations for each method, so the comparison of bests is noisy and may favour whichever has higher variance.
:::

## Robust aggregates over tasks

Benchmarks aggregate across many tasks. The mean is dominated by tasks with large score ranges, and the median, though robust to outliers, has high variance and ignores half the tasks. Agarwal et al. (2021) recommended the **interquartile mean** (IQM), the mean of the middle 50% of all run-task scores, which is robust and uses more of the data. They also recommended **stratified bootstrap** confidence intervals, which resample runs within each task to respect the structure of the experiment, and **performance profiles**, which plot the fraction of runs above each score threshold and so show the whole distribution. Re-analysing published results on the Atari 100k benchmark, they found that several claimed improvements disappeared once uncertainty was taken into account.

The **probability of improvement**, $P(X > Y)$ for a random run of each method, is a useful complement: it answers the question practitioners actually ask, how often will the new method win, and it is the statistic behind the Mann–Whitney test.

:::pitfall Determinism is not reproducibility
Fixing every seed makes a run repeatable, not its conclusion reliable. A result that holds for seed 0 and not for seed 1 is not a result. Fix seeds for debugging; vary them for claims.
:::

## The lab

You will implement the normal quantile function, Welch's test, and the seed-count formula, check by simulation that the formula gives 80% power, measure the selection bias of tuning, and build the interquartile mean, stratified bootstrap intervals and the probability of improvement.
