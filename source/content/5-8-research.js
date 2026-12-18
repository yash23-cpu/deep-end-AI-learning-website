DE.course({
id:"research",code:"DE 508",zone:5,order:8,title:"Research Practicum",
tagline:"How research is actually done: rigorous comparisons, efficient search, debugging, ablations, writing and review, and choosing what to work on. It ends with an original project of your own.",
modeled:[["Stanford CS 197, Computer Science Research","https://cs197.stanford.edu/"],["Google Research, Deep Learning Tuning Playbook","https://github.com/google-research/tuning_playbook"]],
texts:[["Hamming, The Art of Doing Science and Engineering (1997; Stripe Press 2020)","https://press.stripe.com/the-art-of-doing-science-and-engineering"],["Nielsen, Principles of Effective Research (2004, free)","https://michaelnielsen.org/blog/principles-of-effective-research/"]],
prereq:["dl","agents"],
intro:md`The rest of Deep End teaches what is known. This course teaches how to find out something new, and how to convince other people that you have. It is the craft knowledge that research groups pass on informally: how many seeds an experiment needs and why the best of fifty configurations always looks better than it is; how to search hyperparameters without wasting a cluster; how to find the bug before it becomes a paper; how to attribute a gain to its parts when they interact; how to write so that a tired reviewer understands, and how noisy that reviewer is; and how to choose problems worth years of your life.

Every module is grounded in evidence about research itself, from the reproducibility studies of deep reinforcement learning to the NeurIPS peer-review experiments, and in the methods of neighbouring fields: experimental design from agricultural statistics, the Shapley value from cooperative game theory, MinHash from web search, decision analysis from economics, and Hamming's reflections from Bell Labs. It follows Stanford's CS 197 and the Google tuning playbook. It assumes DE 401 and DE 504.

**Format.** Six modules with labs that turn each lesson into code: power analysis and robust aggregates, successive halving and Bayesian optimisation, gradient checks and near-duplicate detection, Shapley ablations and factorial designs, a peer-review simulator with reviewer-bias correction, and Thompson sampling over research directions. The final project is an original piece of research, preregistered, written up and released on GitHub.`,
modules:[
{id:"rp1",title:"Rigour: seeds, variance and honest comparisons",
brief:md`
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
`,
read:[
{min:40,t:"Henderson et al., Deep Reinforcement Learning that Matters (2018)",u:"https://arxiv.org/abs/1709.06560",req:true},
{min:45,t:"Agarwal, Schwarzer, Castro, Courville and Bellemare, Deep Reinforcement Learning at the Edge of the Statistical Precipice (2021)",u:"https://arxiv.org/abs/2108.13264",req:true},
{min:45,t:"Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks (2021)",u:"https://arxiv.org/abs/2103.03098",req:true},
{min:30,t:"Lipton and Steinhardt, Troubling Trends in Machine Learning Scholarship (2018)",u:"https://arxiv.org/abs/1807.03341",req:false},
{min:30,t:"Dodge et al., Show Your Work: Improved Reporting of Experimental Results (2019)",u:"https://arxiv.org/abs/1909.03004",req:false},
{min:30,t:"Pineau et al., Improving Reproducibility in Machine Learning Research (2020)",u:"https://arxiv.org/abs/2003.12206",req:false}],
ex:[
{t:"num",q:md`Runs of a method have a standard deviation of 2 points across seeds. How many seeds per method does a two-sided test at $\alpha = 0.05$ need for 80% power to detect a 1-point improvement, using $n = 2(z_{0.975} + z_{0.8})^2\sigma^2/\delta^2$?`,a:63,tol:0,why:md`$2(1.960 + 0.842)^2\times4 = 62.8$, rounded up. Most papers use three to five seeds, enough to detect only effects of about two standard deviations.`},
{t:"num",q:md`Two configurations have the same true accuracy, and each validation score carries independent noise with standard deviation 0.5 points. By how much does the better-looking one's validation score exceed the truth, on average? (4 decimal places)`,a:0.282095,tol:2e-4,why:md`$E[\max(X, Y)] = \sigma/\sqrt\pi$ for two independent $\mathcal N(0, \sigma^2)$ variables. With fifty configurations the inflation is over two standard deviations, which is why the test set must not be used for selection.`},
{t:"num",q:md`What is the interquartile mean of the eight scores 1, 2, …, 8?`,a:4.5,tol:1e-9,why:md`Drop the lowest and highest quarter, two scores each, and average 3, 4, 5 and 6.`},
{t:"mc",q:md`What did Agarwal et al. recommend for reporting results from few runs per task?`,o:["Interval estimates from a stratified bootstrap, robust aggregates such as the interquartile mean, and performance profiles, rather than point estimates of the mean or median","Reporting only the best seed","Using the median over tasks because it is robust","Running a single seed per task across many tasks"],a:0,why:md`They showed that rankings of published deep RL algorithms on Atari 100k changed once uncertainty was accounted for. The median is robust to outliers but has high variance, and it ignores performance on half the tasks.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Henderson et al. found that two groups of five seeds of the same algorithm could produce learning curves that appear significantly different","Variance from data splits and initialisation can exceed the differences reported between methods","Tuning the proposed method more than the baselines biases comparisons in its favour","A p-value below 0.05 means the improvement is large enough to matter","Reporting the full distribution of results over tuning budget, as Dodge et al. suggest, makes comparisons fairer"],a:[0,1,2,4],why:md`Significance and size are different questions. Report effect sizes with intervals.`},
{t:"proof",q:md`Let $X$ and $Y$ be independent $\mathcal N(0, \sigma^2)$. Prove that $E[\max(X, Y)] = \sigma/\sqrt\pi$.`,sol:md`For any reals, $\max(x, y) = \tfrac12(x + y) + \tfrac12|x - y|$. Taking expectations, the first term vanishes. $X - Y\sim\mathcal N(0, 2\sigma^2)$, and for $Z\sim\mathcal N(0, s^2)$, $E|Z| = s\sqrt{2/\pi}$. So
$$E[\max(X, Y)] = \tfrac12\sqrt2\,\sigma\sqrt{2/\pi} = \sigma/\sqrt\pi.\ ∎$$

This is the smallest case of the winner's curse: whenever you choose among noisy measurements, the chosen one is biased upwards, which economists call the winner's curse in auctions and statisticians call selection bias. The lab measures it for fifty configurations.`}
],
lab:{title:"Lab: power, selection bias and robust aggregates",pkgs:["numpy"],
prompt:md`1. \`norm_cdf(x)\` via \`math.erf\` and \`norm_ppf(p)\` by bisection on $[-10, 10]$.
2. \`welch_t(a, b)\`: the Welch $t$ statistic and Welch–Satterthwaite degrees of freedom, as \`(t, df)\`.
3. \`seeds_needed(effect, sd, alpha=0.05, power=0.8)\`: $\lceil2(z_{1-\alpha/2} + z_{\text{power}})^2\sigma^2/\delta^2\rceil$.
4. \`expected_max_noise(k, sd, trials, rng)\`: Monte Carlo estimate of the expected maximum of \`k\` independent $\mathcal N(0, \text{sd}^2)$ draws, using one \`rng.standard_normal((trials, k))\` call.
5. \`iqm(x)\`: the mean after removing \`int(0.25 * n)\` values from each end of the sorted data; \`stratified_bootstrap_ci(scores, stat, reps, rng, alpha=0.05)\` for a \`(runs, tasks)\` array, resampling runs independently within each task with \`rng.integers\`, returning the percentile interval of \`stat\`; and \`prob_improvement(x, y)\` $= P(X > Y) + \frac12P(X = Y)$ over all pairs.`,
starter:md`import math
import numpy as np

def norm_cdf(x):
    pass

def norm_ppf(p):
    pass

def welch_t(a, b):
    pass

def seeds_needed(effect, sd, alpha=0.05, power=0.8):
    pass

def expected_max_noise(k, sd, trials, rng):
    pass

def iqm(x):
    pass

def stratified_bootstrap_ci(scores, stat, reps, rng, alpha=0.05):
    pass

def prob_improvement(x, y):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
assert abs(norm_ppf(0.975) - 1.959964) < 1e-5 and abs(norm_cdf(0) - 0.5) < 1e-12
a = rng.normal(1, 1, 10); b = rng.normal(0, 2, 30)
t, df = welch_t(a, b)
va, vb = a.var(ddof=1) / 10, b.var(ddof=1) / 30
assert np.isclose(t, (a.mean() - b.mean()) / np.sqrt(va + vb)) and 9 <= df <= 38, "Welch degrees of freedom lie between the smaller sample's and the pooled"
assert seeds_needed(1.0, 1.0) == 16 and seeds_needed(0.5, 1.0) == 63, "halving the effect quadruples the seeds"
n = seeds_needed(1.0, 1.0); hits = 0
for _ in range(2000):
    x, y = rng.normal(1, 1, n), rng.normal(0, 1, n)
    hits += abs(welch_t(x, y)[0]) > 1.96
assert 0.72 < hits / 2000 < 0.88, f"the computed sample size gives about 80% power ({hits / 2000})"
assert np.isclose(expected_max_noise(2, 1.0, 200000, rng), 1 / np.sqrt(np.pi), atol=0.01), "E max of two standard normals is 1/sqrt(pi)"
assert expected_max_noise(50, 0.5, 20000, rng) > 1.0, "tuning 50 configurations on a noisy validation set inflates the best score by two noise sds"
assert iqm([0, 1, 2, 3, 4, 5, 6, 100]) == 3.5, "the interquartile mean ignores the outlier"
sc = rng.normal(0.5, 0.1, size=(10, 5))
lo, hi = stratified_bootstrap_ci(sc, iqm, 500, rng)
assert lo < iqm(sc) < hi and hi - lo < 0.15
sc2 = sc.copy(); sc2[:, 0] = 0.5
idx_used = []
def spy(s):
    idx_used.append(np.allclose(s[:, 0], 0.5)); return float(np.mean(s))
stratified_bootstrap_ci(sc2, spy, 20, rng)
assert all(idx_used), "runs are resampled within each task, so a constant task stays constant"
assert prob_improvement([2, 3], [1, 1]) == 1.0 and prob_improvement([1], [1]) == 0.5
assert np.isclose(prob_improvement(rng.normal(0, 1, 400), rng.normal(0, 1, 400)), 0.5, atol=0.05)
print("all good")
`,
solution:md`import math
import numpy as np


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def norm_ppf(p):
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def welch_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return float(t), float(df)


def seeds_needed(effect, sd, alpha=0.05, power=0.8):
    z = norm_ppf(1 - alpha / 2) + norm_ppf(power)
    return int(math.ceil(2 * (z * sd / effect) ** 2))


def expected_max_noise(k, sd, trials, rng):
    return float(np.mean(np.max(sd * rng.standard_normal((trials, k)), axis=1)))


def iqm(x):
    x = np.sort(np.asarray(x, float).ravel())
    c = int(0.25 * len(x))
    return float(np.mean(x[c:len(x) - c]))


def stratified_bootstrap_ci(scores, stat, reps, rng, alpha=0.05):
    scores = np.asarray(scores, float)
    runs, tasks = scores.shape
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, runs, size=(runs, tasks))
        vals.append(stat(np.take_along_axis(scores, idx, axis=0)))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def prob_improvement(x, y):
    x, y = np.asarray(x, float)[:, None], np.asarray(y, float)[None, :]
    return float(np.mean((x > y) + 0.5 * (x == y)))
`}},
{id:"rp2",title:"Search: random search, early stopping and Bayesian optimisation",
brief:md`
## Search is most of the work

Hyperparameters, such as the learning rate, its schedule, weight decay, batch size and warm-up, often matter as much as the architecture. The Google tuning playbook estimates that a large share of practitioners' compute goes into finding them. Doing this well is a research skill in its own right: careless search wastes resources, and unequal search produces false conclusions, as the next module shows.

## Random beats grid

Bergstra and Bengio (2012) made a simple observation. In most problems only a few hyperparameters matter much, but you do not know in advance which. A grid of $9$ points over two hyperparameters tries only three values of each. If only one matters, you have spent nine trials to learn about three values. Nine random points try nine distinct values of each. More generally, the probability that at least one of $n$ random trials lands in the best fraction $q$ of the space is $1 - (1 - q)^n$, independent of the dimension: 60 random trials find the top 5% with 95% probability. Grid search's cost grows exponentially with dimension, a form of the **curse of dimensionality**. Quasi-random sequences, such as Sobol points, spread trials more evenly still and are what the tuning playbook recommends for exploration.

Search on the right scale. Learning rates and weight decays vary over orders of magnitude and should be searched on a log scale; a uniform search over $[10^{-5}, 10^{-1}]$ spends 90% of its trials above $10^{-2}$.

## Stopping bad runs early

Most configurations are clearly bad long before training ends. **Successive halving** exploits this: start many configurations on a small budget, keep the best $1/\eta$ of them, multiply the budget by $\eta$, and repeat. With 81 configurations and $\eta = 3$, five rounds each cost the same as one full run, so the whole search costs five full runs instead of 81. The risk is that early rankings mislead, for example when a high learning rate looks bad early but wins late. **Hyperband** (Li et al., 2017) hedges by running successive halving with several trade-offs between the number of configurations and the starting budget. The idea is the same as the **multi-armed bandit** problem in statistics: allocate trials adaptively to the options that look promising.

## Bayesian optimisation

When each evaluation is expensive, it pays to think hard about where to evaluate next. **Bayesian optimisation** fits a surrogate model, usually a Gaussian process, to the results so far, and chooses the next point by maximising an **acquisition function** that balances a good predicted value against uncertainty. **Expected improvement** is the expected amount by which the new point beats the best so far, under the surrogate's posterior; the proof in this module derives its closed form,
$$\mathrm{EI}(x) = (f^* - \mu(x))\Phi(z) + \sigma(x)\varphi(z),\qquad z = \frac{f^* - \mu(x)}{\sigma(x)}.$$
Snoek, Larochelle and Adams (2012) showed that this approach could tune neural networks better than human experts. The method originated in geostatistics, where **kriging**, the Gaussian-process interpolation that mining engineers used to estimate ore grades between boreholes, is the same mathematics.

:::example When not to use Bayesian optimisation
Gaussian processes scale cubically with the number of observations and work best in up to about twenty dimensions. With cheap evaluations, many parallel workers or many hyperparameters, random or quasi-random search with early stopping is usually better. Bayesian optimisation shines when each evaluation takes hours and there are a handful of knobs.
:::

## Transfer across scale

For large models you cannot tune at full size. Under standard parameterisations, the optimal learning rate drifts as width grows. Yang et al. (2022) showed that under the **maximal update parameterisation** (μP) it stays approximately fixed, so hyperparameters tuned on a small proxy model transfer zero-shot to a much larger one. Combined with scaling laws from DE 503, this is how frontier labs choose hyperparameters for runs they can afford only once.

:::pitfall Tuning on the test set by another name
Every look at a held-out score that influences a decision turns it into a validation score. Running Bayesian optimisation against the test set, or re-running a search until the test result looks good, contaminates it as surely as training on it.
:::

## The lab

You will implement successive halving and check its budget, a Gaussian-process posterior with Cholesky factorisation, expected improvement checked against Monte Carlo, and a Bayesian optimisation loop that beats random search on a multimodal function at equal budget.
`,
read:[
{min:40,t:"Bergstra and Bengio, Random Search for Hyper-Parameter Optimization (JMLR 2012)",u:"https://www.jmlr.org/papers/v13/bergstra12a.html",req:true},
{min:45,t:"Li, Jamieson, DeSalvo, Rostamizadeh and Talwalkar, Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization (2017)",u:"https://arxiv.org/abs/1603.06560",req:true},
{min:35,t:"Snoek, Larochelle and Adams, Practical Bayesian Optimization of Machine Learning Algorithms (2012)",u:"https://arxiv.org/abs/1206.2944",req:true},
{min:50,t:"Frazier, A Tutorial on Bayesian Optimization (2018)",u:"https://arxiv.org/abs/1807.02811",req:false},
{min:45,t:"Yang et al., Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (2022)",u:"https://arxiv.org/abs/2203.03466",req:false},
{min:60,t:"Godbole, Dahl, Gilmer, Shallue and Nado, Deep Learning Tuning Playbook (2023)",u:"https://github.com/google-research/tuning_playbook",req:false}],
ex:[
{t:"num",q:md`Successive halving starts 81 configurations at budget 1 and keeps the best third while tripling the budget, until one remains. What total budget does it use?`,a:405,tol:0,why:md`Five rounds: $81\times1$, $27\times3$, $9\times9$, $3\times27$ and $1\times81$, each costing 81. Running all 81 to budget 81 would cost 6561.`},
{t:"num",q:md`What is the probability that at least one of 60 random trials lands in the best 5% of the search space? (4 decimal places)`,a:0.953930,tol:2e-4,why:md`$1 - 0.95^{60}$. This does not depend on the dimension of the space, which is Bergstra and Bengio's argument in one line.`},
{t:"num",q:md`What is the expected improvement when the posterior mean equals the best value so far and the posterior standard deviation is 1? (4 decimal places)`,a:0.398942,tol:2e-4,why:md`With zero mean improvement, $\mathrm{EI} = \sigma\varphi(0) = 1/\sqrt{2\pi}$.`},
{t:"mc",q:md`Why does random search beat grid search with the same number of trials when only a few hyperparameters matter?`,o:["A grid tries only a few distinct values of each important hyperparameter, repeating them across unimportant ones, while every random trial tries a new value of each","Random search uses more compute per trial","Grid search cannot be parallelised","Random search uses gradient information"],a:0,why:md`A 3 × 3 grid tries three learning rates; nine random trials try nine. Bergstra and Bengio called this low effective dimensionality.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Hyperband runs successive halving with several trade-offs between the number of configurations and the starting budget","Expected improvement trades off exploitation (low mean) against exploration (high uncertainty)","Gaussian-process Bayesian optimisation scales easily to thousands of hyperparameters","Under μP, the optimal learning rate found on a narrow model approximately transfers to a wide one","Early-stopping methods assume that rankings at small budgets are informative about rankings at large budgets"],a:[0,1,3,4],why:md`GP-based methods are best with up to about twenty dimensions; exact inference costs cubic time in the number of observations.`},
{t:"proof",q:md`Let $f\sim\mathcal N(\mu, \sigma^2)$ with $\sigma > 0$, and let $f^*$ be the best value so far (for minimisation). Prove that $E[\max(f^* - f, 0)] = (f^* - \mu)\Phi(z) + \sigma\varphi(z)$ with $z = (f^* - \mu)/\sigma$.`,sol:md`Write $f = \mu + \sigma u$ with $u\sim\mathcal N(0, 1)$. The improvement is positive exactly when $u < z$, so
$$E[\max(f^* - f, 0)] = \int_{-\infty}^z(f^* - \mu - \sigma u)\varphi(u)\,du = (f^* - \mu)\Phi(z) - \sigma\int_{-\infty}^zu\varphi(u)\,du.$$
Since $\varphi'(u) = -u\varphi(u)$, the last integral is $-\varphi(z)$. Hence $\mathrm{EI} = (f^* - \mu)\Phi(z) + \sigma\varphi(z)$. ∎

The first term rewards a low predicted value, the second uncertainty. Both are increasing in their argument, so EI never prefers a point that is worse in mean and less uncertain.`}
],
lab:{title:"Lab: successive halving and Bayesian optimisation",pkgs:["numpy"],
prompt:md`1. \`successive_halving(configs, loss_fn, min_budget, eta=3)\`: evaluate every surviving configuration with \`loss_fn(config, budget)\`, keep the best \`len // eta\` (at least one, stable ordering), multiply the budget by \`eta\`, and stop after evaluating a single survivor. Return \`(best config, total budget spent)\`.
2. \`rbf(A, B, ls, sf2)\` and \`gp_posterior(Xtr, ytr, Xte, ls, sf2, noise)\` returning the posterior mean and variance, via a Cholesky factorisation.
3. \`expected_improvement(mu, sigma, best, xi=0.0)\` for minimisation.
4. \`bayes_opt(f, grid, n_init, n_iter, rng, ls, sf2, noise)\`: choose \`n_init\` distinct grid points with \`rng.choice(len(grid), n_init, replace=False)\`, then repeatedly fit the GP to the standardised observations and evaluate the unvisited grid point with the highest EI. Return \`(xs, ys)\` in evaluation order.`,
starter:md`import math
import numpy as np

def successive_halving(configs, loss_fn, min_budget, eta=3):
    pass

def rbf(A, B, ls, sf2):
    pass

def gp_posterior(Xtr, ytr, Xte, ls, sf2, noise):
    pass

def _phi(z):
    pass

def _Phi(z):
    pass

def expected_improvement(mu, sigma, best, xi=0.0):
    pass

def bayes_opt(f, grid, n_init, n_iter, rng, ls, sf2, noise):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
true = rng.uniform(0, 1, 81)
calls = []
def loss_fn(c, b):
    calls.append(b); return true[c] + rng.normal(0, 0.3 / np.sqrt(b))
best, spent = successive_halving(list(range(81)), loss_fn, 1, 3)
assert calls[:81] == [1] * 81 and calls[81:108] == [3] * 27 and len(calls) == 81 + 27 + 9 + 3 + 1, "81, 27, 9, 3, 1 configurations at budgets 1, 3, 9, 27, 81"
assert spent == 405 and spent < 81 * 81 / 10, "five rounds of equal cost, a sixteenth of evaluating everything fully"
assert true[best] < np.sort(true)[5], "and it still finds one of the best configurations"
X = np.linspace(0, 1, 6)[:, None]; y = np.sin(6 * X[:, 0])
mu, var = gp_posterior(X, y, X, 0.2, 1.0, 1e-8)
assert np.allclose(mu, y, atol=1e-4) and np.all(var < 1e-4), "a noiseless GP interpolates and is certain at the data"
mu2, var2 = gp_posterior(X, y, np.array([[3.0]]), 0.2, 1.0, 1e-8)
assert abs(mu2[0]) < 1e-6 and np.isclose(var2[0], 1.0), "far from data it reverts to the prior"
mc = np.mean(np.maximum(0.3 - rng.normal(0.5, 0.4, 400000), 0))
assert np.isclose(float(np.asarray(expected_improvement(0.5, 0.4, 0.3))), mc, atol=2e-3), "EI equals E[max(best - f, 0)] under the posterior"
assert expected_improvement(np.array([0.0, 0.0]), np.array([0.1, 1.0]), 0.0)[1] > expected_improvement(np.array([0.0, 0.0]), np.array([0.1, 1.0]), 0.0)[0], "more uncertainty, more expected improvement"
f = lambda x: np.sin(3 * x) + 0.3 * (x - 2) ** 2 + 0.1 * np.cos(17 * x)
grid = np.linspace(0, 4, 401); fmin = f(grid).min()
bo, rs = [], []
for s in range(6):
    r = np.random.default_rng(s)
    xs, ys = bayes_opt(f, grid, 3, 9, r, 0.4, 1.0, 1e-6)
    assert len(xs) == 12 and len(set(np.round(xs, 6))) == 12
    bo.append(ys.min() - fmin); rs.append(f(r.choice(grid, 12, replace=False)).min() - fmin)
assert np.mean(bo) < np.mean(rs) / 3 and np.median(bo) < 0.02, f"BO beats random search at equal budget ({np.mean(bo):.4f} vs {np.mean(rs):.4f})"
print("all good")
`,
solution:md`import math
import numpy as np


def successive_halving(configs, loss_fn, min_budget, eta=3):
    alive = list(configs)
    budget, spent = min_budget, 0.0
    while True:
        losses = [loss_fn(c, budget) for c in alive]
        spent += budget * len(alive)
        if len(alive) == 1:
            return alive[0], spent
        order = np.argsort(losses, kind="stable")
        keep = max(1, len(alive) // eta)
        alive = [alive[i] for i in order[:keep]]
        budget *= eta


def rbf(A, B, ls, sf2):
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
    return sf2 * np.exp(-0.5 * d2 / ls ** 2)


def gp_posterior(Xtr, ytr, Xte, ls, sf2, noise):
    K = rbf(Xtr, Xtr, ls, sf2) + noise * np.eye(len(Xtr))
    Ks = rbf(Xte, Xtr, ls, sf2)
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, ytr))
    v = np.linalg.solve(L, Ks.T)
    mu = Ks @ alpha
    var = sf2 - np.sum(v ** 2, axis=0)
    return mu, np.maximum(var, 1e-12)


def _phi(z):
    return np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)


def _Phi(z):
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))


def expected_improvement(mu, sigma, best, xi=0.0):
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    imp = best - mu - xi
    z = imp / sigma
    return imp * _Phi(z) + sigma * _phi(z)


def bayes_opt(f, grid, n_init, n_iter, rng, ls, sf2, noise):
    grid = np.asarray(grid, float).reshape(-1, 1)
    idx = list(rng.choice(len(grid), n_init, replace=False))
    ys = [f(grid[i, 0]) for i in idx]
    for _ in range(n_iter):
        y = np.array(ys)
        m, s = y.mean(), y.std() + 1e-9
        mu, var = gp_posterior(grid[idx], (y - m) / s, grid, ls, sf2, noise)
        ei = expected_improvement(mu, np.sqrt(var), ((y - m) / s).min())
        ei[idx] = -1
        i = int(np.argmax(ei))
        idx.append(i)
        ys.append(f(grid[i, 0]))
    return grid[idx, 0], np.array(ys)
`}},
{id:"rp3",title:"Debugging: sanity checks, leakage and deduplication",
brief:md`
## Silent failure

Ordinary software fails loudly: a crash, an exception, a wrong answer on a test. Neural network code usually fails silently. A wrong sign in a gradient, a mask applied to the wrong axis, a learning rate a factor of ten too high, labels shuffled independently of inputs: each may still produce a loss that decreases and a model that works, just worse than it should. Karpathy's "recipe" is a catalogue of defences, and its central advice is to build trust incrementally, checking each piece in isolation before combining them. This module turns that advice into tests.

## Checks before training

**Look at the data.** Before writing a model, read examples, plot distributions, and check labels by hand. Many papers' errors trace back to data that nobody looked at.

**Check the initial loss.** A freshly initialised classifier should be nearly uniform, so the first cross-entropy should be close to $\ln C$ for $C$ classes. A much larger value means badly scaled logits; a much smaller one suggests the labels leak into the inputs.

**Check gradients.** Compare analytic gradients with central differences $(f(x + \epsilon) - f(x - \epsilon))/2\epsilon$, whose error is of order $\epsilon^2$. A relative error near $10^{-7}$ is correct; $10^{-2}$ is a bug. Automatic differentiation makes this rarer, but custom layers, fused kernels and hand-written backward passes still need it.

**Overfit one batch.** Train on a handful of examples until the loss is essentially zero. A correct model with enough capacity must be able to memorise eight examples, even with random labels. If it cannot, something between the data, the model and the optimiser is broken, and the tiny problem lets you find it in seconds.

**Find the learning-rate range.** Smith's range test trains briefly at increasing learning rates and plots the loss. Too small and nothing happens; too large and the loss explodes. A good learning rate sits somewhat below the point where the loss is lowest, before it turns upward.

:::example Ablate to zero
A powerful debugging habit is to replace components with trivial versions and check that behaviour changes as predicted. Zero the input: does the model reach the loss of predicting the label prior? Shuffle labels: does validation accuracy fall to chance? If performance survives the removal of the input, the model is reading something it should not.
:::

## Leakage

**Leakage** is any path by which information about the evaluation targets reaches the model during training or selection. Kapoor and Narayanan (2023) surveyed applied machine learning across seventeen scientific fields and found leakage affecting hundreds of papers, in many cases reversing their conclusions. Common forms are: duplicates or near-duplicates across splits; features that are computed using future information or the label itself; normalisation statistics computed on all data before splitting; patients, users or documents split across train and test at the level of records rather than entities; and model selection on the test set.

Duplicates are surprisingly common. Barz and Denzler found that about 3% of CIFAR-10 and 10% of CIFAR-100 test images have near-duplicates in the training set. Lee et al. (2022) found that standard language-model corpora contain large numbers of near-duplicate documents, including copies of evaluation examples, and that deduplicating them reduced memorisation and made evaluation more trustworthy.

## Deduplication at scale

Exact duplicates are found by hashing a normalised form of each item: lowercase, strip punctuation, collapse whitespace. Near-duplicates need a similarity measure. Represent each document by its set of word $k$-grams (**shingles**) and measure overlap with the **Jaccard similarity** $|A\cap B|/|A\cup B|$. Comparing every pair is impossible for billions of documents, so Broder's **MinHash**, invented in 1997 to find near-duplicate web pages for the AltaVista search engine, summarises each set by the minimum of several random hash functions. The proof in this module shows that two sets' minima agree with probability equal to their Jaccard similarity, so the fraction of agreeing minima is an unbiased estimate. Banding the signatures, a form of **locality-sensitive hashing**, then finds similar pairs without comparing all of them.

:::pitfall Fresh test sets
Recht et al. collected new test sets for CIFAR-10 and ImageNet following the original procedures. Accuracy dropped by 3 to 15 points, though the ranking of models was largely preserved. Years of adaptive reuse of a fixed test set, and subtle distribution shift, both erode what a benchmark number means. When you can, evaluate on data collected after your method was designed.
:::

## The lab

You will write a gradient checker that catches a sign error, a small multilayer perceptron with hand-written backpropagation that passes it and memorises random labels, a learning-rate range test, exact leak detection with normalisation, and MinHash similarity estimation over shingles.
`,
read:[
{min:30,t:"Karpathy, A Recipe for Training Neural Networks (2019)",u:"https://karpathy.github.io/2019/04/25/recipe/",req:true},
{min:30,t:"Smith, Cyclical Learning Rates for Training Neural Networks (2017)",u:"https://arxiv.org/abs/1506.01186",req:true},
{min:40,t:"Lee et al., Deduplicating Training Data Makes Language Models Better (2022)",u:"https://arxiv.org/abs/2107.06499",req:true},
{min:45,t:"Kapoor and Narayanan, Leakage and the Reproducibility Crisis in ML-based Science (2023)",u:"https://arxiv.org/abs/2207.07048",req:false},
{min:25,t:"Barz and Denzler, Do We Train on Test Data? Purging CIFAR of Near-Duplicates (2020)",u:"https://arxiv.org/abs/1902.00423",req:false},
{min:40,t:"Recht, Roelofs, Schmidt and Shankar, Do ImageNet Classifiers Generalize to ImageNet? (2019)",u:"https://arxiv.org/abs/1902.10811",req:false}],
ex:[
{t:"num",q:md`A freshly initialised 10-class classifier should output nearly uniform probabilities. What cross-entropy loss should the first batch show? (4 decimal places)`,a:2.302585,tol:2e-4,why:md`$\ln10$. A first loss of 40 means the logits are badly scaled; a first loss far below $\ln10$ suggests label leakage.`},
{t:"num",q:md`What is the Jaccard similarity of $\{a, b, c, d\}$ and $\{c, d, e, f\}$? (4 decimal places)`,a:0.333333,tol:2e-4,why:md`Two shared elements out of six in the union.`},
{t:"num",q:md`MinHash estimates Jaccard similarity as the fraction of $k$ independent hash functions whose minima agree. What is the standard error with $k = 128$ when the true similarity is 0.5? (4 decimal places)`,a:0.044194,tol:2e-4,why:md`Each agreement is Bernoulli($J$), so the standard error is $\sqrt{J(1 - J)/k} = \sqrt{0.25/128}$.`},
{t:"mc",q:md`Karpathy's recipe suggests overfitting a single small batch before training on the full data. Why?`,o:["A correct model and training loop must be able to drive the loss on a handful of examples to nearly zero; if it cannot, there is a bug, and finding it on a tiny problem is fast","Overfitting one batch improves generalisation","It initialises the weights better","It estimates the test error"],a:0,why:md`It separates "my code is wrong" from "my model is not good enough". Most silent failures in deep learning are of the first kind.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Lee et al. found near-duplicates of test examples in standard language-model training sets, and that deduplication reduced memorised output","Kapoor and Narayanan documented leakage affecting hundreds of papers in fields that apply machine learning","A gradient check with central differences has error of order ε², so it can detect small bugs","Recht et al. found that ImageNet models lose accuracy on a newly collected test set, but their ranking is largely preserved","Normalising text before hashing makes exact-duplicate detection miss more duplicates"],a:[0,1,2,3],why:md`Normalisation (lowercasing, removing punctuation and extra whitespace) makes trivially different copies hash identically, so it catches more.`},
{t:"proof",q:md`Let $A$ and $B$ be finite non-empty sets and $\pi$ a uniformly random permutation of $A\cup B$. Prove that $P\big(\min\pi(A) = \min\pi(B)\big) = |A\cap B|/|A\cup B|$.`,sol:md`Let $x$ be the element of $A\cup B$ with the smallest value of $\pi$. Since $\pi$ is uniformly random, $x$ is uniformly distributed over $A\cup B$. If $x\in A\cap B$, it is the minimiser of both sets, so the minima agree. If $x\in A\setminus B$, then $\min\pi(A) = \pi(x) < \min\pi(B)$, because $\pi$ is injective and $x$ beats every element of $B$; similarly for $x\in B\setminus A$. So the minima agree exactly when $x\in A\cap B$, which has probability $|A\cap B|/|A\cup B|$. ∎

Random hash functions behave like random permutations, so averaging agreement over many of them estimates the Jaccard similarity of sets of shingles without comparing the sets directly. Combined with locality-sensitive hashing, this is how trillion-token corpora are deduplicated.`}
],
lab:{title:"Lab: gradient checks, single-batch overfitting and near-duplicate detection",pkgs:["numpy"],
prompt:md`1. \`grad_check(f, grad, x, eps=1e-5)\`: the largest relative error $|n - g|/\max(10^{-8}, |n| + |g|)$ between central differences and \`grad\`.
2. \`mlp_init(sizes, rng)\`: a list of \`(W, b)\` with \`W\` standard normal divided by $\sqrt{\text{fan-in}}$ and zero biases; \`mlp_loss_grad(params, X, y)\`: tanh hidden layers, softmax cross-entropy averaged over the batch, returning \`(loss, grads)\` in the same structure; \`train_tiny(params, X, y, lr, steps)\`, returning \`(new params, list of losses)\` without modifying the inputs; and \`lr_range_test(params, X, y, lrs, steps)\`: the final loss from the same start for each learning rate, with \`inf\` for non-finite results.
3. \`normalize(text)\`: lowercase, replace every character other than letters, digits and spaces with a space, and collapse whitespace; and \`find_exact_leaks(train, test)\`: the indices of test items whose normal form appears in the training set.
4. \`shingles(text, k=3)\`, \`jaccard(a, b)\`, \`minhash(tokens, num_perm=128, seed=0)\` with hashes $(a\cdot h + b) \bmod (2^{61} - 1)$ of \`zlib.crc32\` token hashes and seeded random \`a\`, \`b\`, and \`jaccard_estimate(s1, s2)\`.`,
starter:md`import re
import zlib
import numpy as np

def grad_check(f, grad, x, eps=1e-5):
    pass

def mlp_init(sizes, rng):
    pass

def mlp_loss_grad(params, X, y):
    pass

def train_tiny(params, X, y, lr, steps):
    pass

def lr_range_test(params, X, y, lrs, steps):
    pass

def normalize(text):
    pass

def find_exact_leaks(train, test):
    pass

def minhash(tokens, num_perm=128, seed=0):
    pass

def jaccard(a, b):
    pass

def jaccard_estimate(s1, s2):
    pass

def shingles(text, k=3):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
A = rng.normal(size=(4, 4)); A = A @ A.T
f = lambda x: 0.5 * x @ A @ x + np.sin(x).sum()
assert grad_check(f, lambda x: A @ x + np.cos(x), rng.normal(size=4)) < 1e-6
assert grad_check(f, lambda x: A @ x - np.cos(x), rng.normal(size=4)) > 1e-2, "a sign error is caught"
assert grad_check(f, lambda x: A.T @ x + np.cos(x), rng.normal(size=4)) < 1e-6
params = mlp_init([5, 16, 3], rng)
X = rng.normal(size=(8, 5)); y = rng.integers(0, 3, 8)
loss, grads = mlp_loss_grad(params, X, y)
assert abs(loss - np.log(3)) < 0.5, "initial loss is near log(classes)"
flat = lambda ps: np.concatenate([np.concatenate([W.ravel(), b]) for W, b in ps])
shapes = [(W.shape, b.shape) for W, b in params]
def unflat(v):
    out, i = [], 0
    for (ws, bs) in shapes:
        nw = ws[0] * ws[1]; out.append((v[i:i + nw].reshape(ws), v[i + nw:i + nw + bs[0]])); i += nw + bs[0]
    return out
v0 = flat(params)
assert grad_check(lambda v: mlp_loss_grad(unflat(v), X, y)[0], lambda v: flat(mlp_loss_grad(unflat(v), X, y)[1]), v0) < 1e-5, "backprop matches finite differences"
_, losses = train_tiny(params, X, y, 0.5, 1500)
assert losses[-1] < 0.02, "a correct model can memorise eight random labels: overfit one batch first"
assert np.allclose(flat(params), v0), "training does not modify the caller's parameters"
Xr = rng.normal(size=(200, 5)); yr = (Xr[:, 0] + Xr[:, 1] > 0).astype(int) + (Xr[:, 2] > 1)
pr = mlp_init([5, 16, 3], rng)
with np.errstate(all="ignore"):
    rt = lr_range_test(pr, Xr, yr, [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0], 50)
assert len(rt) == 6 and rt[0] > rt[2] > rt[4] and rt[5] > 5 * rt[4] and rt[5] > rt[0], "too small barely moves, too large blows up"
train = ["The cat sat on the mat.", "Gradient descent converges!", "Hello   World"]
test = ["hello world", "the cat sat on the mat", "something new", "GRADIENT descent converges"]
assert find_exact_leaks(train, test) == [0, 1, 3], "normalised duplicates are leaks"
a = shingles("the quick brown fox jumps over the lazy dog near the old river bank today")
b = shingles("the quick brown fox jumps over the lazy cat near the old river bank today")
j = jaccard(a, b)
est = jaccard_estimate(minhash(a, 256), minhash(b, 256))
assert abs(est - j) < 0.1 and j < 0.8, f"MinHash estimates Jaccard similarity ({est:.2f} vs {j:.2f})"
assert jaccard_estimate(minhash(a, 64), minhash(a, 64)) == 1.0 and jaccard_estimate(minhash(a, 64), minhash(shingles("entirely unrelated words appear in this sentence"), 64)) < 0.1
print("all good")
`,
solution:md`import re
import zlib
import numpy as np


def grad_check(f, grad, x, eps=1e-5):
    x = np.array(x, float)
    g = grad(x)
    num = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e.flat[i] = eps
        num.flat[i] = (f(x + e) - f(x - e)) / (2 * eps)
    return float(np.max(np.abs(num - g) / np.maximum(1e-8, np.abs(num) + np.abs(g))))


def mlp_init(sizes, rng):
    return [(rng.standard_normal((a, b)) / np.sqrt(a), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]


def mlp_loss_grad(params, X, y):
    hs = [X]
    for W, b in params[:-1]:
        hs.append(np.tanh(hs[-1] @ W + b))
    W, b = params[-1]
    z = hs[-1] @ W + b
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    n = len(X)
    loss = float(-np.mean(np.log(p[np.arange(n), y] + 1e-300)))
    d = p.copy()
    d[np.arange(n), y] -= 1
    d /= n
    grads = []
    for li in range(len(params) - 1, -1, -1):
        W, b = params[li]
        grads.append((hs[li].T @ d, d.sum(0)))
        if li > 0:
            d = (d @ W.T) * (1 - hs[li] ** 2)
    return loss, grads[::-1]


def train_tiny(params, X, y, lr, steps):
    params = [(W.copy(), b.copy()) for W, b in params]
    losses = []
    for _ in range(steps):
        loss, grads = mlp_loss_grad(params, X, y)
        losses.append(loss)
        params = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(params, grads)]
    return params, losses


def lr_range_test(params, X, y, lrs, steps):
    out = []
    for lr in lrs:
        _, losses = train_tiny(params, X, y, lr, steps)
        last = losses[-1]
        out.append(last if np.isfinite(last) else np.inf)
    return out


def normalize(text):
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return " ".join(text.split())


def find_exact_leaks(train, test):
    seen = {normalize(t) for t in train}
    return [i for i, t in enumerate(test) if normalize(t) in seen]


def minhash(tokens, num_perm=128, seed=0):
    rng = np.random.default_rng(seed)
    P = (1 << 61) - 1
    a = rng.integers(1, P, num_perm, dtype=np.int64).astype(object)
    b = rng.integers(0, P, num_perm, dtype=np.int64).astype(object)
    hs = [zlib.crc32(t.encode()) for t in set(tokens)]
    return np.array([min((int(ai) * h + int(bi)) % P for h in hs) for ai, bi in zip(a, b)], dtype=object)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def jaccard_estimate(s1, s2):
    return float(np.mean(s1 == s2))


def shingles(text, k=3):
    w = normalize(text).split()
    return [" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))]
`}},
{id:"rp4",title:"Ablations: credit assignment and factorial design",
brief:md`
## What caused the gain?

A typical paper proposes a method with several parts and shows that it beats a baseline. The reader then wants to know which parts matter. The standard answer is an **ablation study**: remove each component in turn and measure the drop. The word comes from neuroscience and surgery, where removing a piece of tissue and observing the deficit was for a century the main way to learn what brain regions do, and it inherits the same weakness: when parts interact, removing one tells you about its role in the presence of the others, not its contribution in general.

## When ablations mislead

Suppose two components help only together, say a new normalisation that matters only with a larger learning rate, each worth nothing alone and 4 points together, and a third adds 1 point independently. Removing either of the first two loses 4 points, so leave-one-out ablations credit each with 4, a total of 9 for a gain of 5. Adding each to the baseline alone shows 0, 0 and 1, a total of 1. Neither method attributes the gain coherently, because the gain is not a sum of separate contributions.

## The Shapley value

Cooperative game theory faced exactly this problem: how to divide the payoff of a coalition among players whose contributions interact. Shapley's answer (1953) averages each player's marginal contribution over every order in which the coalition could be assembled:
$$\phi_i = \sum_{S\subseteq N\setminus\{i\}}\frac{|S|!\,(n - |S| - 1)!}{n!}\big(v(S\cup\{i\}) - v(S)\big).$$
It is the unique attribution satisfying four axioms: the shares add up to the total gain (**efficiency**, the proof in this module), symmetric players receive equal shares, a player that never contributes receives nothing, and attributions for a sum of games add. In the example above, Shapley gives 2, 2 and 1. Leave-one-out and add-one-in are the marginal contributions in orderings where a component comes last or first; Shapley averages over all positions.

Exact Shapley values need the value of every subset, $2^n$ trainings for $n$ components, which is affordable for a handful of components and cheap models. Sampling orderings gives unbiased estimates for more. The same idea underlies SHAP for explaining individual predictions (Lundberg and Lee) and Data Shapley for valuing training examples (Ghorbani and Zou), though in both cases what the "value function" means needs care.

## Factorial designs

Agricultural statistics solved a related problem in the 1920s. Fisher, at the Rothamsted experimental station, realised that varying one factor at a time, such as fertiliser, then seed variety, then irrigation, is both wasteful and blind to interactions. In a **two-level factorial design**, every combination of factors at a low and a high level is run, $2^k$ runs for $k$ factors. Each main effect is the difference between the average response at the high and low levels of that factor, and *every* run contributes to *every* effect, so the standard error of an effect is $2\sigma/\sqrt N$ with $N$ total runs. Interactions are estimated in the same way, from the product of the factors' levels. When $2^k$ is too many, **fractional factorial** designs run a carefully chosen subset, deliberately confounding high-order interactions that are assumed negligible.

For ML ablations this means: when components may interact, run the full grid of on/off combinations with replicates, estimate main effects and interactions with standard errors, and report both. Three components need eight configurations, often fewer total runs than three separate one-at-a-time studies with adequate seeds.

:::check A paper ablates five components one at a time with three seeds each and reports that component C contributes 0.2 points, within noise. What can you conclude?
Little. C may matter only in combination with another component, which a one-at-a-time study cannot detect, and three seeds give little power to detect a small effect anyway. A $2^5$ factorial with a couple of replicates would estimate C's main effect from all 64 runs and reveal interactions.
:::

## Baselines deserve the same care

Melis, Dyer and Blunsom (2018) re-tuned standard LSTM language models with large-scale automatic search and found that they beat several more recent architectures that had been reported as improvements. Narang et al. (2021) tested dozens of proposed transformer modifications in a common codebase and found that most did not transfer. Part of every claimed gain is the extra attention given to the new method. A fair ablation includes a baseline tuned with the same budget.

:::pitfall Retrain, don't just remove
Removing a component from a trained model measures how much the trained model has come to depend on it, not how much it helped training. Dropping a layer from a trained network can be catastrophic even if a network trained without it would be just as good. Decide which question you are asking.
:::

## The lab

You will compute exact Shapley values and compare them with leave-one-out and add-one-in attributions on additive and complementary systems, and run a replicated $2^3$ factorial experiment that recovers planted main effects and an interaction within their standard errors.
`,
read:[
{min:40,t:"NIST/SEMATECH e-Handbook of Statistical Methods, chapter 5: Process Improvement (design of experiments)",u:"https://www.itl.nist.gov/div898/handbook/pri/pri.htm",req:true},
{min:40,t:"Lundberg and Lee, A Unified Approach to Interpreting Model Predictions (2017)",u:"https://arxiv.org/abs/1705.07874",req:true},
{min:35,t:"Melis, Dyer and Blunsom, On the State of the Art of Evaluation in Neural Language Models (2018)",u:"https://arxiv.org/abs/1707.05589",req:true},
{min:35,t:"Narang et al., Do Transformer Modifications Transfer Across Implementations and Applications? (2021)",u:"https://arxiv.org/abs/2102.11972",req:false},
{min:40,t:"Ghorbani and Zou, Data Shapley: Equitable Valuation of Data for Machine Learning (2019)",u:"https://arxiv.org/abs/1904.02868",req:false},
{min:25,t:"Meyes, Lu, de Puiseau and Meisen, Ablation Studies in Artificial Neural Networks (2019)",u:"https://arxiv.org/abs/1901.08644",req:false}],
ex:[
{t:"num",q:md`A left glove is worth nothing alone, as is a right glove; a pair is worth 1. One player holds a left glove, two others each hold a right glove. What is the Shapley value of one of the right-glove holders? (4 decimal places)`,a:0.166667,tol:2e-4,why:md`The left-glove holder gets $2/3$: over the six orderings it completes a pair whenever it does not come first. Each right-glove holder adds value only when it follows the left glove and precedes the other right glove, in one of six orderings. Scarcity is rewarded.`},
{t:"num",q:md`Responses have noise standard deviation 2, and a two-level factorial experiment has 64 runs. What is the standard error of a main effect, $2\sigma/\sqrt N$?`,a:0.5,tol:1e-9,why:md`$4/8$. Every run contributes to every main effect, which is why factorial designs are efficient: one-at-a-time designs spend most runs estimating only one effect each.`},
{t:"num",q:md`In a system where two components give a gain of 4 only together, and a third independently gives 1, what is the sum of the leave-one-out ablation effects of the three?`,a:9,tol:0,why:md`Removing either complement loses 4; removing the third loses 1. The sum, 9, exceeds the total gain, 5: leave-one-out double-counts interactions.`},
{t:"mc",q:md`Melis, Dyer and Blunsom re-tuned LSTM baselines with large-scale automatic hyperparameter search. What did they find?`,o:["Well-tuned standard LSTMs outperformed several more recent architectures that had been reported as improvements, so the apparent progress came partly from tuning effort","Newer architectures were better by a large margin regardless of tuning","LSTMs could not be tuned","Hyperparameters had no effect on language-model perplexity"],a:0,why:md`Narang et al. found something similar for transformer modifications: most did not transfer across codebases. A fair baseline is one tuned with the same budget.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Shapley values are the only attribution satisfying efficiency, symmetry, the null-player property and additivity","Two-level factorial designs can estimate interactions that one-factor-at-a-time designs cannot","If two components only help together, adding each one alone to the baseline shows no gain","Exact Shapley values for n components need a number of evaluations linear in n","An ablation that removes a component and retrains measures something different from one that removes it from a trained model"],a:[0,1,2,4],why:md`Exact Shapley needs up to $2^n$ coalition values, which is why SHAP and Data Shapley use sampling approximations.`},
{t:"proof",q:md`Define the Shapley value as the average marginal contribution over all orderings: $\phi_i = \frac1{n!}\sum_\pi\big(v(P_i^\pi\cup\{i\}) - v(P_i^\pi)\big)$, where $P_i^\pi$ is the set of players before $i$ in ordering $\pi$. Prove efficiency: $\sum_i\phi_i = v(N) - v(\varnothing)$.`,sol:md`Fix an ordering $\pi = (i_1, \ldots, i_n)$ and let $S_k = \{i_1, \ldots, i_k\}$. The marginal contribution of $i_k$ is $v(S_k) - v(S_{k-1})$, and the sum over $k$ telescopes:
$$\sum_{k=1}^n\big(v(S_k) - v(S_{k-1})\big) = v(N) - v(\varnothing).$$
So for each ordering, the marginal contributions of all players sum to $v(N) - v(\varnothing)$. Averaging over the $n!$ orderings and exchanging the sums gives $\sum_i\phi_i = v(N) - v(\varnothing)$. ∎

Leave-one-out effects are the marginal contributions of each player in orderings where it comes last, and add-one-in effects those where it comes first. Each uses a single position; Shapley averages over all of them, which is why its attributions add up and theirs do not.`}
],
lab:{title:"Lab: Shapley ablations and factorial experiments",pkgs:["numpy"],
prompt:md`Value functions \`v\` take a \`frozenset\` of components.

1. \`shapley_values(players, v)\`: exact, as a dict, by summing weighted marginal contributions over subsets.
2. \`leave_one_out(players, v)\` $= v(N) - v(N\setminus\{i\})$ and \`add_one_in(players, v)\` $= v(\{i\}) - v(\varnothing)$, as dicts.
3. \`full_factorial(k)\`: the $2^k\times k$ array of $\pm1$ levels in \`itertools.product([-1, 1], repeat=k)\` order.
4. \`factorial_effects(D, y)\`: main effects $\bar y_{+} - \bar y_{-}$ for each column, as a dict keyed by column, and two-factor interaction effects computed the same way on the product column, keyed by \`(i, j)\` with \`i < j\`; and \`effect_se(sigma, n_runs)\` $= 2\sigma/\sqrt N$.`,
starter:md`import itertools
import math
import numpy as np

def shapley_values(players, v):
    pass

def leave_one_out(players, v):
    pass

def add_one_in(players, v):
    pass

def full_factorial(k):
    pass

def factorial_effects(D, y):
    pass

def effect_se(sigma, n_runs):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
P = ["data", "arch", "aug"]
add = {"data": 3.0, "arch": 1.0, "aug": 0.5}
v_add = lambda S: sum(add[p] for p in S)
for f in (shapley_values, leave_one_out, add_one_in):
    r = f(P, v_add)
    assert all(np.isclose(r[p], add[p]) for p in P), "in an additive world every method agrees"
def v_comp(S):
    return 4.0 * ("data" in S and "arch" in S) + 1.0 * ("aug" in S)
sh, lo, ad = shapley_values(P, v_comp), leave_one_out(P, v_comp), add_one_in(P, v_comp)
assert np.isclose(sum(sh.values()), v_comp(frozenset(P)) - v_comp(frozenset())), "Shapley values add up to the total gain (efficiency)"
assert np.isclose(sh["data"], 2) and np.isclose(sh["arch"], 2) and np.isclose(sh["aug"], 1), "complementary parts split their joint gain"
assert sum(lo.values()) > 5 and sum(ad.values()) < 5, "ablating one part over-credits complements; adding one part under-credits them"
v4 = lambda S: len(S) ** 2
sh4 = shapley_values(list("abcd"), v4)
assert all(np.isclose(x, 4) for x in sh4.values()), "symmetric players get equal shares"
D = full_factorial(3)
assert D.shape == (8, 3) and np.all(D.sum(0) == 0) and np.allclose(D.T @ D, 8 * np.eye(3)), "an orthogonal design"
beta = np.array([2.0, -1.0, 0.0])
reps = 20
Dr = np.repeat(D, reps, axis=0)
y = 10 + Dr @ beta / 2 + 0.75 * Dr[:, 0] * Dr[:, 1] + rng.normal(0, 1, len(Dr))
main, inter = factorial_effects(Dr, y)
se = effect_se(1.0, len(Dr))
assert np.isclose(se, 2 / np.sqrt(160))
assert all(abs(main[j] - beta[j]) < 3 * se for j in range(3)), "main effects recovered"
assert abs(inter[(0, 1)] - 1.5) < 3 * se and abs(inter[(0, 2)]) < 3 * se and abs(inter[(1, 2)]) < 3 * se, "and the planted interaction, which one-at-a-time ablations cannot see"
print("all good")
`,
solution:md`import itertools
import math
import numpy as np


def shapley_values(players, v):
    players = list(players)
    n = len(players)
    phi = {}
    for p in players:
        others = [q for q in players if q != p]
        tot = 0.0
        for k in range(n):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for S in itertools.combinations(others, k):
                S = frozenset(S)
                tot += w * (v(S | {p}) - v(S))
        phi[p] = tot
    return phi


def leave_one_out(players, v):
    full = frozenset(players)
    return {p: v(full) - v(full - {p}) for p in players}


def add_one_in(players, v):
    return {p: v(frozenset([p])) - v(frozenset()) for p in players}


def full_factorial(k):
    return np.array(list(itertools.product([-1, 1], repeat=k)), float)


def factorial_effects(D, y):
    D, y = np.asarray(D, float), np.asarray(y, float)
    k = D.shape[1]
    main = {j: float(y[D[:, j] > 0].mean() - y[D[:, j] < 0].mean()) for j in range(k)}
    inter = {}
    for i, j in itertools.combinations(range(k), 2):
        s = D[:, i] * D[:, j]
        inter[(i, j)] = float(y[s > 0].mean() - y[s < 0].mean())
    return main, inter


def effect_se(sigma, n_runs):
    return float(2 * sigma / math.sqrt(n_runs))
`}},
{id:"rp5",title:"Writing and peer review",
brief:md`
## Writing is part of the research

A result nobody understands has not been communicated, and in practice has not been contributed. Peyton Jones's advice, from decades of writing and reviewing in programming languages, is to write the paper early, before the research is finished, because writing exposes what you do not yet understand and what experiment is missing. A paper should convey one clear idea. The introduction should state the problem, why it matters, and a list of specific, checkable contributions, each a claim the paper then supports. Use examples before generalities. Put the reader's questions in the order they will arise.

## The anatomy of an ML paper

A conventional structure has emerged for good reasons. The **abstract** states the problem, the approach and the main result with numbers. The **introduction** motivates and lists contributions. **Related work** places the paper in context, saying how it differs, not merely citing. The **method** section is precise enough to reimplement. **Experiments** answer questions stated in advance ("Does X improve Y? Is the gain due to Z?"), each with baselines, intervals and ablations. **Limitations** say honestly where the claims stop; reviewers trust papers that state their weaknesses before being asked. Reproducibility checklists, now required at most conferences, list the details that readers need, and Model Cards (Mitchell et al.) extend the idea to released models: intended use, evaluation across groups, and known failures.

:::example Reading a paper
Keshav's three-pass method saves time. The first pass, five minutes, reads the title, abstract, introduction, headings and conclusions, enough to decide whether to continue. The second, an hour, reads the figures and arguments without the proofs. The third reconstructs the work as if you were to redo it, and is where you find the hidden assumptions. Most papers deserve only the first pass.
:::

## Peer review is a noisy measurement

In 2014 the NeurIPS programme chairs, Corinna Cortes and Neil Lawrence, ran an experiment. Ten percent of submissions were reviewed independently by two separate committees. The committees disagreed on about a quarter of the papers in the experiment, and since only about a quarter of submissions are accepted, that meant roughly half of the papers accepted by one committee would have been rejected by the other. Revisiting the data seven years later, they found that the review scores of accepted papers did not predict their eventual citations, though reviewers were reasonably consistent in identifying weak papers. The 2021 repetition, with a much larger conference, found similar levels of inconsistency.

A simple model explains this. If a paper's score is its quality plus independent reviewer noise, and the acceptance threshold sits in the dense middle of the quality distribution, then small amounts of noise reorder the many borderline papers. The lab simulates it: with noise comparable to the spread of quality, about half of accepts change between committees, and more reviewers per paper help only slowly, since the noise falls as $1/\sqrt n$.

## Reviewer bias

Some reviewers are systematically harsh and others lenient. If each paper is scored by a few reviewers and each reviewer scores several papers, the model $s_{pr} = q_p + b_r + \text{noise}$ can be fitted by least squares. The proof in this module shows that the biases are identifiable, up to one shared constant, exactly when the bipartite graph of papers and reviewers is connected; a constraint such as zero average bias pins the constant. This is the same structure as rating chess players from games (Elo) or combining sensor readings with unknown offsets in metrology. In the lab, debiased scores rank papers measurably closer to their true quality than raw averages.

:::check Your paper is rejected with scores of 4, 5 and 6 out of 10. What should you take from it?
The written reviews matter more than the scores. Separate points that reveal a real gap, such as a missing baseline, an unclear method or an overstated claim, from noise. Given the measured inconsistency of review, a borderline rejection is weak evidence about the work's quality. Fix what is real and resubmit.
:::

## Reviewing well

When you review, summarise the paper's claims in your own words first; if you cannot, say so, because that is a finding about the writing. Then judge whether the evidence supports each claim, separating fatal problems from fixable ones. Suggest specific experiments. Be as kind as you would want a reviewer to be, and as rigorous. Shah's survey covers the many systemic problems that program chairs face, from reviewer assignment and strategic behaviour to biases towards well-known authors, and the computational tools being tried to address them.

:::pitfall Writing for yourself
After months on a project, you no longer see what is obvious only to you. Give a draft to someone outside the project and watch where they get lost. Every question they ask marks a place where the paper needs a sentence.
:::

## The lab

You will simulate two independent committees and measure their agreement as noise, acceptance rate and the number of reviewers vary, fit an additive reviewer-bias model by constrained least squares, and use Kendall's $\tau$ to show that debiasing improves the ranking of papers.
`,
read:[
{min:30,t:"Peyton Jones, How to Write a Great Research Paper (talk and slides)",u:"https://www.microsoft.com/en-us/research/academic-program/write-great-research-paper/",req:true},
{min:40,t:"Cortes and Lawrence, Inconsistency in Conference Peer Review: Revisiting the 2014 NeurIPS Experiment (2021)",u:"https://arxiv.org/abs/2109.09774",req:true},
{min:35,t:"Beygelzimer, Dauphin, Liang and Wortman Vaughan, Has the Machine Learning Review Process Become More Arbitrary as the Field Has Grown? The NeurIPS 2021 Consistency Experiment (2023)",u:"https://arxiv.org/abs/2306.03262",req:true},
{min:15,t:"Keshav, How to Read a Paper (2007)",u:"http://ccr.sigcomm.org/online/files/p83-keshavA.pdf",req:false},
{min:60,t:"Shah, An Overview of Challenges, Experiments, and Computational Solutions in Peer Review (2022)",u:"https://www.cs.cmu.edu/~nihars/preprints/SurveyPeerReview.pdf",req:false},
{min:25,t:"Mitchell et al., Model Cards for Model Reporting (2019)",u:"https://arxiv.org/abs/1810.03993",req:false}],
ex:[
{t:"num",q:md`What is Kendall's $\tau$ between the rankings $(1, 2, 3, 4)$ and $(2, 1, 4, 3)$? (4 decimal places)`,a:0.333333,tol:2e-4,why:md`Of six pairs, the first two and the last two are swapped and four agree: $(4 - 2)/6$.`},
{t:"num",q:md`Each reviewer's score is a paper's quality plus independent noise with standard deviation 1.5. What is the standard deviation of the noise in the average of three reviews? (4 decimal places)`,a:0.866025,tol:2e-4,why:md`$1.5/\sqrt3$. Averaging helps only with independent noise; shared biases, such as a whole committee's taste, do not average out.`},
{t:"num",q:md`If two committees each accepted 25% of papers completely at random and independently, what fraction of one committee's accepted papers would the other also accept?`,a:0.25,tol:1e-9,why:md`The acceptance rate itself. Real committees sit between this and 1, and the NeurIPS experiments place them uncomfortably close to the middle.`},
{t:"mc",q:md`In the 2014 NeurIPS experiment, 10% of submissions were reviewed by two independent committees. What did the organisers find?`,o:["About half of the papers accepted by one committee would have been rejected by the other: the committees agreed well on clearly weak papers but were close to random among the borderline","The committees agreed on nearly every accept decision","The committees disagreed on every paper","Accepted papers were cited much more than rejected ones, confirming the decisions"],a:0,why:md`Cortes and Lawrence also found that the scores of accepted papers did not predict later citations. The 2021 repetition found similar inconsistency.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Peyton Jones advises writing the paper early, to clarify the idea and find the gaps in it","A strong introduction states the problem, why it matters, and the specific contributions, ideally as a list that the reader can check","Reviewers' leniency differs, and modelling it from overlapping assignments can make decisions fairer","Because review is noisy, rejection is strong evidence that a paper is wrong","Keshav's three-pass method reads the abstract, introduction, headings and conclusions first, and the details only if warranted"],a:[0,1,2,4],why:md`Noise works both ways: a rejection from one committee says less than it feels like it does.`},
{t:"proof",q:md`Scores follow $s_{pr} = q_p + b_r$ for papers $p$ and reviewers $r$, observed on the edges of a bipartite assignment graph. Prove that if the graph is connected, the observed scores determine $(q, b)$ up to adding a constant $c$ to every $q_p$ and subtracting it from every $b_r$, and that the constraint $\sum_rb_r = 0$ makes them unique.`,sol:md`Let $(q, b)$ and $(q', b')$ both fit, and set $\delta_p = q_p - q'_p$ and $\epsilon_r = b_r - b'_r$. On every edge, $\delta_p + \epsilon_r = 0$. Along a path paper–reviewer–paper, $\delta_p = -\epsilon_r = \delta_{p'}$; so adjacent papers, and by induction all papers in a connected component, share the same $\delta = c$, and all reviewers in it have $\epsilon = -c$. If the graph is connected there is one component, so the difference is exactly the stated shift. The shift changes $\sum_rb_r$ by $-cR$, so requiring the sum to be zero forces $c = 0$. ∎

If the graph is disconnected, each component has its own free constant, and papers in different components cannot be compared: a lenient committee cannot be told apart from strong papers. Assignment algorithms should therefore keep the reviewer–paper graph well connected.`}
],
lab:{title:"Lab: the statistics of peer review",pkgs:["numpy"],
prompt:md`1. \`committee_accepts(quality, n_reviewers, noise_sd, accept_rate, rng)\`: each paper gets \`n_reviewers\` scores $q + \text{noise}$ (one \`rng.standard_normal\` call of shape \`(papers, reviewers)\`); accept the top \`round(rate * papers)\` by mean score; return a set of indices.
2. \`review_overlap(n_papers, n_reviewers, noise_sd, accept_rate, rng)\`: draw standard-normal qualities, run two independent committees, and return the fraction of the first committee's accepts also accepted by the second.
3. \`fit_reviewer_bias(papers, reviewers, scores, n_papers, n_reviewers)\`: least squares for $s = q_p + b_r$ with the extra equation $\sum_rb_r = 0$, returning \`(q, b)\`.
4. \`kendall_tau(a, b)\`: the number of concordant minus discordant pairs, divided by $n(n - 1)/2$.`,
starter:md`import numpy as np

def committee_accepts(quality, n_reviewers, noise_sd, accept_rate, rng):
    pass

def review_overlap(n_papers, n_reviewers, noise_sd, accept_rate, rng):
    pass

def fit_reviewer_bias(papers, reviewers, scores, n_papers, n_reviewers):
    pass

def kendall_tau(a, b):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
assert review_overlap(1000, 3, 0.0, 0.25, rng) == 1.0, "noiseless reviewers always agree"
ov = np.mean([review_overlap(1000, 3, 1.5, 0.25, rng) for _ in range(5)])
assert 0.4 < ov < 0.65, f"with noisy reviewers half the accepted papers change ({ov:.2f})"
assert np.mean([review_overlap(1000, 3, 0.5, 0.25, rng) for _ in range(5)]) > ov + 0.15, "less noise, more agreement"
assert np.mean([review_overlap(1000, 12, 1.5, 0.25, rng) for _ in range(5)]) > ov, "more reviewers average out noise"
npap, nrev = 200, 20
q = rng.standard_normal(npap); bias = rng.normal(0, 1, nrev); bias -= bias.mean()
P, R, S = [], [], []
for p in range(npap):
    for r in rng.choice(nrev, 3, replace=False):
        P.append(p); R.append(r); S.append(q[p] + bias[r] + 0.3 * rng.standard_normal())
qh, bh = fit_reviewer_bias(np.array(P), np.array(R), np.array(S), npap, nrev)
assert np.isclose(bh.sum(), 0, atol=1e-8) and np.corrcoef(bh, bias)[0, 1] > 0.95, "reviewer leniency is identifiable when reviewers share papers"
raw = np.array([np.mean([s for pp, s in zip(P, S) if pp == p]) for p in range(npap)])
assert kendall_tau(qh, q) > kendall_tau(raw, q) + 0.05, "debiased scores rank papers better than raw means"
assert kendall_tau([1, 2, 3], [1, 2, 3]) == 1 and kendall_tau([1, 2, 3], [3, 2, 1]) == -1 and kendall_tau([1, 2, 3, 4], [1, 3, 2, 4]) == 4 / 6
print("all good")
`,
solution:md`import numpy as np


def committee_accepts(quality, n_reviewers, noise_sd, accept_rate, rng):
    scores = quality[:, None] + noise_sd * rng.standard_normal((len(quality), n_reviewers))
    mean = scores.mean(axis=1)
    k = int(round(accept_rate * len(quality)))
    return set(np.argsort(-mean, kind="stable")[:k].tolist())


def review_overlap(n_papers, n_reviewers, noise_sd, accept_rate, rng):
    q = rng.standard_normal(n_papers)
    a = committee_accepts(q, n_reviewers, noise_sd, accept_rate, rng)
    b = committee_accepts(q, n_reviewers, noise_sd, accept_rate, rng)
    return len(a & b) / len(a)


def fit_reviewer_bias(papers, reviewers, scores, n_papers, n_reviewers):
    m = len(scores)
    A = np.zeros((m + 1, n_papers + n_reviewers))
    A[np.arange(m), papers] = 1
    A[np.arange(m), n_papers + np.asarray(reviewers)] = 1
    A[m, n_papers:] = 1
    rhs = np.append(np.asarray(scores, float), 0.0)
    sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
    return sol[:n_papers], sol[n_papers:]


def kendall_tau(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    s = 0.0
    for i in range(n):
        s += np.sum(np.sign(a[i] - a[i + 1:]) * np.sign(b[i] - b[i + 1:]))
    return float(s / (n * (n - 1) / 2))
`}},
{id:"rp6",title:"Strategy: choosing problems and managing a research programme",
brief:md`
## The most important choice

Hamming's lecture "You and Your Research", given at Bellcore in 1986, asks why so few scientists do important work. His answer is not mainly talent. It is the choice of problem. He would sit with chemists at lunch and ask: what are the important problems of your field? Then: why aren't you working on them? An important problem, in his sense, is not merely a famous one but one for which you can see a plausible line of attack. Most researchers, he observed, work on problems they themselves believe to be unimportant.

Schulman's guide gives similar advice for machine learning. Distinguish **idea-driven** research, which follows the literature and looks for improvements, from **goal-driven** research, which starts from a capability you want to exist and works backwards. Goal-driven work is more likely to matter and less likely to be scooped, because few people share your exact goal. Keep a notebook of ideas and results, and revisit the problems you set aside. Work on problems where you have an edge, such as a skill, dataset or perspective that others lack. Sutton's "Bitter Lesson" adds a warning from seventy years of AI: methods that exploit general computation, such as search and learning, have repeatedly beaten methods that encode human knowledge, once enough compute arrives. Ask of any idea whether it will still matter with a hundred times more compute.

## Research as a bandit problem

You have more ideas than time. Each might work with some unknown probability, and you learn about it only by trying. This is the **multi-armed bandit**, a problem first posed for clinical trials, where it matters ethically to stop giving patients the worse treatment as soon as the evidence allows. **Thompson sampling**, from 1933, solves it elegantly: keep a posterior distribution for each option's success rate, draw one sample from each, and pursue the option with the highest sample. Options are chosen with probability equal to the posterior probability that they are best, so effort concentrates on the most promising directions while still occasionally testing the others. The analogy is loose, since research directions are not independent coins, but it captures the right attitude: allocate effort in proportion to belief, and update quickly.

## The value of an experiment

Before running an experiment, ask what you will do differently depending on its result. Decision analysis makes this precise. For actions $a$, uncertain states $s$ with probabilities $p_s$ and payoffs $U(a, s)$, the **expected value of perfect information** is the gain from learning the state before choosing:
$$\mathrm{EVPI} = \sum_sp_s\max_aU(a, s) - \max_a\sum_sp_sU(a, s),$$
which the proof in this module shows is never negative, and is zero when no result would change your decision. It bounds what any pilot experiment is worth. A cheap pilot that could kill a long project is often the most valuable experiment you can run; an expensive experiment whose result would not change your plans is worth nothing, however interesting.

:::check You are deciding whether to spend three months scaling up a method. A one-week pilot at small scale has a 40% chance of showing the method fails. Should you run it?
Almost certainly. If failure at small scale would stop the project, the pilot saves three months with probability 0.4, an expected saving of about five weeks for one week of cost. The calculation changes only if small-scale failure would not change your decision, for example if the method is expected to work only at scale.
:::

## Planning under skew

Research tasks take longer than planned, systematically. Kahneman and Tversky called it the **planning fallacy**: people estimate from a best-case scenario of the task in front of them rather than from the distribution of how long similar tasks took. Durations are right-skewed, often roughly lognormal, so the mean exceeds the median: a task with a median of ten weeks and moderate uncertainty averages nearly fourteen. A sequence of tasks planned from their medians is more likely late than not. **PERT** estimates, $(o + 4m + p)/6$, add a crude correction; simulation does better. Plan from the 80th or 90th percentile when a deadline matters, and use **reference-class forecasting**, which asks how long comparable projects actually took.

:::pitfall Sunk costs
Months already spent on an idea are not a reason to continue. The only question is whether the remaining expected value justifies the remaining cost. Set kill criteria at the start, when you can still judge them clearly.
:::

## The lab

You will run Thompson sampling over research directions and show that it concentrates effort on the best while beating even allocation, compute the expected value of perfect information for a decision, and simulate schedules of lognormal tasks to see why plans from medians run late and how much buffer a 90% deadline needs.
`,
read:[
{min:40,t:"Hamming, You and Your Research (1986)",u:"https://www.cs.virginia.edu/~robins/YouAndYourResearch.html",req:true},
{min:30,t:"Schulman, An Opinionated Guide to ML Research (2020)",u:"http://joschu.net/blog/opinionated-guide-ml-research.html",req:true},
{min:10,t:"Sutton, The Bitter Lesson (2019)",u:"http://www.incompleteideas.net/IncIdeas/BitterLesson.html",req:true},
{min:60,t:"Russo, Van Roy, Kazerouni, Osband and Wen, A Tutorial on Thompson Sampling (2018)",u:"https://arxiv.org/abs/1707.02038",req:false},
{min:30,t:"Nielsen, Principles of Effective Research (2004)",u:"https://michaelnielsen.org/blog/principles-of-effective-research/",req:false},
{min:15,t:"Olah, Research Taste Exercises (2021)",u:"https://colah.github.io/notes/taste/",req:false}],
ex:[
{t:"num",q:md`Two actions have payoffs 10 or −5 (bold) and 2 or 2 (safe) in two equally likely states. With probabilities 0.3 and 0.7 instead, what is the expected value of perfect information? (4 decimal places)`,a:2.4,tol:2e-4,why:md`Without information, the safe action gives 2 versus $3 - 3.5 = -0.5$. With it, $0.3\times10 + 0.7\times2 = 4.4$. A pilot experiment that settles the question is worth up to 2.4.`},
{t:"num",q:md`A task's duration is lognormal with median 10 weeks and log-scale standard deviation 0.8. What is its mean, in weeks? (4 decimal places)`,a:13.771278,tol:2e-3,why:md`$10e^{0.8^2/2}$. Right skew makes the mean exceed the median, so plans built from "most likely" estimates run late on average.`},
{t:"num",q:md`What is the PERT estimate $(o + 4m + p)/6$ for optimistic, most likely and pessimistic durations of 1, 3 and 11 weeks?`,a:4,tol:1e-9,why:md`$(1 + 12 + 11)/6$. The long pessimistic tail pulls the estimate above the mode.`},
{t:"mc",q:md`Hamming asked colleagues at Bell Labs: "What are the important problems of your field, and why aren't you working on them?" What was his point?`,o:["Great work requires deliberately choosing important problems that have a plausible line of attack; most researchers work on problems they know are not important","Everyone should work only on the single most famous open problem","Important problems are always too hard to attempt","Choice of problem matters less than technical skill"],a:0,why:md`Hamming distinguished importance from difficulty: a problem is important only if there is a reasonable attack. Schulman's guide gives the same advice in ML terms: work on problems where you have an edge.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Thompson sampling allocates effort to each option in proportion to its probability of being the best","The expected value of perfect information is never negative","Sutton's Bitter Lesson argues that general methods that scale with computation have historically beaten methods that build in human knowledge","Schulman recommends idea-driven research over goal-driven research for everyone","Planning from median task estimates tends to produce schedules that are more likely late than early"],a:[0,1,2,4],why:md`Schulman describes both styles and argues that goal-driven research, aimed at a capability you want to exist, is more likely to produce work that matters and is less likely to be scooped.`},
{t:"proof",q:md`For a payoff matrix $U(a, s)$ and prior $p$ over states, prove that the expected value of perfect information, $\sum_sp_s\max_aU(a, s) - \max_a\sum_sp_sU(a, s)$, is non-negative.`,sol:md`Let $a^*$ maximise $\sum_sp_sU(a, s)$. For every state, $\max_aU(a, s)\ge U(a^*, s)$. Multiply by $p_s\ge0$ and sum:
$$\sum_sp_s\max_aU(a, s)\ge\sum_sp_sU(a^*, s) = \max_a\sum_sp_sU(a, s).\ ∎$$

Equality holds when one action is best in every state with positive probability: information you would not act on is worthless. That is the test for any proposed experiment: what result would change what you do next?`}
],
lab:{title:"Lab: choosing among research directions under uncertainty",pkgs:["numpy"],
prompt:md`1. \`thompson(true_p, horizon, rng)\`: Beta(1, 1) priors; each step sample all posteriors with one \`rng.beta\` call, pick the argmax, observe success if \`rng.random() < true_p[i]\`, and update. Return \`(pulls per arm, total successes)\`.
2. \`evpi(U, p)\` for a payoff matrix \`U[action, state]\` and prior \`p\`.
3. \`pert_mean(o, m, pe)\`; \`schedule_samples(medians, sigmas, n, rng)\`: total duration of sequential lognormal tasks with the given medians and log-scale standard deviations, from one \`rng.standard_normal((n, tasks))\` call; \`p_on_time(samples, deadline)\`; and \`buffer_for(samples, confidence)\`, the deadline met with that probability.`,
starter:md`import numpy as np

def thompson(true_p, horizon, rng):
    pass

def evpi(U, p):
    pass

def pert_mean(o, m, pe):
    pass

def schedule_samples(medians, sigmas, n, rng):
    pass

def p_on_time(samples, deadline):
    pass

def buffer_for(samples, confidence):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
p = np.array([0.05, 0.1, 0.3, 0.12])
pulls, wins = thompson(p, 2000, rng)
assert pulls.sum() == 2000 and pulls[2] > 1500, "Thompson sampling concentrates effort on the best direction"
assert pulls.min() >= 5, "while still trying the others"
assert wins > 0.9 * 0.3 * 2000 and wins > 1.6 * p.mean() * 2000, "and beats spreading effort evenly"
U = np.array([[10.0, -5.0], [2.0, 2.0]])
assert np.isclose(evpi(U, [0.5, 0.5]), 3.5), "a pilot experiment that resolves the uncertainty is worth 3.5"
assert np.isclose(evpi(U, [1.0, 0.0]), 0) and evpi(U, [0.3, 0.7]) >= 0, "information is worthless when you already know, and never negative"
assert pert_mean(2, 4, 12) == 5
med = [5.0, 10.0, 3.0, 8.0]
s = schedule_samples(med, [0.6] * 4, 200000, rng)
assert np.isclose(np.mean(s), sum(med) * np.exp(0.18), rtol=0.01), "the mean of a lognormal is its median times exp(sigma^2/2)"
assert p_on_time(s, sum(med)) < 0.5, "a plan built from median estimates is more likely late than not"
b = buffer_for(s, 0.9)
assert np.isclose(p_on_time(s, b), 0.9, atol=0.005) and b > 1.3 * sum(med)
print("all good")
`,
solution:md`import numpy as np


def thompson(true_p, horizon, rng):
    k = len(true_p)
    a, b = np.ones(k), np.ones(k)
    pulls = np.zeros(k, int)
    wins = 0
    for _ in range(horizon):
        i = int(np.argmax(rng.beta(a, b)))
        r = rng.random() < true_p[i]
        a[i] += r
        b[i] += 1 - r
        pulls[i] += 1
        wins += int(r)
    return pulls, wins


def evpi(U, p):
    U, p = np.asarray(U, float), np.asarray(p, float)
    without = np.max(U @ p)
    with_info = float(np.sum(p * U.max(axis=0)))
    return float(with_info - without)


def pert_mean(o, m, pe):
    return (o + 4 * m + pe) / 6


def schedule_samples(medians, sigmas, n, rng):
    medians, sigmas = np.asarray(medians, float), np.asarray(sigmas, float)
    return np.sum(medians * np.exp(sigmas * rng.standard_normal((n, len(medians)))), axis=1)


def p_on_time(samples, deadline):
    return float(np.mean(np.asarray(samples) <= deadline))


def buffer_for(samples, confidence):
    return float(np.quantile(samples, confidence))
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`How many seeds per arm are needed to detect an effect of half a standard deviation with 80% power at $\alpha = 0.05$, by the normal approximation?`,a:63,tol:0,why:md`$\lceil2(2.802)^2/0.25\rceil$.`},
{t:"num",q:md`What is the probability that at least one of 30 random trials lands in the best 10% of a search space? (4 decimal places)`,a:0.957609,tol:2e-4,why:md`$1 - 0.9^{30}$.`},
{t:"num",q:md`What is the Jaccard similarity of $\{1, \ldots, 6\}$ and $\{4, \ldots, 9\}$? (4 decimal places)`,a:0.333333,tol:2e-4,why:md`Three shared out of nine.`},
{t:"num",q:md`In the glove game with one left glove and two right gloves, what is the left-glove holder's Shapley value? (4 decimal places)`,a:0.666667,tol:2e-4,why:md`It completes a pair in every ordering except the two where it comes first.`},
{t:"num",q:md`For payoffs $U = \begin{pmatrix}8 & 0\\ 3 & 3\end{pmatrix}$ (rows actions, columns states) and equally likely states, what is the expected value of perfect information?`,a:1.5,tol:1e-9,why:md`$5.5 - 4$.`},
{t:"mc",q:md`A new method beats the baseline by 0.4 points with three seeds each, and the across-seed standard deviation is 0.5. What is the right conclusion?`,o:["The evidence is weak: the difference is within noise, and roughly 25 seeds per arm would be needed for adequate power at this effect size","The method is clearly better","The method is clearly worse","Seeds do not matter if the code is deterministic"],a:0,why:md`$2(2.8)^2(0.5/0.4)^2\approx24.5$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Choosing the best of many configurations on a validation set inflates its validation score","Leave-one-out ablations over-credit complementary components","Overfitting a single batch is a test of the code, not of generalisation","Two independent NeurIPS committees agreed on almost all accepted papers","Thompson sampling keeps exploring options with a small but real chance of being best"],a:[0,1,2,4],why:md`The committees disagreed on about half of accepts.`},
{t:"proof",q:md`Let configurations $i = 1, \ldots, k$ have true scores $\mu_i$ and validation scores $\mu_i + \epsilon_i$ with mean-zero noise, and let $\hat\imath$ maximise the validation score. Prove that $E[\mu_{\hat\imath} + \epsilon_{\hat\imath}]\ge\max_i\mu_i$, so the reported best validation score is optimistically biased.`,sol:md`Let $i^* = \arg\max_i\mu_i$, a fixed index. By definition of $\hat\imath$, $\mu_{\hat\imath} + \epsilon_{\hat\imath}\ge\mu_{i^*} + \epsilon_{i^*}$ for every realisation. Taking expectations, $E[\mu_{\hat\imath} + \epsilon_{\hat\imath}]\ge\mu_{i^*} + E[\epsilon_{i^*}] = \max_i\mu_i$. ∎

Meanwhile the true score of the chosen configuration satisfies $\mu_{\hat\imath}\le\max_i\mu_i$. The gap between what you report and what you get is the reason for a held-out test set touched once.`}
]},
project:{hours:80,title:"An original research project, written up and released",
brief:md`This is the final project of Deep End: a piece of research of your own, carried out to the standard of a workshop paper at a major machine-learning conference.

**Requirements**

1. **A question.** Choose a question that matters to you, informed by the earlier courses: a replication with a twist, a failure mode nobody has measured, a cheaper way to get a known result, or a new phenomenon. Write a one-page proposal stating the question, why it matters, the experiment that would answer it, and what result would change your mind. Estimate the value of the pilot experiment before you run it.
2. **Preregistration.** Before the main experiments, commit to your GitHub repository a short plan: hypotheses, metrics, baselines, the number of seeds from a power analysis, and the analysis you will run. Deviations later are fine if they are reported.
3. **Experiments.** Tune baselines with the same budget as your method. Report every result with intervals across seeds. Include at least one factorial or Shapley-style ablation, and check for leakage or duplication between your training and evaluation data.
4. **Paper.** Eight pages in a standard conference template: introduction with explicit contributions, related work, method, experiments, limitations and broader impact, with a reproducibility checklist.
5. **Review.** Write a full review of your own paper as a sceptical reviewer would, then a response, and revise. If possible, get one external review from someone you trust.
6. **Release.** A public repository with code, configurations, a README that reproduces the main table with one command, and the paper as a PDF. Optionally submit to a workshop or post on arXiv.

**This is what Deep End was for.** Link the repository on your Portfolio; it is the strongest proof of what you have learned.`,
rubric:["A clear, important question with a pilot that justified the main study","A preregistered plan committed before the main experiments","Fair baselines, intervals across seeds, and a factorial or Shapley ablation","Leakage and duplication checks","A complete paper with explicit contributions and honest limitations","A self-review with response and revision","A public, one-command-reproducible repository"]}
});
