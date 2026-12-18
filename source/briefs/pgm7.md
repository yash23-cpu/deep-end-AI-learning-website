## Seeing versus doing

Every model so far answers questions of the form "given that I observe $X = x$, what should I believe about $Y$?" Many of the questions people actually care about are different: "if I *make* $X = x$, what will happen to $Y$?" Will this drug lower mortality? Will this feature change raise retention? Will this intervention on a model's activations change its output? The first is a question about **conditioning**, $P(Y\mid X = x)$. The second is about **intervention**, written $P(Y\mid do(X = x))$, and in general the two differ.

The difference is **confounding**. In observational data, patients who receive a treatment may be sicker (or healthier) than those who don't, so comparing outcomes mixes the treatment's effect with the effect of whatever led to treatment. Randomised controlled trials break that link by assigning treatment with a coin, which is why they are the gold standard. Causal inference asks when, and how, the same answer can be recovered from observational data.

## Structural causal models

Pearl's framework (*Causality*, 2000; *The Book of Why*, 2018) represents causal knowledge as a **structural causal model**: each variable is a function of its direct causes and an independent noise term, $X_i = f_i(\text{pa}_i, U_i)$. The associated DAG is a **causal graph**, a Bayesian network (module 1) whose edges mean direct causation.

An **intervention** $do(X = x)$ replaces $X$'s equation with the constant $x$, cutting every arrow into $X$ and leaving every other mechanism unchanged. In the resulting **mutilated graph**, the distribution of everything else is $P(\cdot\mid do(X = x))$. The **average treatment effect** of a binary treatment $T$ on an outcome $Y$ is
$$\text{ATE} = \mathbb E[Y\mid do(T = 1)] - \mathbb E[Y\mid do(T = 0)].$$

## The backdoor criterion

A set $Z$ satisfies the **backdoor criterion** relative to $(T, Y)$ if no variable in $Z$ is a descendant of $T$, and $Z$ blocks (in the d-separation sense of module 1) every path from $T$ to $Y$ that starts with an arrow *into* $T$. These "backdoor paths" carry the spurious, non-causal association. If $Z$ satisfies the criterion, then
$$P(y\mid do(t)) = \sum_zP(y\mid t, z)P(z).$$
This is the **adjustment formula**: estimate the effect within each stratum of $Z$, then average the strata according to their prevalence in the whole population, not among the treated. An equivalent estimator is **inverse propensity weighting**: with propensity score $e(z) = P(T = 1\mid z)$,
$$\text{ATE} = \mathbb E\Big[\frac{TY}{e(Z)}\Big] - \mathbb E\Big[\frac{(1 - T)Y}{1 - e(Z)}\Big].$$
Reweighting makes the treated and untreated groups look like the whole population with respect to $Z$.

:::example Simpson's paradox: kidney stones
A 1986 study compared two treatments for kidney stones. Overall, treatment B succeeded more often (289 of 350, 83%, against 273 of 350, 78%, for A). But for small stones A did better (93% against 87%), and for large stones A also did better (73% against 69%). How can A win in both groups and lose overall? Doctors gave the more invasive treatment A mostly to the harder, large-stone cases. Stone size is a confounder: it affects both the treatment choice and the outcome. Adjusting for it, A's success rate is about 5 percentage points higher. The data alone cannot tell you whether to aggregate or stratify. The causal graph can: stone size causes treatment, so it lies on a backdoor path and must be adjusted for.
:::

:::pitfall Adjusting for everything is not safe
"Control for as many variables as possible" is wrong. Adjusting for a **mediator** (a variable on the causal path from $T$ to $Y$) removes part of the effect you want to measure. Adjusting for a **collider** (a common effect of $T$ and $Y$, or of their causes) opens a path that was blocked and creates a spurious association: module 1's explaining away. The lab demonstrates this: with a treatment that has no effect at all, stratifying on a collider produces a large "effect". Choose adjustment sets from the graph, not from a list of available columns.
:::

:::check In the graph $T\to M\to Y$, $T\leftarrow Z\to Y$, which of $\{\}$, $\{Z\}$, $\{M\}$ and $\{Z, M\}$ satisfy the backdoor criterion?
Only $\{Z\}$. The empty set leaves the backdoor path $T\leftarrow Z\to Y$ open. Any set containing $M$ includes a descendant of $T$, which the criterion forbids, because conditioning on the mediator blocks part of the causal effect.
:::

## Beyond adjustment

When no adjustment set is observed, other strategies can still identify the effect. The **front-door criterion** uses a mediator that is fully observed and unconfounded. **Instrumental variables** use a variable that affects the treatment but affects the outcome only through it (a lottery for school places, or a genetic variant in Mendelian randomisation). **Regression discontinuity** and **difference-in-differences** exploit the structure of policies over thresholds and time. Pearl's **do-calculus** gives three rules that decide, for any causal graph, whether an interventional distribution is identifiable from observational data, and the algorithm of Shpitser and Pearl (2006) finds the formula when it is.

The **potential outcomes** framework (Neyman, Rubin) formalises the same ideas with counterfactual variables $Y(1)$ and $Y(0)$, the outcomes a unit *would* have under each treatment. Its key assumption, **ignorability** ($Y(t)\perp T\mid Z$), is the backdoor criterion in different notation, and the two frameworks are now largely unified.

## Causality in machine learning

Machine learning models learn associations, which is why they fail when the world changes: a pneumonia-risk model once learned that asthma *lowers* risk, because asthmatic patients were sent straight to intensive care (Caruana et al., 2015). Causal ideas appear throughout modern AI: in invariant risk minimisation and other attempts at out-of-distribution generalisation, in uplift modelling and A/B-test analysis, in off-policy evaluation for reinforcement learning (the Hadal zone), and in **mechanistic interpretability**, whose central method, **activation patching**, is literally a $do$-intervention on a network's internal variables to measure their causal effect on the output.

## In the lab

You will implement the naive difference in means, the backdoor adjustment formula and inverse propensity weighting for discrete adjustment variables. The tests reproduce Simpson's paradox on the kidney stone data, recover a known causal effect from confounded simulated data, and show that adjusting for a collider manufactures an effect that does not exist.
