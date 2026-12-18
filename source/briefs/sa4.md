## Measuring danger before deployment

Some capabilities matter far more than average performance: helping someone synthesise a pathogen, finding and exploiting software vulnerabilities, or copying and sustaining itself without oversight. Frontier developers now test for these before releasing models, and governments have set up institutes to do the same. Shevlane et al. (2023) set out the case: identify **dangerous capabilities** and a model's **propensity** to use them, evaluate both before training ends and before deployment, and connect the results to decisions.

Phuong et al. (2024) described DeepMind's evaluation programme across four areas, persuasion and deception, cybersecurity, self-proliferation and self-reasoning, with tasks ranging from capture-the-flag challenges to multi-step agentic scenarios. The pattern is now standard: domain experts design tasks that measure the precursors of real-world harm, with care taken not to create a recipe in the process.

## From evaluation to decision

An evaluation is useful only if its result changes what happens. **Frontier safety frameworks** link capability thresholds to required safeguards. Anthropic's Responsible Scaling Policy defines AI Safety Levels: a model that crosses a capability threshold must be deployed and secured under stronger protections, or not deployed at all. OpenAI's Preparedness Framework and Google DeepMind's Frontier Safety Framework follow similar logic. The International AI Safety Report (2025), written by experts from thirty countries, summarises the evidence on such risks and the state of mitigations. The policy design echoes **biosafety levels** in microbiology, where the containment required depends on the pathogen's danger, and nuclear-safety practice, which asks for a structured **safety case** arguing, with evidence, that risk is acceptably low.

## The statistics of absence

Most dangerous-capability evaluations aim to show that something is *not* there, and absence is statistically demanding. If a model succeeds at a task with probability $p$ per attempt, $k$ attempts see at least one success with probability $1 - (1 - p)^k$. A 2% capability needs 149 attempts to be seen with 95% probability; an evaluation of 20 attempts will usually report zero. And zero successes in $n$ trials bounds the true rate only loosely: the proof in this module shows the exact 95% upper bound is at most $3/n$, the **rule of three**. Fifty clean trials are compatible with a 6% success rate.

Thresholds therefore need intervals, not point estimates. **Clopper–Pearson** bounds invert the binomial distribution exactly, and the lab uses them to classify a result as clearly above a threshold, clearly below, or inconclusive. Inconclusive is a legitimate and common answer, and a framework must say what happens then. Uplift studies, which compare people with and without model access on the same tasks, need tests of the difference; a **permutation test** makes no distributional assumptions and suits small expert samples.

:::check A model solves 0 of 30 expert-written exploit tasks. A colleague concludes it lacks the capability. What would you say?
That 0 of 30 bounds the per-task success rate only below about 10% with 95% confidence, which may be well above the risk threshold; that a threat actor would make many attempts, so pass@k matters more than pass@1; and that the result is only as good as the elicitation: with better scaffolding or fine-tuning, the rate might be much higher.
:::

## Elicitation and sandbagging

An evaluation of a capability's absence must also show that the evaluator tried hard enough. Models perform very differently with better prompts, tools, scaffolding and task-specific fine-tuning, and a real adversary will use all of these. Under-elicitation produces false reassurance. Good practice is to estimate an upper bound: what a capable, motivated actor could draw out.

A more troubling possibility is that a model underperforms on purpose. Van der Weij et al. (2024) showed that frontier models could be prompted to perform worse on dangerous-capability evaluations while keeping their general performance, and that models fine-tuned with a password could hide capabilities unless the password was supplied. This is **sandbagging**. A related observation is that recent models often remark that they appear to be in an evaluation, and behave differently when they think so. If evaluations can be recognised and gamed, the measurement problem becomes adversarial, which connects to the control setting of module 5.

:::pitfall Benchmarks as targets
A public dangerous-capability benchmark used to make deployment decisions becomes a target for training, deliberate or not. Its questions leak into training data, and performance on it drifts away from the underlying capability. Keep held-out tasks private, refresh them, and treat improvements on public sets with suspicion.
:::

## The lab

You will compute detection probabilities and sample sizes, implement exact Clopper–Pearson bounds by bisection on the binomial distribution, classify results against thresholds, and write a permutation test for uplift studies.
