## Measuring what agents can do

Evaluating an agent is harder than evaluating a model's answer. The agent acts over many steps, in an environment that responds, and success may be defined by the state of the world at the end rather than by any text it writes. A good agent benchmark needs realistic tasks, an environment that can be reset, and an automatic, trustworthy check of success. Each of the benchmarks in this module's readings makes different choices about these three.

**SWE-bench** (Jimenez et al., 2024) collected 2,294 real GitHub issues from twelve popular Python repositories, each paired with the pull request that resolved it. The agent receives the repository and the issue and must produce a patch; success means the repository's own tests, including tests added by the real fix, pass. When it was released, the best model resolved under 2% of issues. Later analysis found that some tasks had underspecified issues or tests that rejected valid solutions, and a human-validated subset of 500, **SWE-bench Verified**, became the standard. Test-based grading has a characteristic weakness: a patch can pass the tests without fixing the issue, or the agent can modify the tests.

**τ-bench** (Yao et al., 2024) simulates customer-service domains, retail and airline, with a database, tools governed by a policy document, and a *user* played by another language model, so the agent must gather information through conversation. Success is checked by comparing the database's final state with the expected one. **GAIA** (Mialon et al., 2023) poses questions that are conceptually simple for people but require browsing, file handling and multi-step reasoning; humans scored 92%, GPT-4 with plugins 15%. **WebArena** (Zhou et al., 2023) hosts realistic websites (a store, a forum, a code host, a map) for agents to operate; the best GPT-4 agent succeeded on about 14% of tasks against 78% for humans.

## Reliability: pass^k

A deployed agent serves many users, so what matters is not whether it *can* succeed but whether it succeeds *every time*. τ-bench introduced **pass^k**, the probability that $k$ independent attempts at the same task all succeed, with the unbiased estimator $\binom ck/\binom nk$ from $c$ successes in $n$ runs, proved in this module. Its results were sobering: in the retail domain the best model then available succeeded on under half the tasks, and its pass^8 was below 25%. Reliability engineering, the field behind DE 503's failure rates, speaks of "nines": 99% and 99.9% availability differ by a factor of ten in downtime. Agents are, for now, measured in single nines.

## Time horizons

How should progress on such different benchmarks be summarised? METR (Kwa et al., 2025) proposed measuring tasks by how long they take skilled humans, from seconds to many hours, and fitting, for each model, a logistic curve of success probability against the logarithm of human task time. The **50% time horizon** is the task length at which the model succeeds half the time. Across frontier models from 2019 to 2025, this horizon doubled roughly every seven months, and faster in 2024 and 2025; Claude 3.7 Sonnet's was about 50 minutes. The lab fits the logistic by Newton's method, reads off horizons at different reliabilities, and estimates the doubling time.

The method's assumptions deserve scrutiny, and the paper discusses them. Human time is only a proxy for difficulty; the tasks are mostly software and research engineering, self-contained and automatically scorable, unlike much real work; and an 80% horizon is several times shorter than the 50% one, since demanding reliability shrinks it sharply. Extrapolating an exponential trend years ahead is a forecast, not a measurement.

:::check Model A reaches 62% on a benchmark at \$0.40 per task; model B reaches 64% at \$6.00. Which is better?
It depends on the use, and the question cannot be answered from accuracy alone. Kapoor et al.'s point is that the comparison must be made on the cost–accuracy plane: if running A five times and taking a verified answer reaches 70% for \$2.00, B is dominated.
:::

## Agents that matter

Kapoor et al. (2024) reviewed agent benchmarks and found recurring problems. Many papers reported accuracy without cost, although accuracy can often be bought with more calls: simple baselines that retry or sample several times and vote rivalled elaborate agent architectures at equal cost. Benchmarks often lacked held-out tasks, so agents could overfit to them, sometimes by hard-coding shortcuts. And many results were not reproducible because of unreported settings. Their recommendations: report a **Pareto frontier** of cost against accuracy, compare against strong simple baselines, keep held-out sets that match the intended generality, and publish enough to reproduce the evaluation.

:::pitfall The protocol is part of the score
"Resolves 50% of SWE-bench Verified" means different things with one attempt or with the best of ten, with or without access to the hidden tests, with a time limit of ten minutes or ten hours. When you compare agents, compare their protocols first.
:::

## Building your own

For the project, the lessons combine into a checklist: define success as a checkable property of the final state; write tasks that a strong human could do and that have unambiguous answers; audit a sample of tasks for impossibility; run each task several times and report pass^k; report cost; keep a held-out split; and read the transcripts, because aggregate numbers hide the failure modes that tell you what to fix.

## The lab

You will implement pass^k and verify that it is unbiased, model compounding and retries, fit METR-style logistic curves and time horizons, estimate a doubling time, and compute a cost–accuracy Pareto frontier.
