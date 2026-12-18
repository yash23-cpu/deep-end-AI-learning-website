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
