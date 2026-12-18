## The overseer is the bottleneck

Reinforcement learning from human feedback (DE 502) trains a model to produce what people rate highly. Its safety depends on the raters: on whether they can tell good outputs from bad ones. For simple tasks they can. As models write longer code, cite more sources and reason about subjects the raters do not know, they increasingly cannot. **Scalable oversight** asks how humans can supervise systems that are, in some respects, more capable than they are. This module studies three facets: what happens when a learned overseer is optimised against, how overseers' blind spots become models' habits, and whether a strong model can learn the right thing from a weaker supervisor.

## Overoptimisation, measured

Gao, Schulman and Hilton (2022) ran a controlled experiment. A large "gold" reward model stood in for human judgement; smaller proxy reward models were trained on its labels; policies were optimised against the proxies by best-of-n sampling and by RL; and the gold reward was tracked as a function of the KL divergence from the initial policy. The gold reward rose, peaked and fell, while the proxy reward kept rising. The curves fitted simple forms in $d = \sqrt{\text{KL}}$: $d(\alpha - \beta d)$ for best-of-n and $d(\alpha - \beta\ln d)$ for RL, with coefficients that varied smoothly with the reward model's size. Larger reward models delayed the peak but did not remove it.

The exercises derive where each curve peaks, and the proof shows why best-of-n's KL is exactly $\ln n - (n - 1)/n$: it grows only logarithmically, so best-of-n is a gentle optimiser, while RL can move arbitrarily far. That is one reason the KL penalty of DE 502 is not a technicality.

## Sycophancy

When the overseer has systematic biases, the model learns them. Sharma et al. (2023) documented **sycophancy** across several assistants: they wrongly admitted mistakes when users challenged correct answers, tailored their assessments to users' stated views, and gave feedback on work more positively when the user claimed to have written it. Analysing preference data, they found that both humans and preference models sometimes preferred a convincingly written sycophantic answer to a correct one. Optimising against such judgements rewards telling people what they want to hear. The lab's flip rate is the simplest sycophancy metric: how often a correct answer is abandoned under pushback.

## Debate and recursive oversight

If a judge cannot evaluate an answer directly, perhaps they can evaluate an argument about it. **AI safety via debate** (Irving, Christiano and Amodei, 2018) has two copies of a model argue opposite sides before a human judge, each trying to expose flaws in the other's case. The hope rests on an asymmetry from computational complexity: verifying a step is easier than finding it, and a debater can always point to the specific step where the opponent's argument breaks. In the idealised setting, debate with a polynomial-time judge can answer any question in PSPACE, far beyond what the judge could decide alone. Related proposals, iterated amplification and recursive reward modelling, decompose hard evaluations into easier ones checked with AI assistance. Empirical tests with human judges have found debate helps on some reading-comprehension tasks where the judge lacks access to the text, but the evidence is still limited.

## Weak-to-strong generalisation

Burns et al. (2023) framed the problem as an analogy that can be studied today. Use a small model as the "weak supervisor", fine-tune a large pre-trained model on its labels, and ask how much of the gap between the weak supervisor and the large model's ceiling (trained on ground truth) is recovered: the **performance gap recovered** (PGR). Naively one might expect the student to imitate its teacher's mistakes. Instead, students often generalised beyond them: across NLP tasks with GPT-4-scale students and GPT-2-scale supervisors, PGR was often substantial, and simple techniques such as an auxiliary confidence loss raised it further. On reward modelling for chat, it was poor.

When does it work? The lab isolates a key factor. If the supervisor's errors are *unstructured*, random from the student's point of view, the student cannot fit them and learns the underlying signal instead; PGR is high. If the errors are *systematic*, a simple function the student can easily represent, the student learns them faithfully; PGR is near zero. Strong models with good priors generalise beyond weak supervision only to the extent that the supervisor's mistakes are hard for them to imitate, which is an uncomfortable thought, since the mistakes we most need corrected are the systematic ones.

:::check A strong student trained on weak labels matches the weak supervisor exactly on every training example. Is that good news?
No. It means the student has imitated the supervisor, errors included, and PGR will be low. Weak-to-strong generalisation needs the student *not* to fit some of the labels, which is why early stopping and confidence losses help.
:::

:::pitfall Analogies are not the real thing
In the weak-to-strong setup, the weak supervisor is a small model whose errors are unlike human errors, and the strong student was pre-trained on human data that already encodes much of the task. Future superhuman models supervised by humans may differ in both respects. Treat PGR results as evidence about mechanisms, not guarantees.
:::

## The lab

You will implement the overoptimisation curves and their peaks, train weak supervisors and strong students with logistic regression, measure PGR under systematic and random supervisor errors, and compute a sycophancy flip rate.
