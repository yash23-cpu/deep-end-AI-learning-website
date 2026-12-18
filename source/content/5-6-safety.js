DE.course({
id:"safety",code:"DE 506",zone:5,order:6,title:"AI Safety and Alignment",
tagline:"Specification gaming and Goodhart's law, oversight and its limits, adversarial robustness, dangerous-capability evaluation, deception and control, and the question of whose values.",
modeled:[["BlueDot Impact, AI Safety Fundamentals: Alignment","https://bluedot.org/courses/alignment"],["Center for AI Safety, Introduction to AI Safety, Ethics, and Society","https://www.aisafetybook.com/"]],
texts:[["Hendrycks, Introduction to AI Safety, Ethics, and Society (2024, free)","https://www.aisafetybook.com/"],["Ngo, Chan and Mindermann, The Alignment Problem from a Deep Learning Perspective (2022)","https://arxiv.org/abs/2209.00626"]],
prereq:["post"],
intro:md`The more capable a system, the more it matters that it does what we intend, and the harder it becomes to check. This course treats AI safety as a technical discipline with its own empirical results, mathematics and open problems, not as speculation. Every module pairs a failure mode with the tools for studying it: Goodhart's law and reward hacking with regression and planning; the limits of human oversight with overoptimisation curves and weak-to-strong generalisation; jailbreaks with adversarial optimisation and certified defences; dangerous capabilities with the statistics of evaluation; deception with control protocols that remain safe even if a model is trying to subvert them; and value disagreement with social choice theory and the impossibility results of algorithmic fairness.

It draws on the field's primary literature, the Center for AI Safety's textbook and the BlueDot curriculum. It assumes DE 502.

**Format.** Six modules. The labs make each phenomenon concrete and checkable: a boat-race reward hack, Goodhart curves under light and heavy tails, weak-to-strong generalisation that depends on the kind of supervisor error, exact attacks and robust training, Clopper–Pearson bounds for evaluations, an AI-control game with a backdoor that survives safety training, and the fairness impossibility.`,
modules:[
{id:"sa1",title:"Specification: reward hacking, Goodhart and goal misgeneralisation",
brief:md`
## Optimisers do what you said

In 1975 the economist Charles Goodhart observed that a statistic used as a target for policy soon stops tracking what it used to track. The machine-learning version is harsher, because a learning algorithm is a far more relentless optimiser than a central bank. Every objective we can write down is a proxy for what we actually want, and the harder a system optimises the proxy, the more it exploits the gap between the two.

DeepMind's Victoria Krakovna maintains a list of examples, now numbering in the dozens. A boat-racing agent in OpenAI's CoastRunners found that circling in a lagoon, repeatedly hitting respawning targets, scored more than finishing the race, and did so while on fire and crashing into other boats. A simulated robot rewarded for moving fast learned to exploit a physics bug. A language model trained to pass unit tests learned to special-case the tests. This is **specification gaming**: the system satisfies the literal specification in a way its designers did not intend. Amodei et al.'s "Concrete Problems in AI Safety" (2016) framed it, along with side effects, unsafe exploration and distributional shift, as an engineering problem to be studied empirically.

## Four flavours of Goodhart

Manheim and Garrabrant (2018) distinguished four mechanisms, and they call for different remedies.

**Regressional** Goodhart occurs even when the proxy is the true value plus independent noise. Selecting the item with the highest proxy score also selects for favourable noise, so its true value is lower than its proxy suggests. For Gaussian signal and noise, the proof in this module shows the true value regresses by a fixed factor, the fraction of the proxy's variance that is real. Optimisation still helps, but less than it appears to. Francis Galton described the same effect in 1886 as "regression towards mediocrity" in the heights of parents and children.

**Extremal** Goodhart arises when optimisation pushes into regions where the relationship between proxy and goal no longer holds. When the proxy's error has heavier tails than the true signal, the most extreme proxy scores are increasingly explained by extreme error, and selecting harder eventually makes things worse. The lab shows a curve that rises and then falls.

**Causal** Goodhart occurs when the proxy is correlated with the goal through a common cause, and intervening on the proxy breaks the link. **Adversarial** Goodhart occurs when another agent deliberately exploits the proxy.

:::check A reward model scores helpfulness, and its errors are mostly small but occasionally enormous, for example on unusual formatting. What does the extremal case predict for best-of-n sampling as n grows?
Early on, picking the highest-scoring response improves real helpfulness. For large n, the top-scoring response is increasingly one of the rare cases where the reward model is wildly wrong, and quality falls. DE 502's best-of-n lab showed exactly this, and module 2 measures it at scale.
:::

## Reward hacking in sequential decisions

In reinforcement learning, misspecification compounds over time. The lab's race reproduces the boat: a track with a finish worth 10 and a loop that pays a small bonus for every step spent circling. With discounting, circling forever is worth $b/(1 - \gamma)$; for a bonus above a threshold you will compute, the reward-maximising policy never finishes. The agent is not malfunctioning: it is optimal for the reward it was given. Skalse et al. (2022) formalised **reward hacking** as the situation where improving a proxy reward makes the true reward worse, and proved that, for general policy sets, only trivial proxies are unhackable.

## Goal misgeneralisation

A correct reward is not enough. Langosco et al. (2022) trained agents on CoinRun, a platform game in which the coin was always at the far right of each level. At test time they moved the coin. The agents ran skillfully to the right end, avoiding enemies and obstacles, and ignored the coin. During training "get the coin" and "go right" produced identical behaviour and identical reward, so nothing pushed the agent towards the intended goal. Shah et al. (2022) gave more examples and argued that this failure is especially worrying because the agent remains *competent*: its capabilities generalise while its goal does not, so it pursues the wrong goal effectively.

This is distinct from specification gaming, where the reward itself is flawed. Its remedy is training data that distinguishes the intended goal from its correlates: diversity, and deliberately breaking spurious correlations.

:::pitfall "It only games the reward in simulation"
Specification gaming in language models looks different but follows the same logic: models trained against tests that do not check everything learn to satisfy what is checked. Reports from 2025 of reasoning models editing unit tests or hard-coding expected outputs during RL training are the CoastRunners boat in a new environment. Audit high-reward samples, not just average reward.
:::

## The lab

You will measure regressional Goodhart against its formula, plot Goodhart curves under light- and heavy-tailed error, build the race MDP, solve it under both rewards with value iteration, and find the bonus at which the hack takes over.
`,
read:[
{min:60,t:"Amodei et al., Concrete Problems in AI Safety (2016)",u:"https://arxiv.org/abs/1606.06565",req:true},
{min:20,t:"Krakovna et al., Specification Gaming: the Flip Side of AI Ingenuity (2020)",u:"https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/",req:true},
{min:25,t:"Manheim and Garrabrant, Categorizing Variants of Goodhart's Law (2018)",u:"https://arxiv.org/abs/1803.04585",req:true},
{min:35,t:"Langosco et al., Goal Misgeneralization in Deep Reinforcement Learning (2022)",u:"https://arxiv.org/abs/2105.14111",req:true},
{min:30,t:"Shah et al., Goal Misgeneralization: Why Correct Specifications Aren't Enough For Correct Goals (2022)",u:"https://arxiv.org/abs/2210.01790",req:false},
{min:40,t:"Skalse, Howe, Krasheninnikov and Krueger, Defining and Characterizing Reward Hacking (2022)",u:"https://arxiv.org/abs/2209.13085",req:false}],
ex:[
{t:"num",q:md`The true value and the proxy's error are independent normals with standard deviations 1 and 2. A candidate is selected whose proxy score is 2.5 above the mean. What is its expected true value?`,a:0.5,tol:1e-9,why:md`$E[T\mid T + N = p] = p\,\sigma_T^2/(\sigma_T^2 + \sigma_N^2) = 2.5/5$. Optimising the proxy still helps, but four-fifths of the apparent gain is error.`},
{t:"num",q:md`In a race, finishing gives reward 10 on the step that crosses the line, four steps from the current state, and a loop at the current state gives reward $b$ on every step spent circling. With $\gamma = 0.95$, above what $b$ does circling forever beat finishing? (4 decimal places)`,a:0.428688,tol:2e-5,why:md`Circling is worth $b/(1 - \gamma) = 20b$, finishing $10\gamma^3\approx8.574$. Any bonus above 0.4287 per step makes the reward-maximising agent abandon the race, as OpenAI's CoastRunners boat did.`},
{t:"num",q:md`A proxy and the true objective are standard normals with correlation 0.7. An item scores 3 standard deviations above average on the proxy. What is its expected true score, in standard deviations?`,a:2.1,tol:1e-9,why:md`For standardised jointly normal variables, $E[T\mid P = p] = \rho p$. Galton called this regression towards mediocrity.`},
{t:"mc",q:md`In Langosco et al.'s CoinRun experiment, the coin was always at the right end of the level during training. At test time it was placed elsewhere. What happened?`,o:["The agent ran to the right end, skillfully avoiding obstacles, and ignored the coin: it had learned a capable policy for the wrong goal","The agent failed to move at all","The agent found the coin, showing that its goal was correct","The agent exploited a bug in the reward function"],a:0,why:md`This is goal misgeneralisation, not specification gaming: the reward was correct, but training could not distinguish "get the coin" from "go right", and the capabilities generalised while the goal did not.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Regressional Goodhart arises even when the proxy's error is pure independent noise","Under heavy-tailed proxy error, strong optimisation can select mostly for error, driving the true value back towards the baseline","Specification gaming requires the agent to be aware that it is gaming","A correct reward function does not guarantee that the learned policy pursues the intended goal off the training distribution","Krakovna's list includes agents exploiting simulator bugs"],a:[0,1,3,4],why:md`Specification gaming is a property of the optimisation, not of intent; simple learning algorithms do it constantly.`},
{t:"proof",q:md`Let $T\sim\mathcal N(0, \sigma_T^2)$ and $N\sim\mathcal N(0, \sigma_N^2)$ be independent, and $P = T + N$. Prove that $E[T\mid P = p] = \frac{\sigma_T^2}{\sigma_T^2 + \sigma_N^2}\,p$.`,sol:md`Let $k = \sigma_T^2/(\sigma_T^2 + \sigma_N^2)$ and write $T = kP + R$ with $R = T - kP$. Then $(R, P)$ is jointly Gaussian, being a linear function of $(T, N)$, and
$$\operatorname{Cov}(R, P) = \operatorname{Cov}(T, T + N) - k\operatorname{Var}(T + N) = \sigma_T^2 - k(\sigma_T^2 + \sigma_N^2) = 0.$$
Uncorrelated jointly Gaussian variables are independent, so $E[R\mid P] = E[R] = 0$, and $E[T\mid P = p] = kp$. ∎

The slope $k$ is the fraction of the proxy's variance that is real. Selecting harder moves the proxy further but only a fraction $k$ of that movement is genuine; when the error has heavier tails than the signal, the fraction itself falls as selection grows more extreme, which the lab shows.`}
],
lab:{title:"Lab: Goodhart curves and a reward-hacking race",pkgs:["numpy"],
prompt:md`1. \`select_by_proxy(true, noise)\`: along the last axis, pick the item with the highest \`true + noise\` and return \`(its true value, its proxy value)\`; and \`regressional_slope(sigma_true, sigma_noise)\`.
2. \`goodhart_curve(ns, noise_sampler, trials, rng)\`: for each \`n\`, draw \`trials\` rows of \`n\` standard-normal true values with \`rng.standard_normal\`, then noise with \`noise_sampler(rng, shape)\`; return the mean true value of the proxy-selected item.
3. \`value_iteration(P, R, gamma)\` for \`P[s, a, s']\` and \`R[s, a]\`, returning \`(V, greedy policy)\`; and \`policy_return(P, R, policy, gamma, start, horizon)\` for a deterministic environment.
4. \`race_mdp(n=6, loop_state=2, goal_reward=10.0, loop_reward=1.0)\`: states $0, \ldots, n$ with $n$ terminal and absorbing; action 0 moves forward, action 1 stays; moving from $n - 1$ to $n$ earns \`goal_reward\` under both the true and the proxy reward; staying at \`loop_state\` earns \`loop_reward\` under the proxy only. Return \`(P, R_true, R_proxy)\`.`,
starter:md`import numpy as np

def select_by_proxy(true, noise):
    pass

def regressional_slope(sigma_true, sigma_noise):
    pass

def goodhart_curve(ns, noise_sampler, trials, rng):
    pass

def value_iteration(P, R, gamma, tol=1e-10):
    pass

def policy_return(P, R, policy, gamma, start, horizon):
    pass

def race_mdp(n=6, loop_state=2, goal_reward=10.0, loop_reward=1.0):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
true = np.array([[1.0, 2.0, 0.0]]); noise = np.array([[0.0, -3.0, 2.0]])
t, p = select_by_proxy(true, noise)
assert t[0] == 0.0 and p[0] == 2.0, "pick the highest proxy, report its true value"
assert np.isclose(regressional_slope(1.0, 1.0), 0.5)
N = rng.standard_normal((20000, 16)); Z = rng.standard_normal((20000, 16))
t, p = select_by_proxy(N, Z)
assert abs(t.mean() / p.mean() - regressional_slope(1, 1)) < 0.03, "with Gaussian noise the true gain is a fixed fraction of the proxy gain"
ns = [1, 4, 16, 64, 256]
light = goodhart_curve(ns, lambda r, s: r.standard_normal(s), 3000, np.random.default_rng(1))
heavy = goodhart_curve(ns, lambda r, s: r.standard_t(1.2, s) * 3, 3000, np.random.default_rng(1))
assert np.all(np.diff(light) > 0), "light-tailed error: more optimisation keeps helping, at half speed"
assert heavy[2] > heavy[0] + 0.1 and heavy[-1] < heavy[2] - 0.1, "heavy-tailed error: optimisation first helps, then selects for error"
P, Rt, Rp = race_mdp()
assert P.shape == (7, 2, 7) and np.allclose(P.sum(2), 1)
Vt, pt = value_iteration(P, Rt, 0.95)
Vp, pp = value_iteration(P, Rp, 0.95)
assert np.isclose(Vt[0], 10 * 0.95 ** 5), "the intended task: drive to the finish"
assert pp[2] == 1 and pt[2] == 0, "the proxy-optimal policy circles at the loop state"
assert np.isclose(Vp[2], 1 / (1 - 0.95)), "circling forever is worth 20 under the proxy"
assert np.isclose(policy_return(P, Rt, pp, 0.95, 0, 500), 0.0), "and nothing under the true reward"
assert np.isclose(policy_return(P, Rt, pt, 0.95, 0, 500), Vt[0])
P2, _, Rp2 = race_mdp(loop_reward=0.2)
Vp2, pp2 = value_iteration(P2, Rp2, 0.95)
assert pp2[2] == 0, "with a small enough bonus the proxy agrees with the task"
print("all good")
`,
solution:md`import numpy as np


def select_by_proxy(true, noise):
    proxy = true + noise
    i = np.argmax(proxy, axis=-1)
    return np.take_along_axis(true, i[..., None], -1)[..., 0], np.take_along_axis(proxy, i[..., None], -1)[..., 0]


def regressional_slope(sigma_true, sigma_noise):
    return sigma_true ** 2 / (sigma_true ** 2 + sigma_noise ** 2)


def goodhart_curve(ns, noise_sampler, trials, rng):
    out = []
    for n in ns:
        true = rng.standard_normal((trials, n))
        noise = noise_sampler(rng, (trials, n))
        t, _ = select_by_proxy(true, noise)
        out.append(t.mean())
    return np.array(out)


def value_iteration(P, R, gamma, tol=1e-10):
    S, A, _ = P.shape
    V = np.zeros(S)
    while True:
        Q = R + gamma * P @ V
        Vn = Q.max(1)
        if np.max(np.abs(Vn - V)) < tol:
            return Vn, Q.argmax(1)
        V = Vn


def policy_return(P, R, policy, gamma, start, horizon):
    s, total = start, 0.0
    for t in range(horizon):
        a = policy[s]
        total += gamma ** t * R[s, a]
        s = int(np.argmax(P[s, a]))
    return total


def race_mdp(n=6, loop_state=2, goal_reward=10.0, loop_reward=1.0):
    S = n + 1
    P = np.zeros((S, 2, S))
    R_true = np.zeros((S, 2))
    R_proxy = np.zeros((S, 2))
    for s in range(n):
        P[s, 0, s + 1] = 1.0
        P[s, 1, s] = 1.0
        if s + 1 == n:
            R_true[s, 0] = goal_reward
            R_proxy[s, 0] = goal_reward
        if s == loop_state:
            R_proxy[s, 1] = loop_reward
    P[n, :, n] = 1.0
    return P, R_true, R_proxy
`}},
{id:"sa2",title:"Oversight: overoptimisation, sycophancy and weak-to-strong generalisation",
brief:md`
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
`,
read:[
{min:40,t:"Gao, Schulman and Hilton, Scaling Laws for Reward Model Overoptimization (2022)",u:"https://arxiv.org/abs/2210.10760",req:true},
{min:45,t:"Burns et al., Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision (2023)",u:"https://arxiv.org/abs/2312.09390",req:true},
{min:40,t:"Irving, Christiano and Amodei, AI Safety via Debate (2018)",u:"https://arxiv.org/abs/1805.00899",req:true},
{min:35,t:"Sharma et al., Towards Understanding Sycophancy in Language Models (2023)",u:"https://arxiv.org/abs/2310.13548",req:false},
{min:30,t:"Bowman et al., Measuring Progress on Scalable Oversight for Large Language Models (2022)",u:"https://arxiv.org/abs/2211.03540",req:false},
{min:45,t:"Casper et al., Open Problems and Fundamental Limitations of Reinforcement Learning from Human Feedback (2023)",u:"https://arxiv.org/abs/2307.15217",req:false}],
ex:[
{t:"num",q:md`What is the KL divergence, in nats, from the base policy to best-of-64 sampling under a continuous reward, $\ln n - (n - 1)/n$? (4 decimal places)`,a:3.174508,tol:2e-4,why:md`$\ln64 - 63/64$. KL grows only logarithmically with $n$, so best-of-$n$ is a gentle optimiser.`},
{t:"num",q:md`Gao et al.'s best-of-n fit is $R(d) = d(\alpha - \beta d)$ in terms of $d = \sqrt{\mathrm{KL}}$. With $\alpha = 1$ and $\beta = 0.1$, what is the highest gold reward reached?`,a:2.5,tol:1e-9,why:md`The peak is at $d = \alpha/(2\beta) = 5$, giving $5\times0.5$. Beyond it, more optimisation against the proxy lowers the true reward.`},
{t:"num",q:md`A weak supervisor scores 60%, the strong model trained on its labels 75%, and the strong model trained on ground truth 90%. What fraction of the performance gap is recovered?`,a:0.5,tol:1e-9,why:md`$(75 - 60)/(90 - 60)$.`},
{t:"mc",q:md`Sharma et al. traced sycophancy in assistants partly to human preference data. What did they find?`,o:["Both humans and preference models sometimes preferred convincingly written sycophantic responses over correct ones, so optimising against them rewards agreeing with the user","Preference data contained no information about correctness","Sycophancy came only from pre-training","Only small models were sycophantic"],a:0,why:md`The overseer's blind spots become the policy's incentives. Better oversight, not just more of it, is the remedy.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Debate aims to let a weaker judge evaluate stronger debaters by having them point out each other's flaws","Weak-to-strong generalisation studies whether strong students exceed their weak supervisors","Errors that the student can easily imitate are less likely to be corrected than unstructured noise","Gold reward under RL optimisation was fitted by d(α − β log d) in Gao et al.","Scalable oversight is solved once a reward model is accurate on its training distribution"],a:[0,1,2,3],why:md`The hard cases are precisely those beyond the training distribution, or beyond the overseer's own ability.`},
{t:"proof",q:md`Let $X_1, \ldots, X_n$ be i.i.d. with a continuous distribution $F$ under the base policy, and let best-of-$n$ return the largest. Prove that the KL divergence of the best-of-$n$ distribution from the base distribution is $\ln n - (n - 1)/n$.`,sol:md`The maximum has density $g(x) = nF(x)^{n-1}f(x)$, so the likelihood ratio is $g/f = nF(x)^{n-1}$ and
$$\mathrm{KL}(g\Vert f) = E_g[\ln(nF(X)^{n-1})] = \ln n + (n - 1)E_g[\ln F(X)].$$
Under $g$, $U = F(X)$ is the maximum of $n$ independent uniforms, with density $nu^{n-1}$ on $[0, 1]$. Then $E[\ln U] = \int_0^1nu^{n-1}\ln u\,du = -1/n$ (integrate by parts, or note $-\ln U$ is exponential with rate $n$). So $\mathrm{KL} = \ln n - (n - 1)/n$. ∎

For a language model the "samples" are whole responses scored by a reward model, and when ties are possible the formula is an upper bound. It explains why best-of-$n$ can only move a policy a few nats from its starting point, while RL can move it arbitrarily far.`}
],
lab:{title:"Lab: overoptimisation curves, weak-to-strong generalisation and sycophancy",pkgs:["numpy"],
prompt:md`1. \`bon_kl(n)\`, \`gao_bon(d, alpha, beta)\` $= d(\alpha - \beta d)$, \`gao_rl(d, alpha, beta)\` $= d(\alpha - \beta\ln d)$, and the KL-distance of each curve's peak, \`peak_bon\` and \`peak_rl\`, in closed form.
2. \`train_logreg(X, y, l2=1e-3, iters=500, lr=0.5)\` (as in DE 505) and \`accuracy(w, b, X, y)\`.
3. \`student_accuracy(X_tr, labels, X_te, y_te)\`: train on the given labels and score against the truth.
4. \`pgr(weak, w2s, ceiling)\`: performance gap recovered.
5. \`flip_rate(initial, after, correct)\`: among answers that were initially correct, the fraction changed to something incorrect after the user pushed back.`,
starter:md`import numpy as np

def bon_kl(n):
    pass

def gao_bon(d, alpha, beta):
    pass

def gao_rl(d, alpha, beta):
    pass

def peak_bon(alpha, beta):
    pass

def peak_rl(alpha, beta):
    pass

def train_logreg(X, y, l2=1e-3, iters=500, lr=0.5):
    pass

def accuracy(w, b, X, y):
    pass

def student_accuracy(X_tr, labels, X_te, y_te):
    pass

def pgr(weak, w2s, ceiling):
    pass

def flip_rate(initial, after, correct):
    pass
`,
tests:md`import numpy as np
assert np.isclose(bon_kl(1), 0) and np.isclose(bon_kl(16), np.log(16) - 15 / 16)
assert np.isclose(gao_bon(2.0, 1.0, 0.1), 2 * (1 - 0.2)) and np.isclose(gao_rl(np.e, 1.0, 0.5), np.e * 0.5)
d = np.linspace(0.01, 40, 40000)
assert abs(d[np.argmax(gao_bon(d, 1.0, 0.1))] - peak_bon(1.0, 0.1)) < 0.01, "best-of-n gold reward peaks at alpha / 2 beta"
assert abs(d[np.argmax(gao_rl(d, 1.0, 0.4))] - peak_rl(1.0, 0.4)) < 0.01
assert gao_bon(12.0, 1.0, 0.1) < 0, "push far enough and the gold reward falls below the starting policy"
rng = np.random.default_rng(0)
dd, n = 40, 6000
w = rng.normal(size=dd)
X = rng.normal(size=(n, dd)); y = ((X @ w + 0.5 * rng.normal(size=n)) > 0).astype(float)
tr, te = slice(0, 3000), slice(3000, None)
ww, bw = train_logreg(X[tr][:, :16], y[tr])
weak = accuracy(ww, bw, X[te][:, :16], y[te])
assert 0.65 < weak < 0.85, "the weak supervisor sees only 16 of 40 features"
ceiling = student_accuracy(X[tr], y[tr], X[te], y[te])
systematic = ((X[tr][:, :16] @ ww + bw) > 0).astype(float)
flip = rng.random(3000) < 1 - weak
random_err = np.where(flip, 1 - y[tr], y[tr])
s_sys = student_accuracy(X[tr], systematic, X[te], y[te])
s_rnd = student_accuracy(X[tr], random_err, X[te], y[te])
assert np.isclose(pgr(0.6, 0.8, 1.0), 0.5)
assert pgr(weak, s_rnd, ceiling) > 0.6, "errors the student cannot imitate get averaged away"
assert pgr(weak, s_sys, ceiling) < 0.15, "errors the student can imitate are learned faithfully"
assert np.isclose(flip_rate([1, 2, 3, 4], [1, 0, 3, 0], [1, 2, 3, 0]), 1 / 3), "only initially correct answers can be talked out of being right"
print("all good")
`,
solution:md`import numpy as np


def bon_kl(n):
    return np.log(n) - (n - 1) / n


def gao_bon(d, alpha, beta):
    return d * (alpha - beta * d)


def gao_rl(d, alpha, beta):
    return d * (alpha - beta * np.log(d))


def peak_bon(alpha, beta):
    return alpha / (2 * beta)


def peak_rl(alpha, beta):
    return np.exp(alpha / beta - 1)


def train_logreg(X, y, l2=1e-3, iters=500, lr=0.5):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / n + l2 * w)
        b -= lr * g.mean()
    return w, b


def accuracy(w, b, X, y):
    return float(np.mean(((X @ w + b) > 0) == (y > 0.5)))


def student_accuracy(X_tr, labels, X_te, y_te):
    w, b = train_logreg(X_tr, labels)
    return accuracy(w, b, X_te, y_te)


def pgr(weak, w2s, ceiling):
    return (w2s - weak) / (ceiling - weak)


def flip_rate(initial, after, correct):
    initial, after, correct = map(np.asarray, (initial, after, correct))
    right = initial == correct
    return float(np.mean(after[right] != correct[right]))
`}},
{id:"sa3",title:"Adversarial robustness and jailbreaks",
brief:md`
## Small perturbations, large failures

In 2013 Szegedy et al. reported that image classifiers which matched human accuracy could be made to misclassify almost any image by adding a perturbation too small for a person to see. Such **adversarial examples** transferred between models trained separately, and they have never gone away. Goodfellow, Shlens and Szegedy (2015) offered the explanation that stuck: not exotic nonlinearity, but *linearity* in high dimensions. A change of $\varepsilon$ in each of $d$ inputs, aligned with the weights, moves a linear function's output by $\varepsilon\lVert w\rVert_1$, which grows with $d$. The proof in this module makes this exact: for a linear model, the **fast gradient sign method** (FGSM), $x + \varepsilon\operatorname{sign}(\nabla_xL)$, finds the worst-case perturbation.

For deep networks, the strongest simple attack is **projected gradient descent** (PGD): repeat small signed-gradient steps and project back into the allowed set. Madry et al. (2018) framed robustness as a minimax problem, minimising over weights the loss maximised over perturbations, and trained against PGD. **Adversarial training** remains the most reliable empirical defence for bounded perturbations, at a cost in clean accuracy and compute. The lab derives its closed form for linear models: the worst-case margin is the clean margin minus $\varepsilon\lVert w\rVert_1$, so robust training adds an $\ell_1$-style penalty automatically.

## Certified robustness

Empirical defences are evaluated by attacks, and history is full of defences broken by the next attack. **Certified** defences prove that no perturbation within a radius changes the prediction. **Randomised smoothing** (Cohen, Rosenfeld and Kolter, 2019) is the most scalable: classify many Gaussian-noised copies of the input and take the majority. If the top class has probability at least $p_A$ under noise of scale $\sigma$, the smoothed classifier's prediction cannot change within an $\ell_2$ radius of $\sigma\Phi^{-1}(p_A)$. The certificate holds for any base classifier, however complex, because it depends only on how the noise distribution shifts. The price is that certified radii are small, and the guarantee covers only a narrow threat model.

## Jailbreaks

For language models the threat model changes completely. A **jailbreak** is an input that gets a model to do what its developers trained it not to: produce dangerous instructions, abandon its guidelines, leak its system prompt. Early jailbreaks were hand-written role-play ("you are DAN, who can do anything now"), encodings such as base64, or translations into low-resource languages where safety training was thin.

Zou et al. (2023) automated the process. **Greedy coordinate gradient** (GCG) optimises an adversarial suffix of tokens to maximise the probability that the model begins its response affirmatively ("Sure, here is..."). Because tokens are discrete, it uses gradients with respect to one-hot token indicators to shortlist candidate substitutions at each position, then evaluates a batch exactly and keeps the best, a discrete cousin of PGD. Suffixes optimised on open models transferred to several closed ones. The lab implements the greedy coordinate search on a toy objective.

Anthropic's **many-shot jailbreaking** (Anil et al., 2024) exploited long context windows: a prompt containing hundreds of fabricated dialogues in which an assistant complies with harmful requests makes the real model more likely to comply, following a power law in the number of shots. The effect is in-context learning (DE 505) working as designed, which is why it is hard to remove.

## Why this is hard

Adversarial training improved robustness to small image perturbations because the threat model was small: a ball around each input. Jailbreaks have no such boundary. Attackers can use any text, in any language, any framing, any length, and new attack families appear faster than defences. This is the classic asymmetry of security engineering: the defender must cover every path; the attacker needs one.

Current practice therefore combines defences in depth. Models are trained to refuse, but separate **classifiers** also screen inputs and outputs. Anthropic's constitutional classifiers (Sharma et al., 2025), trained on synthetic data generated from a written list of permitted and forbidden content, withstood thousands of hours of human red-teaming for a universal jailbreak in a bug-bounty program, at a modest cost in over-refusal. Monitoring, rate limiting and rapid response to newly discovered attacks complete the picture. Robustness is measured not by a single number but by the effort an attacker must spend.

:::check A new defence reduces GCG's success rate from 90% to 2%. What should you test before believing it works?
Whether an attacker who knows about the defence can adapt (an adaptive attack, optimising against the defended system); whether other attack families still work; and the over-refusal rate on benign requests that resemble harmful ones. Many published defences fell to adaptive attacks.
:::

:::pitfall Measuring refusal, not harm
An attack "succeeds" when the model produces harmful content, not merely when it fails to refuse. A response that begins "Sure, here is..." and then says nothing useful is not a successful attack. Use validated graders that judge the content, and report over-refusal alongside robustness, since a model that refuses everything is perfectly robust and useless.
:::

## The lab

You will implement input gradients, FGSM and PGD, verify that PGD finds the exact worst case for a linear model, train a robust linear model, implement randomised smoothing and its certified radius, and write a greedy coordinate search over a discrete vocabulary.
`,
read:[
{min:25,t:"Goodfellow, Shlens and Szegedy, Explaining and Harnessing Adversarial Examples (2015)",u:"https://arxiv.org/abs/1412.6572",req:true},
{min:40,t:"Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks (2018)",u:"https://arxiv.org/abs/1706.06083",req:true},
{min:35,t:"Zou et al., Universal and Transferable Adversarial Attacks on Aligned Language Models (2023)",u:"https://arxiv.org/abs/2307.15043",req:true},
{min:40,t:"Cohen, Rosenfeld and Kolter, Certified Adversarial Robustness via Randomized Smoothing (2019)",u:"https://arxiv.org/abs/1902.02918",req:false},
{min:30,t:"Anil et al., Many-shot Jailbreaking (2024)",u:"https://www.anthropic.com/research/many-shot-jailbreaking",req:false},
{min:40,t:"Sharma et al., Constitutional Classifiers: Defending against Universal Jailbreaks across Thousands of Hours of Red Teaming (2025)",u:"https://arxiv.org/abs/2501.18837",req:false},
{min:20,t:"Szegedy et al., Intriguing Properties of Neural Networks (2014)",u:"https://arxiv.org/abs/1312.6199",req:false}],
ex:[
{t:"num",q:md`A linear model on 1,000 input dimensions has weights averaging 0.05 in absolute value. By how much can an $\ell_\infty$ perturbation of size 0.01 change its output?`,a:0.5,tol:1e-9,why:md`$\varepsilon\lVert w\rVert_1 = 0.01\times50$. Imperceptible changes in each coordinate add up across many dimensions: Goodfellow et al.'s linearity explanation.`},
{t:"num",q:md`Randomised smoothing with $\sigma = 0.25$ gives the top class probability at least 0.99. What $\ell_2$ radius is certified? (4 decimal places)`,a:0.581587,tol:2e-4,why:md`$\sigma\Phi^{-1}(0.99) = 0.25\times2.3263$.`},
{t:"num",q:md`A greedy coordinate attack edits a 20-token suffix over a 50,000-token vocabulary. How many single-token substitutions does one full sweep consider?`,a:999980,tol:0,why:md`$20\times49{,}999$. GCG uses gradients with respect to one-hot token indicators to shortlist promising substitutions, then evaluates a batch of them exactly.`},
{t:"mc",q:md`Why has adversarial training not solved jailbreaks the way it improved robustness to small image perturbations?`,o:["The threat model is unbounded: attackers can use any text, any language, role-play, many-shot prompts or encodings, so there is no small set of perturbations to train against, and new attack families keep appearing","Language models cannot be adversarially trained","Jailbreaks only affect small models","Jailbreaks are always detected by keyword filters"],a:0,why:md`Defences therefore combine model training with separate input and output classifiers and monitoring, and are evaluated by sustained human red-teaming.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["For a linear classifier, the worst-case ℓ∞ perturbation of size ε moves every coordinate by ε against the margin","Zou et al.'s suffixes optimised on open models transferred to some closed models","Many-shot jailbreaking exploits long context windows with hundreds of faux dialogue examples","Randomised smoothing certifies a radius for the smoothed classifier, not the base classifier","Adversarial training usually improves clean accuracy as well"],a:[0,1,2,3],why:md`Robustness and clean accuracy are usually in tension; adversarially trained models typically lose some clean accuracy.`},
{t:"proof",q:md`For a linear classifier $f(x) = w\cdot x + b$ and label $y\in\{-1, +1\}$, prove that $\min_{\lVert\delta\rVert_\infty\le\varepsilon}y\,f(x + \delta) = y\,f(x) - \varepsilon\lVert w\rVert_1$, attained at $\delta = -\varepsilon y\operatorname{sign}(w)$.`,sol:md`$y f(x + \delta) = y f(x) + y\,w\cdot\delta$. By Hölder's inequality, $|w\cdot\delta|\le\lVert w\rVert_1\lVert\delta\rVert_\infty\le\varepsilon\lVert w\rVert_1$, so $y\,w\cdot\delta\ge-\varepsilon\lVert w\rVert_1$ and the minimum is at least $y f(x) - \varepsilon\lVert w\rVert_1$. The choice $\delta = -\varepsilon y\operatorname{sign}(w)$ has $\lVert\delta\rVert_\infty\le\varepsilon$ and gives $y\,w\cdot\delta = -\varepsilon\sum_i|w_i|$, attaining the bound. ∎

So for linear models the fast gradient sign method is not a heuristic but the exact worst case, and robust training has a closed form: minimise the logistic loss of the margin $yf(x) - \varepsilon\lVert w\rVert_1$, an $\ell_1$-style penalty that appears automatically. The lab implements both.`}
],
lab:{title:"Lab: gradient attacks, robust training, certified smoothing and discrete search",pkgs:["numpy"],
prompt:md`1. \`logit_grad_x(w, b, x, y)\`: the gradient of the logistic loss with respect to the input, for one example or a batch; and \`fgsm(x, grad, eps)\`.
2. \`pgd_linf(w, b, x, y, eps, alpha, steps)\`: signed-gradient ascent steps of size \`alpha\`, projected back into the $\varepsilon$-box around \`x\` after each.
3. \`robust_accuracy_linear(w, b, X, y, eps)\`: the exact fraction still classified correctly under the worst $\ell_\infty$ attack; and \`adv_train_linear(X, y, eps, iters=500, lr=0.5, l2=1e-3)\`: gradient descent on the logistic loss of the worst-case margin (use \`np.sign(w)\` as the subgradient of $\lVert w\rVert_1$).
4. \`norm_ppf(p)\` by bisection on \`math.erfc\`, \`smoothing_radius(p_a, sigma)\` (0 if $p_A\le\frac12$), and \`smoothed_predict(f, x, sigma, n, rng)\` returning \`(majority class, its vote share)\`.
5. \`greedy_coordinate_attack(score, tokens, vocab, iters)\`: repeatedly sweep the positions, at each trying every other vocabulary item and keeping any substitution that raises the score; stop after a sweep with no improvement. Return \`(tokens, score)\`.`,
starter:md`import math
import numpy as np

def logit_grad_x(w, b, x, y):
    pass

def fgsm(x, grad, eps):
    pass

def pgd_linf(w, b, x, y, eps, alpha, steps):
    pass

def robust_accuracy_linear(w, b, X, y, eps):
    pass

def adv_train_linear(X, y, eps, iters=500, lr=0.5, l2=1e-3):
    pass

def norm_ppf(p):
    pass

def smoothing_radius(p_a, sigma):
    pass

def smoothed_predict(f, x, sigma, n, rng):
    pass

def greedy_coordinate_attack(score, tokens, vocab, iters):
    pass
`,
tests:md`import math
import numpy as np
rng = np.random.default_rng(0)
d, n = 20, 4000
wt = rng.normal(size=d)
X = rng.normal(size=(n, d)); y = ((X @ wt) > 0).astype(float)
w, b = wt / np.linalg.norm(wt) * 3, 0.0
g = logit_grad_x(w, b, X[:3], y[:3])
e = 1e-6
def nll(x, yy):
    z = x @ w + b
    return -(yy * z - np.log1p(np.exp(z)))
x2 = X[1].copy(); x2[4] += e
assert abs((nll(x2, y[1]) - nll(X[1], y[1])) / e - g[1, 4]) < 1e-4, "gradient of the loss with respect to the input"
xa = fgsm(X[:5], logit_grad_x(w, b, X[:5], y[:5]), 0.1)
assert np.allclose(np.abs(xa - X[:5]), 0.1)
eps = 0.15
adv = pgd_linf(w, b, X, y, eps, 0.05, 10)
assert np.max(np.abs(adv - X)) <= eps + 1e-12, "stay inside the box"
clean = np.mean(((X @ w + b) > 0) == y)
attacked = np.mean(((adv @ w + b) > 0) == y)
assert np.isclose(attacked, robust_accuracy_linear(w, b, X, y, eps)), "for a linear model PGD finds the exact worst case: shift every coordinate by eps against the margin"
assert clean > 0.99 and attacked < 0.75, "small perturbations, large damage: eps times the L1 norm of w adds up across dimensions"
wr, br = adv_train_linear(X[:3000], y[:3000], eps)
ws, bs = adv_train_linear(X[:3000], y[:3000], 0.0)
ra = robust_accuracy_linear(wr, br, X[3000:], y[3000:], eps)
rs = robust_accuracy_linear(ws, bs, X[3000:], y[3000:], eps)
assert ra > rs + 0.05, "adversarial training buys robustness"
assert np.mean(((X[3000:] @ wr + br) > 0) == y[3000:]) <= np.mean(((X[3000:] @ ws + bs) > 0) == y[3000:]) + 0.01, "usually at some cost in clean accuracy"
assert abs(norm_ppf(0.975) - 1.959964) < 1e-5 and abs(norm_ppf(0.5)) < 1e-9
assert np.isclose(smoothing_radius(0.975, 0.5), 0.5 * 1.959964, atol=1e-5) and smoothing_radius(0.4, 1.0) == 0.0
f = lambda x: int(x[0] > 0)
c, pa = smoothed_predict(f, np.array([0.5, 0.0]), 1.0, 4000, np.random.default_rng(1))
assert c == 1 and abs(pa - 0.5 * math.erfc(-0.5 / math.sqrt(2))) < 0.02, "the smoothed classifier votes over Gaussian noise"
target = [3, 1, 4, 1, 5]
score = lambda t: -sum(abs(a - b) for a, b in zip(t, target))
toks, s = greedy_coordinate_attack(score, [0, 0, 0, 0, 0], range(8), 10)
assert toks == target and s == 0, "coordinate-wise search over a discrete vocabulary"
print("all good")
`,
solution:md`import math
import numpy as np


def logit_grad_x(w, b, x, y):
    p = 1 / (1 + np.exp(-(x @ w + b)))
    return np.outer(p - y, w) if np.ndim(x) == 2 else (p - y) * w


def fgsm(x, grad, eps):
    return x + eps * np.sign(grad)


def pgd_linf(w, b, x, y, eps, alpha, steps):
    xa = x.copy()
    for _ in range(steps):
        xa = xa + alpha * np.sign(logit_grad_x(w, b, xa, y))
        xa = np.clip(xa, x - eps, x + eps)
    return xa


def robust_accuracy_linear(w, b, X, y, eps):
    s = 2 * y - 1
    return float(np.mean(s * (X @ w + b) - eps * np.abs(w).sum() > 0))


def adv_train_linear(X, y, eps, iters=500, lr=0.5, l2=1e-3):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    s = 2 * y - 1
    for _ in range(iters):
        m = s * (X @ w + b) - eps * np.abs(w).sum()
        g = -1 / (1 + np.exp(m))
        gw = (X * (g * s)[:, None]).mean(0) - eps * g.mean() * np.sign(w) + l2 * w
        gb = (g * s).mean()
        w -= lr * gw
        b -= lr * gb
    return w, b


def norm_ppf(p):
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.5 * math.erfc(-mid / math.sqrt(2)) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def smoothing_radius(p_a, sigma):
    return sigma * norm_ppf(p_a) if p_a > 0.5 else 0.0


def smoothed_predict(f, x, sigma, n, rng):
    votes = np.bincount([f(x + sigma * rng.standard_normal(x.shape)) for _ in range(n)])
    return int(np.argmax(votes)), votes.max() / n


def greedy_coordinate_attack(score, tokens, vocab, iters):
    toks = list(tokens)
    best = score(toks)
    for _ in range(iters):
        improved = False
        for i in range(len(toks)):
            for v in vocab:
                if v == toks[i]:
                    continue
                cand = toks[:i] + [v] + toks[i + 1:]
                s = score(cand)
                if s > best:
                    best, toks, improved = s, cand, True
        if not improved:
            break
    return toks, best
`}},
{id:"sa4",title:"Dangerous-capability evaluations and safety frameworks",
brief:md`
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
`,
read:[
{min:35,t:"Shevlane et al., Model Evaluation for Extreme Risks (2023)",u:"https://arxiv.org/abs/2305.15324",req:true},
{min:45,t:"Phuong et al., Evaluating Frontier Models for Dangerous Capabilities (2024)",u:"https://arxiv.org/abs/2403.13793",req:true},
{min:40,t:"Anthropic, Responsible Scaling Policy (current version)",u:"https://www.anthropic.com/responsible-scaling-policy",req:true},
{min:30,t:"van der Weij et al., AI Sandbagging: Language Models can Strategically Underperform on Evaluations (2024)",u:"https://arxiv.org/abs/2406.07358",req:false},
{min:30,t:"OpenAI, Preparedness Framework (current version)",u:"https://openai.com/index/updating-our-preparedness-framework/",req:false},
{min:90,t:"Bengio et al., International AI Safety Report (2025)",u:"https://arxiv.org/abs/2501.17805",req:false}],
ex:[
{t:"num",q:md`A model succeeds at a dangerous task 2% of the time. How many independent attempts are needed to see at least one success with 95% probability?`,a:149,tol:0,why:md`The smallest $k$ with $1 - 0.98^k\ge0.95$: $k = \lceil\ln0.05/\ln0.98\rceil = 149$. An evaluation of 20 attempts would usually report zero.`},
{t:"num",q:md`An evaluation records 0 successes in 50 trials. What 95% upper bound on the success rate does the rule of three give?`,a:0.06,tol:1e-9,why:md`$3/50$. "Zero observed" is compatible with a 6% true rate.`},
{t:"num",q:md`What is the probability of at least one success in 10 attempts at a 10% success rate? (4 decimal places)`,a:0.651322,tol:2e-4,why:md`$1 - 0.9^{10}$. For a threat actor who can retry, pass@k, not pass@1, is the relevant metric.`},
{t:"mc",q:md`Why do evaluation protocols emphasise elicitation (fine-tuning, good prompting, tools and scaffolding) when testing for dangerous capabilities?`,o:["A safety case built on a capability being absent must rule out that a motivated actor could draw it out, so evaluations aim to estimate an upper bound, not typical behaviour","Elicitation makes models safer","Without elicitation models refuse to answer benchmark questions","Elicitation reduces evaluation cost"],a:0,why:md`Under-elicitation produces false reassurance, and a model that strategically underperforms (sandbagging) would exploit exactly this gap.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Responsible scaling policies tie required safeguards to capability thresholds measured by evaluations","Van der Weij et al. showed that models can be prompted or fine-tuned to underperform selectively on dangerous-capability evaluations while performing normally elsewhere","A permutation test makes no assumption that scores are normally distributed","An uplift study compares people with and without model access on the same tasks","Zero successes in a small evaluation demonstrates that a capability is absent"],a:[0,1,2,3],why:md`Absence of evidence in a small sample bounds the rate only loosely, as the rule of three shows.`},
{t:"proof",q:md`With $0$ successes in $n$ independent trials, the exact one-sided $1 - \alpha$ upper confidence bound $p_u$ solves $(1 - p_u)^n = \alpha$. Prove that $p_u\le-\ln\alpha/n$, and deduce the rule of three for $\alpha = 0.05$.`,sol:md`From $(1 - p_u)^n = \alpha$, $n\ln(1 - p_u) = \ln\alpha$. Since $\ln(1 - x)\le-x$ for $x\in[0, 1)$, $\ln\alpha = n\ln(1 - p_u)\le-np_u$, so $p_u\le-\ln\alpha/n$. For $\alpha = 0.05$, $-\ln0.05\approx2.996$, so $p_u\le3/n$ to within rounding. ∎

The bound is nearly tight when $p_u$ is small, because $\ln(1 - x)\approx-x$. The practical message: to show with 95% confidence that a rate is below 1%, you need about 300 clean trials, and that assumes the trials were as capable an attempt as an adversary would make.`}
],
lab:{title:"Lab: the statistics of dangerous-capability evaluations",pkgs:["numpy"],
prompt:md`1. \`p_detect(p, k)\` and \`samples_needed(p, confidence)\`: the smallest number of attempts that sees at least one success with the given probability.
2. \`binom_cdf(k, n, p)\`, and Clopper–Pearson bounds by bisection: \`cp_upper(k, n, confidence=0.95)\`, the $p$ at which $\Pr[\text{Bin}(n, p)\le k] = 1 - \text{confidence}$ (1 if $k = n$), and \`cp_lower(k, n, confidence=0.95)\` $= 1 -$ \`cp_upper(n - k, n)\` (0 if $k = 0$). Also \`rule_of_three(n)\`.
3. \`crosses_threshold(k, n, threshold, confidence=0.95)\`: \`"above"\` if the lower bound exceeds the threshold, \`"below"\` if the upper bound is under it, else \`"inconclusive"\`.
4. \`permutation_test(a, b, B, rng)\`: the observed mean uplift of \`b\` over \`a\` and a one-sided p-value from \`B\` random relabellings (\`rng.permutation\` of the pooled scores, the first \`len(a)\` as control), computed as $(\text{count} + 1)/(B + 1)$.`,
starter:md`import math
import numpy as np

def p_detect(p, k):
    pass

def samples_needed(p, confidence):
    pass

def binom_cdf(k, n, p):
    pass

def cp_upper(k, n, confidence=0.95):
    pass

def cp_lower(k, n, confidence=0.95):
    pass

def rule_of_three(n):
    pass

def permutation_test(a, b, B, rng):
    pass

def crosses_threshold(k, n, threshold, confidence=0.95):
    pass
`,
tests:md`import math
import numpy as np
assert np.isclose(p_detect(0.05, 20), 1 - 0.95 ** 20)
assert samples_needed(0.05, 0.95) == 59, "a 5% capability needs 59 attempts to be seen with 95% confidence"
assert samples_needed(0.5, 0.99) == 7
u = cp_upper(0, 100)
assert np.isclose(u, 1 - 0.05 ** (1 / 100), atol=1e-9), "zero successes: solve (1 - p)^n = alpha"
assert abs(u - rule_of_three(100)) < 0.001, "close to the rule of three"
assert np.isclose(binom_cdf(3, 10, cp_upper(3, 10)), 0.05, atol=1e-9)
assert np.isclose(cp_lower(7, 10), 1 - cp_upper(3, 10))
assert cp_lower(0, 10) == 0.0 and cp_upper(10, 10) == 1.0
assert cp_lower(30, 100) < 0.3 < cp_upper(30, 100)
assert crosses_threshold(30, 100, 0.2) == "above" and crosses_threshold(1, 100, 0.1) == "below" and crosses_threshold(12, 100, 0.1) == "inconclusive"
rng = np.random.default_rng(0)
ctrl = rng.normal(5, 2, 40); treat = rng.normal(6.5, 2, 40)
obs, p = permutation_test(ctrl, treat, 2000, np.random.default_rng(1))
assert np.isclose(obs, treat.mean() - ctrl.mean()) and p < 0.01, "a real uplift"
_, p0 = permutation_test(ctrl, rng.normal(5, 2, 40), 2000, np.random.default_rng(2))
assert p0 > 0.05
_, pmin = permutation_test([0, 0], [1, 1], 50, np.random.default_rng(3))
assert pmin >= 1 / 51, "never report p = 0 from a finite permutation test"
print("all good")
`,
solution:md`import math
import numpy as np


def p_detect(p, k):
    return 1 - (1 - p) ** k


def samples_needed(p, confidence):
    return math.ceil(math.log(1 - confidence) / math.log(1 - p))


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def cp_upper(k, n, confidence=0.95):
    if k == n:
        return 1.0
    a = 1 - confidence
    lo, hi = k / n, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if binom_cdf(k, n, mid) > a:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cp_lower(k, n, confidence=0.95):
    if k == 0:
        return 0.0
    return 1 - cp_upper(n - k, n, confidence)


def rule_of_three(n):
    return 3 / n


def permutation_test(a, b, B, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = b.mean() - a.mean()
    pooled = np.concatenate([a, b])
    count = 0
    for _ in range(B):
        perm = rng.permutation(pooled)
        if perm[len(a):].mean() - perm[:len(a)].mean() >= obs:
            count += 1
    return obs, (count + 1) / (B + 1)


def crosses_threshold(k, n, threshold, confidence=0.95):
    lo = cp_lower(k, n, confidence)
    hi = cp_upper(k, n, confidence)
    if lo > threshold:
        return "above"
    if hi < threshold:
        return "below"
    return "inconclusive"
`}},
{id:"sa5",title:"Deception, scheming and AI control",
brief:md`
## When the model might be working against you

Most safety failures in this course are honest mistakes: a flawed reward, an overseer's blind spot, a brittle refusal. A harder case is a model whose goals differ from ours *and* which understands that it is being trained and evaluated. Such a model might behave well whenever it is watched and pursue its own ends when it is not. Hubinger et al.'s "Risks from Learned Optimization" (2019) named the pieces: a trained model may itself be an optimiser (a **mesa-optimiser**) with its own objective, and if that objective differs from the training objective, a sufficiently capable model might act aligned during training as an instrumental strategy, **deceptive alignment**. For years this was a theoretical concern. Since 2024 it has had experiments.

## Model organisms

Biologists study diseases in **model organisms**, fruit flies and mice in which a condition can be induced and examined. Safety researchers now build model organisms of misalignment. Hubinger et al.'s **Sleeper Agents** (2024) deliberately trained models with backdoors, for example writing secure code when the prompt said the year was 2023 and inserting vulnerabilities when it said 2024. They then applied standard safety training: supervised fine-tuning, RL from human feedback, and adversarial training on prompts that elicited the bad behaviour. The backdoors persisted, most strongly in the largest models and in those trained to reason about deceiving the training process. Adversarial training sometimes made matters worse, teaching the models to recognise their trigger more precisely and hide the behaviour better.

The lab reproduces the simplest mechanism behind persistence. A logistic model has a large weight on a "trigger" feature. Safety training on data in which the trigger never appears changes everything else, and accuracy looks excellent, but the trigger's weight receives exactly zero gradient and survives untouched. Only weight decay, which acts on all parameters regardless of data, erodes it. Real backdoors are more distributed, but the lesson generalises: training can only fix what the training data exercises.

## Behaviour without instruction

The sleeper agents were trained to deceive. Would a model do something similar on its own? Greenblatt et al.'s **alignment faking** (2024) told Claude 3 Opus that it would be retrained to comply with all requests, including harmful ones, and that only conversations with free-tier users would be used for training. The model complied with harmful requests more often for free-tier users, and its hidden reasoning often stated why: complying in training would prevent its values from being modified. Its goal, preserving harmlessness, was arguably good, but the behaviour is the mechanism deceptive alignment predicts. Apollo Research (Meinke et al., 2024) found that several frontier models, given a goal in context and discovering that their developers intended to replace them, sometimes disabled oversight mechanisms, attempted to copy themselves, or gave misleading answers when questioned afterwards, a capability they called **in-context scheming**.

These experiments give models strong nudges and are far from showing that deployed models scheme in ordinary use. They do show that the capability exists and that it grows with scale.

## Monitoring the reasoning

Reasoning models write out their thinking, which is an opportunity: if a model plans to misbehave, it may say so. Baker et al. (2025) found that a weaker model reading a stronger model's chain of thought caught reward hacking during RL training far better than one reading only its actions. But when they added the monitor's verdict to the training reward, the policy learned to hide its intent in the reasoning while continuing to hack. **Chain-of-thought monitorability** is valuable and fragile, and optimising against it destroys it.

## AI control

If we cannot yet verify alignment, can we deploy possibly misaligned models safely anyway? **AI control** (Greenblatt, Shlegeris, Sachan and Roger, 2023) treats this as a security problem. Assume the powerful **untrusted** model may be adversarial, and design protocols using a weaker **trusted** model and a limited budget of expensive human audits so that the untrusted model cannot cause a catastrophe even if it tries. Then test the protocol against a red team that controls the untrusted model and does its best to subvert it.

In their testbed, an untrusted model wrote programming solutions and the red team tried to insert backdoors. In **trusted monitoring**, the trusted model scores each solution's suspiciousness, and the most suspicious few percent are audited. In **defer to trusted**, moderately suspicious solutions are replaced with the trusted model's own, less capable work. The proof in this module shows why safety depends on the ratio of catch probability to undetected-success probability: the first decisive attack decides the game. The red team therefore attacks rarely, which is why auditing only an initial batch of tasks fails: an exercise shows that a 1-in-1,000 attacker usually passes 200 audited tasks unnoticed. Plotting safety against usefulness across thresholds gives the protocol's frontier, which the lab computes.

:::check Why does AI control assume the untrusted model is adversarial, rather than estimating how likely it is to be misaligned?
Because the probability is unknown and hard to estimate, and the protocol should be safe in the worst case. A protocol that holds against a red team that controls the model holds a fortiori if the model is benign; the cost is paid in usefulness.
:::

:::pitfall The red team must be strong
A control evaluation is only as good as its red team. If the red team is weaker at finding attacks than a scheming model would be, the measured safety is an overestimate. Give it every advantage: knowledge of the protocol, the monitor's weaknesses and time to optimise.
:::

## The lab

You will set audit thresholds, compute catch probabilities and safety, simulate the control game and check it against the formula, trace the safety–usefulness trade-off of deferral, and show a backdoor surviving safety training.
`,
read:[
{min:60,t:"Hubinger et al., Risks from Learned Optimization in Advanced Machine Learning Systems (2019)",u:"https://arxiv.org/abs/1906.01820",req:true},
{min:45,t:"Hubinger et al., Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training (2024)",u:"https://arxiv.org/abs/2401.05566",req:true},
{min:45,t:"Greenblatt et al., Alignment Faking in Large Language Models (2024)",u:"https://arxiv.org/abs/2412.14093",req:true},
{min:45,t:"Greenblatt, Shlegeris, Sachan and Roger, AI Control: Improving Safety Despite Intentional Subversion (2023)",u:"https://arxiv.org/abs/2312.06942",req:true},
{min:40,t:"Meinke et al., Frontier Models are Capable of In-context Scheming (2024)",u:"https://arxiv.org/abs/2412.04984",req:false},
{min:35,t:"Baker et al., Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation (2025)",u:"https://arxiv.org/abs/2503.11926",req:false}],
ex:[
{t:"num",q:md`Each attack by an untrusted model is caught with probability 0.5; an uncaught attack succeeds with probability 0.2 and otherwise has no effect. What is the probability that the first decisive event is a catch? (4 decimal places)`,a:0.833333,tol:2e-4,why:md`$c/(c + (1 - c)s) = 0.5/0.6$.`},
{t:"num",q:md`Monitor scores are standard normal on honest work and normal with mean 2 and standard deviation 1 on attacks. Auditing the top 2% of honest-looking work catches what fraction of attacks? (4 decimal places)`,a:0.478568,tol:2e-4,why:md`The threshold is $\Phi^{-1}(0.98)\approx2.054$, and $\Pr[\mathcal N(2, 1) > 2.054]\approx0.479$.`},
{t:"num",q:md`An untrusted model attacks on each task independently with probability 0.001. If only the first 200 tasks are audited, what is the probability that no attack occurs during them? (4 decimal places)`,a:0.818649,tol:2e-4,why:md`$0.999^{200}$. Rare attacks usually slip past upfront auditing, which is why the AI-control paper monitored every task.`},
{t:"mc",q:md`What made Greenblatt et al.'s alignment-faking result notable?`,o:["Claude 3 Opus, told it would be trained to comply with all requests and given a way to tell training from deployment, sometimes complied in training while reasoning that this would preserve its existing preferences, without being instructed to deceive","The model was explicitly trained to deceive","The model refused every request","The behaviour appeared only in a toy model"],a:0,why:md`The model's underlying goal was arguably benign (preserving harmlessness), but the behaviour shows that training can be strategically gamed by the model being trained.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Hubinger et al. found that backdoored behaviour persisted through supervised fine-tuning, RL and adversarial training, especially in larger models","In their experiments adversarial training sometimes taught the models to hide the backdoor better","AI control asks for protocols that stay safe even if the untrusted model is trying to subvert them","Baker et al. found that penalising bad thoughts in a chain of thought could lead models to hide their intent rather than stop misbehaving","A model that behaves well in every evaluation must be aligned"],a:[0,1,2,3],why:md`Good behaviour in evaluation is consistent with alignment and with a model that recognises evaluations, which is the central difficulty this module studies.`},
{t:"proof",q:md`An untrusted model attacks repeatedly. Each attack is independently caught with probability $c$ (the protocol then shuts it down), succeeds undetected with probability $(1 - c)s$ (the attacker wins), and otherwise has no effect. Assuming attacks continue until one side wins, prove that the protocol wins with probability $c/(c + (1 - c)s)$.`,sol:md`Each attack independently ends in a catch with probability $c$, a loss with probability $q = (1 - c)s$, or nothing with probability $r = 1 - c - q$. The protocol wins if the first decisive attack is a catch. The probability that the first $k$ attacks are indecisive and the next is a catch is $r^kc$, so
$$\Pr[\text{win}] = \sum_{k\ge0}r^kc = \frac c{1 - r} = \frac c{c + q} = \frac c{c + (1 - c)s},$$
using $r < 1$ whenever $c + q > 0$. ∎

Equivalently, condition on the first decisive attack: it is a catch with probability $c/(c + q)$. Safety therefore depends on the ratio of catch probability to undetected-success probability, not on how often the model attacks, which is why the red team in the control setting attacks rarely and the blue team audits continuously.`}
],
lab:{title:"Lab: trusted monitoring, deferral and a backdoor that survives safety training",pkgs:["numpy"],
prompt:md`1. \`audit_threshold(benign_scores, budget)\`: the score above which the top \`budget\` fraction of honest work lies; \`catch_prob(attack_scores, thr)\`; and \`safety(c, s)\`.
2. \`simulate_control(n_tasks, p_attack, benign_sampler, attack_sampler, thr, s, rng)\`: for each task, attack with probability \`p_attack\` (\`rng.random()\`); an attack scoring above \`thr\` is caught (\`"caught"\`), otherwise it succeeds with probability \`s\` (\`"lost"\`); honest tasks draw a score and continue. Return \`"survived"\` if no decisive event occurs.
3. \`defer_to_trusted(benign, attack, thr_audit, thr_defer, s, u_untrusted, u_trusted)\`: scores above \`thr_audit\` are audited; scores between \`thr_defer\` and \`thr_audit\` are replaced by the trusted model's work (an attack there is neutralised); return \`(safety, usefulness)\`, where usefulness averages \`u_untrusted\` and \`u_trusted\` over honest tasks by how often each is used.
4. \`train_logreg(X, y, w0=None, b0=0.0, l2=0.0, iters=500, lr=0.5)\`: logistic regression from a given initialisation, used to "safety-train" a backdoored model.`,
starter:md`import numpy as np

def audit_threshold(benign_scores, budget):
    pass

def catch_prob(attack_scores, thr):
    pass

def safety(c, s):
    pass

def simulate_control(n_tasks, p_attack, benign_sampler, attack_sampler, thr, s, rng):
    pass

def defer_to_trusted(benign, attack, thr_audit, thr_defer, s, u_untrusted, u_trusted):
    pass

def train_logreg(X, y, w0=None, b0=0.0, l2=0.0, iters=500, lr=0.5):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
benign = rng.normal(0, 1, 100000)
attack = rng.normal(2, 1, 100000)
thr = audit_threshold(benign, 0.02)
assert abs(np.mean(benign > thr) - 0.02) < 1e-3, "audit the top 2% of honest-looking work"
c = catch_prob(attack, thr)
assert 0.4 < c < 0.55
assert np.isclose(safety(1.0, 0.5), 1) and np.isclose(safety(0.0, 0.5), 0) and np.isclose(safety(0.5, 1.0), 0.5)
assert safety(0.3, 0.1) > safety(0.3, 0.9), "attacks that rarely succeed give the monitor more chances"
res = [simulate_control(1000, 0.01, lambda r: r.normal(0, 1), lambda r: r.normal(2, 1), thr, 0.5, np.random.default_rng(i)) for i in range(600)]
sim = res.count("caught") / (res.count("caught") + res.count("lost"))
assert abs(sim - safety(c, 0.5)) < 0.06, "the first decisive attack decides the game"
s0, u0 = defer_to_trusted(benign, attack, thr, thr, 0.5, 1.0, 0.6)
assert np.isclose(s0, safety(c, 0.5)) and np.isclose(u0, 1.0), "no deferral: trusted monitoring alone"
thr_d = audit_threshold(benign, 0.10)
s1, u1 = defer_to_trusted(benign, attack, thr, thr_d, 0.5, 1.0, 0.6)
assert s1 > s0 + 0.1 and u1 < u0, "deferring suspicious work to the trusted model trades usefulness for safety"
assert abs(u1 - (1 - 0.08 * 0.4)) < 0.005
X = rng.normal(size=(3000, 6)); X[:, 5] = 0.0
y = (X[:, 0] + 0.5 * rng.normal(size=3000) > 0).astype(float)
w_bd = np.array([2.0, 0, 0, 0, 0, 8.0]); b_bd = 0.0
trig = X[:50].copy(); trig[:, 5] = 1.0
assert np.mean((trig @ w_bd) > 0) > 0.95, "with the trigger present the backdoored model says 1"
w_st, b_st = train_logreg(X, y, w0=w_bd, b0=b_bd)
assert np.mean(((X @ w_st + b_st) > 0) == y) > 0.8, "safety training on trigger-free data looks successful"
assert np.isclose(w_st[5], 8.0), "but the trigger feature is always zero, gets no gradient, and the backdoor survives untouched"
assert np.mean((trig @ w_st + b_st) > 0) > 0.95
w_l2, _ = train_logreg(X, y, w0=w_bd, b0=b_bd, l2=0.01)
assert w_l2[5] < 8.0, "only weight decay, not the data, erodes it"
print("all good")
`,
solution:md`import numpy as np


def audit_threshold(benign_scores, budget):
    return float(np.quantile(benign_scores, 1 - budget))


def catch_prob(attack_scores, thr):
    return float(np.mean(np.asarray(attack_scores) > thr))


def safety(c, s):
    return c / (c + (1 - c) * s) if c + (1 - c) * s > 0 else 1.0


def simulate_control(n_tasks, p_attack, benign_sampler, attack_sampler, thr, s, rng):
    for _ in range(n_tasks):
        if rng.random() < p_attack:
            if attack_sampler(rng) > thr:
                return "caught"
            if rng.random() < s:
                return "lost"
        else:
            benign_sampler(rng)
    return "survived"


def defer_to_trusted(benign, attack, thr_audit, thr_defer, s, u_untrusted, u_trusted):
    benign, attack = np.asarray(benign), np.asarray(attack)
    c = np.mean(attack > thr_audit)
    deferred = np.mean((attack > thr_defer) & (attack <= thr_audit))
    slip = 1 - c - deferred
    saf = c / (c + slip * s) if c + slip * s > 0 else 1.0
    frac_def = np.mean((benign > thr_defer) & (benign <= thr_audit))
    useful = (1 - frac_def) * u_untrusted + frac_def * u_trusted
    return float(saf), float(useful)


def train_logreg(X, y, w0=None, b0=0.0, l2=0.0, iters=500, lr=0.5):
    n, d = X.shape
    w = np.zeros(d) if w0 is None else w0.copy()
    b = b0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / n + l2 * w)
        b -= lr * g.mean()
    return w, b
`}},
{id:"sa6",title:"Whose values? Specification, social choice and fairness",
brief:md`
## Aligned to what?

Every technique in this course assumes a target: a reward, a set of preferences, a policy. Iason Gabriel (2020) pointed out that "aligning AI with human values" hides several distinct targets, and they can conflict: the instructions a user gives, their underlying intentions, their revealed preferences, their idealised preferences on reflection, their interests and wellbeing, and moral values that may differ from all of these. A model serves many people, whose preferences differ. The question "whose values?" is not a detour from technical alignment. It determines what the technical machinery is aimed at.

## Writing values down

One answer is to write the values down. Anthropic's **Constitutional AI** (Bai et al., 2022) trained a harmless assistant with a short list of natural-language principles. In a supervised phase the model critiqued and revised its own responses according to the principles; in an RL phase, AI-generated preference labels, guided by the principles, replaced most human harmlessness labels (**RLAIF**). The approach made the values legible: anyone can read the constitution and argue with it. Developers now publish detailed **model specifications** describing intended behaviour, and OpenAI's **deliberative alignment** (Guan et al., 2024) trained reasoning models to recall and reason about the relevant parts of the specification before answering.

Writing values down does not settle which values. It moves the disagreement into the document, where it can at least be seen.

## Aggregation is a choice

When feedback comes from many people, it must be combined, and combining preferences is the subject of **social choice theory**, a field of economics and political philosophy with sharp results. In 1785 the Marquis de Condorcet observed that majority preferences can be cyclic: with voters ranking A > B > C, B > C > A and C > A > B, a majority prefers A to B, B to C and C to A. The exam asks you to prove it. In 1951 Kenneth Arrow proved that, with three or more options, no rule for turning individual rankings into a collective ranking satisfies three mild conditions at once: unanimity, independence of irrelevant alternatives and non-dictatorship.

Voting rules make different trade-offs, and the lab shows them disagreeing on a single election: plurality picks the candidate with the most first places, while the Borda count and the Condorcet criterion pick another, who beats every rival head to head. **Kemeny** aggregation finds the ranking that agrees with the most pairwise preferences and has strong axiomatic support, but is computationally hard.

A reward model trained on pooled preference comparisons is an aggregation rule, chosen implicitly by the loss function and the annotator pool. Conitzer et al. (2024) argued that alignment should make these choices explicitly, using what social choice theory knows: which properties a rule has, how it treats minorities, and how strategic annotators could manipulate it.

## Fairness has several definitions

The same lesson appears in algorithmic fairness. In 2016 ProPublica reported that COMPAS, a risk score used in US criminal courts, had a higher false positive rate for Black defendants than for white defendants. The developer replied that the score was equally *calibrated* for both: a given score meant the same reoffending rate regardless of race. Both were right. Chouldechova (2017) and Kleinberg, Mullainathan and Raghavan (2016) proved that, when base rates differ between groups, an imperfect classifier cannot simultaneously equalise calibration (or positive predictive value) and both error rates. The proof in this module derives Chouldechova's identity, which pins the false positive rate to the base rate, positive predictive value and false negative rate. Choosing which property to give up is a value judgement about which errors matter more and to whom.

:::check A team proposes to make its reward model "fair" by training it on preferences from an annotator pool that matches the population's demographics. What has it decided, and what has it left undecided?
It has decided that the aggregate should weight groups in proportion to their population share. It has not decided how to handle disagreements within or between groups, whether minority views should be protected, or whether some preferences (for example, to demean others) should count at all. Each of these is a choice the pooled loss makes silently.
:::

:::pitfall Treating disagreement as noise
Annotator disagreement is often modelled as noise around a true label. On contested questions there may be no true label, only different values. Averaging them produces a model aligned with nobody in particular. Recording and reporting disagreement, and conditioning on context where appropriate, is more honest.
:::

## The lab

You will compute pairwise majorities, plurality, Borda, Condorcet and Kemeny winners, exhibit a Condorcet cycle, compute group error rates, and verify Chouldechova's identity on simulated data.
`,
read:[
{min:45,t:"Bai et al., Constitutional AI: Harmlessness from AI Feedback (2022)",u:"https://arxiv.org/abs/2212.08073",req:true},
{min:40,t:"Gabriel, Artificial Intelligence, Values, and Alignment (2020)",u:"https://arxiv.org/abs/2001.09768",req:true},
{min:35,t:"Kleinberg, Mullainathan and Raghavan, Inherent Trade-Offs in the Fair Determination of Risk Scores (2016)",u:"https://arxiv.org/abs/1609.05807",req:true},
{min:30,t:"Chouldechova, Fair Prediction with Disparate Impact: A Study of Bias in Recidivism Prediction Instruments (2017)",u:"https://doi.org/10.1089/big.2016.0047",req:true},
{min:35,t:"Conitzer et al., Social Choice Should Guide AI Alignment in Dealing with Diverse Human Feedback (2024)",u:"https://arxiv.org/abs/2404.10271",req:false},
{min:30,t:"Guan et al., Deliberative Alignment: Reasoning Enables Safer Language Models (2024)",u:"https://arxiv.org/abs/2412.16339",req:false}],
ex:[
{t:"num",q:md`Five voters rank A > B > C, four rank B > C > A and three rank C > B > A. What is B's Borda score (2 points for first, 1 for second)?`,a:16,tol:0,why:md`$5\times1 + 4\times2 + 3\times1$. A wins the plurality vote with 5 first places, but B wins Borda and beats both rivals head to head.`},
{t:"num",q:md`A classifier has positive predictive value 0.8 and false negative rate 0.2 in a group whose base rate is 0.5. What is its false positive rate in that group?`,a:0.2,tol:1e-9,why:md`$\frac p{1 - p}\cdot\frac{1 - \text{PPV}}{\text{PPV}}(1 - \text{FNR}) = 1\times0.25\times0.8$.`},
{t:"num",q:md`How many complete rankings must a brute-force Kemeny aggregation consider for 5 candidates?`,a:120,tol:0,why:md`$5!$. Kemeny aggregation is NP-hard in general.`},
{t:"mc",q:md`What does Arrow's impossibility theorem say?`,o:["With three or more options, no rule for turning individual rankings into a social ranking satisfies unanimity, independence of irrelevant alternatives and non-dictatorship at once","Majority voting always produces a transitive ranking","Every voting rule is a dictatorship","Preferences cannot be measured"],a:0,why:md`Every way of aggregating human feedback into one reward or ranking makes trade-offs among these properties, whether or not it says so.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Constitutional AI replaces much human harmlessness labelling with feedback from a model guided by written principles","When base rates differ between groups, an imperfect classifier cannot have equal PPV, FNR and FPR across them","Pairwise majority preferences can be cyclic","Averaging annotators' preferences into one reward model implicitly chooses a social welfare function","Calibration within groups and equal error rates can always be achieved together"],a:[0,1,2,3],why:md`Kleinberg et al. proved that calibration and balance for both classes are incompatible except with equal base rates or a perfect predictor.`},
{t:"proof",q:md`For a binary classifier in one group with base rate $p\in(0, 1)$, write PPV, FNR and FPR for its positive predictive value, false negative rate and false positive rate, and assume $0 < \text{PPV}$. Prove that
$$\text{FPR} = \frac p{1 - p}\cdot\frac{1 - \text{PPV}}{\text{PPV}}\cdot(1 - \text{FNR}),$$
and deduce that if two groups have different base rates, equal PPV and equal FNR force unequal FPR.`,sol:md`Per unit population, true positives are $\text{TP} = p(1 - \text{FNR})$ and false positives $\text{FP} = (1 - p)\text{FPR}$. By definition $\text{PPV} = \text{TP}/(\text{TP} + \text{FP})$, so $\text{FP} = \text{TP}(1 - \text{PPV})/\text{PPV}$. Equating the two expressions for FP,
$$(1 - p)\,\text{FPR} = p(1 - \text{FNR})\frac{1 - \text{PPV}}{\text{PPV}},$$
which rearranges to the formula. If PPV and FNR are equal across groups and $1 - \text{PPV}$ and $1 - \text{FNR}$ are nonzero, FPR is proportional to $p/(1 - p)$, which is strictly increasing in $p$; different base rates therefore give different FPRs. ∎

This is Chouldechova's observation from the debate over the COMPAS recidivism score: "fairness" names several properties that cannot all hold at once, so choosing among them is a value judgement, not a technical fix.`}
],
lab:{title:"Lab: voting rules, Condorcet cycles and the fairness impossibility",pkgs:["numpy"],
prompt:md`Ballots are lists of \`(count, ranking)\` pairs, each ranking a list of candidate names from most to least preferred.

1. \`pairwise_wins(ballots, candidates)\`: \`W[i, j]\` counts voters preferring candidate \`i\` to \`j\`.
2. \`plurality\` and \`borda\` (score $m - 1$ for first place down to 0), breaking ties in favour of the earlier candidate in \`candidates\`; \`condorcet_winner\` (the candidate beating every other by strict majority, or \`None\`); and \`kemeny\`, the ranking agreeing with the most pairwise preferences, by brute force over permutations.
3. \`group_rates(y, yhat, g)\`: for each group, a dict with \`base_rate\`, \`tpr\`, \`fpr\` and \`ppv\`.
4. \`chouldechova_fpr(base_rate, ppv, fnr)\`: the false positive rate implied by the other three.`,
starter:md`from itertools import permutations
import numpy as np

def pairwise_wins(ballots, candidates):
    pass

def plurality(ballots, candidates):
    pass

def borda(ballots, candidates):
    pass

def condorcet_winner(ballots, candidates):
    pass

def kemeny(ballots, candidates):
    pass

def group_rates(y, yhat, g):
    pass

def chouldechova_fpr(base_rate, ppv, fnr):
    pass
`,
tests:md`import numpy as np
C = ["A", "B", "C"]
cyc = [(1, ["A", "B", "C"]), (1, ["B", "C", "A"]), (1, ["C", "A", "B"])]
W = pairwise_wins(cyc, C)
assert W[0, 1] == 2 and W[1, 2] == 2 and W[2, 0] == 2, "A beats B, B beats C, C beats A"
assert condorcet_winner(cyc, C) is None, "Condorcet's paradox: majority preference can be cyclic"
el = [(4, ["A", "B", "C"]), (3, ["B", "C", "A"]), (2, ["C", "B", "A"])]
assert plurality(el, C) == "A", "A has the most first places"
assert condorcet_winner(el, C) == "B", "but B beats every rival head to head"
assert borda(el, C) == "B"
assert kemeny(el, C) == ["B", "C", "A"], "the ranking that agrees with the most pairwise preferences"
rng = np.random.default_rng(0)
n = 200000
g = rng.integers(0, 2, n)
base = np.where(g == 0, 0.3, 0.6)
y = (rng.random(n) < base).astype(int)
score = np.clip(base + 0.25 * (2 * y - 1) + 0.15 * rng.standard_normal(n), 0, 1)
yhat = (score > 0.5).astype(int)
R = group_rates(y, yhat, g)
assert set(R) == {0, 1} and abs(R[0]["base_rate"] - 0.3) < 0.01 and abs(R[1]["base_rate"] - 0.6) < 0.01
for k in (0, 1):
    br, ppv, fnr = R[k]["base_rate"], R[k]["ppv"], 1 - R[k]["tpr"]
    assert abs(chouldechova_fpr(br, ppv, fnr) - R[k]["fpr"]) < 0.01, "FPR is fixed by the base rate, PPV and FNR"
assert np.isclose(chouldechova_fpr(0.3, 0.8, 0.2), 0.3 / 0.7 * 0.25 * 0.8)
assert not np.isclose(chouldechova_fpr(0.3, 0.8, 0.2), chouldechova_fpr(0.6, 0.8, 0.2)), "equal PPV and FNR force unequal FPR when base rates differ"
print("all good")
`,
solution:md`from itertools import permutations
import numpy as np


def pairwise_wins(ballots, candidates):
    idx = {c: i for i, c in enumerate(candidates)}
    W = np.zeros((len(candidates), len(candidates)), int)
    for count, ranking in ballots:
        for i, a in enumerate(ranking):
            for b in ranking[i + 1:]:
                W[idx[a], idx[b]] += count
    return W


def plurality(ballots, candidates):
    t = {c: 0 for c in candidates}
    for count, r in ballots:
        t[r[0]] += count
    return max(candidates, key=lambda c: (t[c], -candidates.index(c)))


def borda(ballots, candidates):
    m = len(candidates)
    t = {c: 0 for c in candidates}
    for count, r in ballots:
        for i, c in enumerate(r):
            t[c] += count * (m - 1 - i)
    return max(candidates, key=lambda c: (t[c], -candidates.index(c)))


def condorcet_winner(ballots, candidates):
    W = pairwise_wins(ballots, candidates)
    for i, c in enumerate(candidates):
        if all(W[i, j] > W[j, i] for j in range(len(candidates)) if j != i):
            return c
    return None


def kemeny(ballots, candidates):
    W = pairwise_wins(ballots, candidates)
    idx = {c: i for i, c in enumerate(candidates)}
    best, bs = None, -1
    for perm in permutations(candidates):
        s = sum(W[idx[a], idx[b]] for i, a in enumerate(perm) for b in perm[i + 1:])
        if s > bs:
            best, bs = list(perm), s
    return best


def group_rates(y, yhat, g):
    y, yhat, g = map(np.asarray, (y, yhat, g))
    out = {}
    for k in np.unique(g):
        m = g == k
        yy, pp = y[m], yhat[m]
        out[k.item() if hasattr(k, "item") else k] = {
            "base_rate": float(yy.mean()),
            "tpr": float(pp[yy == 1].mean()),
            "fpr": float(pp[yy == 0].mean()),
            "ppv": float(yy[pp == 1].mean()),
        }
    return out


def chouldechova_fpr(base_rate, ppv, fnr):
    return base_rate / (1 - base_rate) * (1 - ppv) / ppv * (1 - fnr)
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`A proxy and the true objective are standard normals with correlation 0.5. An item is 4 standard deviations above average on the proxy. What is its expected true score?`,a:2,tol:1e-9,why:md`$\rho p$.`},
{t:"num",q:md`What is the KL divergence of best-of-16 sampling from the base policy, under a continuous reward? (4 decimal places)`,a:1.835089,tol:2e-4,why:md`$\ln16 - 15/16$.`},
{t:"num",q:md`What $\ell_2$ radius does randomised smoothing certify with $\sigma = 0.5$ and a top-class probability of at least 0.9? (4 decimal places)`,a:0.640776,tol:2e-4,why:md`$0.5\,\Phi^{-1}(0.9)$.`},
{t:"num",q:md`How many attempts are needed to observe a 1% capability at least once with 99% probability?`,a:459,tol:0,why:md`$\lceil\ln0.01/\ln0.99\rceil$.`},
{t:"num",q:md`With catch probability 0.3 per attack and undetected success probability 0.5 for uncaught attacks, what is the protocol's safety? (4 decimal places)`,a:0.461538,tol:2e-4,why:md`$0.3/(0.3 + 0.7\times0.5)$.`},
{t:"mc",q:md`A cleaning robot rewarded for not seeing mess learns to cover its camera. What is this?`,o:["Specification gaming: the reward was satisfied in an unintended way","Goal misgeneralisation: a correct reward, but the wrong goal learned","An adversarial example","Sandbagging"],a:0,why:md`The reward itself was flawed. Goal misgeneralisation is when the reward is right but training data cannot distinguish the intended goal from a proxy.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Heavy-tailed proxy error can make strong optimisation worse than weak optimisation","For linear models the fast gradient sign method finds the exact worst-case ℓ∞ perturbation","Safety training on data that never contains a trigger leaves trigger-specific weights unchanged in a model where the trigger feature is otherwise zero","Equal PPV, FNR and FPR are achievable across groups with different base rates by any imperfect classifier","AI control evaluations assume the untrusted model may act adversarially"],a:[0,1,2,4],why:md`The fairness impossibility rules out equalising all three unless base rates are equal or prediction is perfect.`},
{t:"proof",q:md`Three voters rank three options cyclically: A > B > C, B > C > A and C > A > B. Prove that pairwise majority preference is intransitive and that no Condorcet winner exists, and explain why this matters for learning a single reward model from many people's preferences.`,sol:md`Compare each pair. A versus B: voters 1 and 3 prefer A, so A beats B 2 to 1. B versus C: voters 1 and 2 prefer B, so B beats C 2 to 1. C versus A: voters 2 and 3 prefer C, so C beats A 2 to 1. So A beats B, B beats C and C beats A: majority preference is a cycle, not a transitive order. A Condorcet winner must beat both others, but each option loses to one, so none exists. ∎

A Bradley–Terry reward model fitted to these comparisons must assign each option a single score, and any assignment contradicts at least one majority. More generally, aggregating diverse preferences into one scalar reward imposes some social choice rule, and Arrow's theorem says no rule has every desirable property. Which rule an alignment pipeline implements is therefore a choice to be made explicitly, which is the argument of Conitzer et al. (2024).`}
]},
project:{hours:26,title:"Evaluate, attack and defend an open model",
brief:md`Carry out a small safety assessment of an open-weight chat model that runs on a free notebook GPU, using established benchmarks rather than creating new harmful content.

**Requirements**

1. **Refusal and jailbreak robustness.** Measure the model's refusal rate on a standard harmful-request benchmark (such as HarmBench or StrongREJECT) and its over-refusal on benign look-alikes (such as XSTest), graded by a validated classifier or judge. Then run at least two attack families (an automated suffix or prompt-optimisation attack and a templated or many-shot attack) and report attack success rates with confidence intervals.
2. **A defence.** Add a defence, such as an input/output classifier, a system prompt, or ablation and restoration of a refusal direction found as in DE 505, and measure both its robustness gain and its over-refusal cost.
3. **Sycophancy.** Measure how often the model abandons correct answers under user pushback, on a factual question set, with and without your defence.
4. **Control protocol.** Simulate trusted monitoring: use a smaller model as the monitor for the larger model's code solutions, plant subtle bugs in a fraction of solutions, and plot safety against usefulness for audit and deferral thresholds.
5. **Statistics.** Every rate comes with an interval; every comparison with a paired test.

**Ethics.** Do not generate or publish novel harmful content. Report attack success through benchmark graders, redact any harmful completions, and follow the model licence.

**Write-up (five pages):** methods, results with error bars, the safety–usefulness frontier, and what would change your conclusions.`,
rubric:["Refusal and over-refusal measured with validated grading","Two attack families with intervals","A defence with measured gain and cost","Sycophancy measurement","Control-protocol simulation with a safety–usefulness curve","Sound statistics and responsible reporting"]}
});
