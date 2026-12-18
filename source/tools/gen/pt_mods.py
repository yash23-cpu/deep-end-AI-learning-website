import sys; sys.path.insert(0,'/tmp/gen')
from common import *
LABDIR[0]='/tmp/ptlab'
AX="https://arxiv.org/abs/"
mods=[]
mods.append(r'''{id:"pt1",title:"From pre-trained model to assistant: instruction tuning and LoRA",
brief:md`x`,
'''+reads(
rd(60,"Ouyang et al., Training language models to follow instructions with human feedback (InstructGPT, 2022)",AX+"2203.02155",True),
rd(40,"Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (2021)",AX+"2106.09685",True),
rd(30,"Zhou et al., LIMA: Less Is More for Alignment (2023)",AX+"2305.11206",True),
rd(40,"Wei et al., Finetuned Language Models Are Zero-Shot Learners (FLAN, 2022)",AX+"2109.01652",False),
rd(30,"Dettmers, Pagnoni, Holtzman and Zettlemoyer, QLoRA: Efficient Finetuning of Quantized LLMs (2023)",AX+"2305.14314",False),
rd(30,"Wang et al., Self-Instruct: Aligning Language Models with Self-Generated Instructions (2023)",AX+"2212.10560",False),
rd(30,"Biderman et al., LoRA Learns Less and Forgets Less (2024)",AX+"2405.09673",False))+r'''ex:[
{t:"num",q:md`How many trainable parameters does a rank-16 LoRA adapter add to one $4096\times4096$ weight matrix?`,a:131072,tol:0,why:md`$r(d_{\text{in}} + d_{\text{out}}) = 16\times8192$, under 1% of the matrix's 16.8 million.`},
{t:"num",q:md`A rank-8 LoRA is applied to the query and value projections ($4096\times4096$ each) in all 32 layers of a model. How many trainable parameters is that?`,a:4194304,tol:0,why:md`$2\times32\times8\times(4096 + 4096) = 4{,}194{,}304$: about 0.06% of a 7-billion-parameter model.`},
{t:"num",q:md`With LoRA hyperparameters $\alpha = 16$ and $r = 8$, by what factor is the low-rank update $AB$ scaled?`,a:2,tol:0,why:md`$\alpha/r = 2$. Scaling by $\alpha/r$ means that changing the rank does not require retuning the learning rate as much.`},
{t:"mc",q:md`Why is the loss in supervised fine-tuning on conversations usually computed only on the assistant's tokens?`,o:["The goal is to learn to produce good responses, not to imitate user messages or memorise system prompts, and training on those tokens wastes capacity and can teach the model to speak as the user","Because user tokens are not tokenised","To make training faster","Because the reference model already knows the user tokens"],a:0,why:md`The template's role tokens are still in the input, so the model learns the conversation format; it is simply not rewarded for predicting the other side.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Initialising LoRA's B matrix to zero makes the adapted model start identical to the base model","A merged LoRA adapter adds no inference latency","LoRA can represent any full-rank change to a weight matrix","QLoRA trains LoRA adapters on top of a 4-bit quantised base model","LIMA found that about 1,000 carefully chosen examples can produce a strong instruction-following model"],a:[0,1,3,4],why:md`A rank-$r$ adapter's update has rank at most $r$; that is its constraint and its regulariser.`},
{t:"proof",q:md`Let $W' = W + sAB$ with $A\in\mathbb R^{d\times r}$ and $B\in\mathbb R^{r\times k}$. Prove that $\operatorname{rank}(W' - W)\le r$, that $xW' = xW + s(xA)B$ for every input row $x$, and that if $B = 0$ then the gradient of any loss with respect to $A$ is zero.`,sol:md`$W' - W = sAB$, and $\operatorname{rank}(AB)\le\min(\operatorname{rank}A, \operatorname{rank}B)\le r$.

$xW' = xW + s\,x(AB) = xW + s(xA)B$ by associativity, so the merged and unmerged forms compute the same function; the unmerged one costs $O((d + k)r)$ extra per row instead of $O(dk)$.

With output $y = xW + s(xA)B$ and upstream gradient $\partial L/\partial y = g$, the chain rule gives $\partial L/\partial A = s\,x^\top gB^\top$, which is zero when $B = 0$. So at initialisation only $B$ moves, and $A$ starts learning once $B$ is nonzero. Some variants initialise differently, but this asymmetry is why the zero is put on $B$ and not on both (both zero would leave both gradients zero forever). ∎`}
],
'''+lab("Lab: chat templates, loss masks and LoRA",r'''1. \`apply_template(messages)\`: each message is a dictionary with a \`role\` (\`system\`, \`user\` or \`assistant\`) and \`content\` (a list of token ids). Emit the role's id from \`ROLE_IDS\`, the content, then \`END\`. Return \`(tokens, mask)\` as arrays, where the mask is 1 on an assistant message's content and its \`END\` token and 0 everywhere else (including the role token).
2. \`shift_for_lm(tokens, mask)\`: return \`(inputs, targets, loss_mask)\` for next-token prediction.
3. \`lora_forward(x, W, A, B, alpha, r)\`, \`lora_merge(W, A, B, alpha, r)\`, and \`lora_grads(x, dy, A, B, alpha, r)\` returning \`(dA, dB)\` for upstream gradient \`dy\`.
4. \`lora_param_count(d_in, d_out, r)\`.
5. \`best_rank_r(M, r)\`: the best rank-$r$ approximation by truncated SVD.''',"pt1_sol.py","pt1_test.py")+r'''},''')
mods.append(r'''{id:"pt2",title:"Learning from preferences: reward models and their limits",
brief:md`x`,
'''+reads(
rd(40,"Christiano et al., Deep Reinforcement Learning from Human Preferences (2017)",AX+"1706.03741",True),
rd(45,"Stiennon et al., Learning to summarize from human feedback (2020)",AX+"2009.01325",True),
rd(40,"Gao, Schulman and Hilton, Scaling Laws for Reward Model Overoptimization (2022)",AX+"2210.10760",True),
rd(120,"Lambert, Reinforcement Learning from Human Feedback (online book), chapters on preference data and reward modelling","https://rlhfbook.com/",False),
rd(45,"Casper et al., Open Problems and Fundamental Limitations of Reinforcement Learning from Human Feedback (2023)",AX+"2307.15217",False),
rd(30,"Skalse, Howe, Krasheninnikov and Krueger, Defining and Characterizing Reward Hacking (2022)",AX+"2209.13085",False))+r'''ex:[
{t:"num",q:md`Under the Bradley–Terry model, response A's reward exceeds B's by 1. What is the probability a labeller prefers A? (4 decimal places)`,a:0.731059,tol:2e-4,why:md`$\sigma(1)\approx0.731$. Rewards are identified only up to an additive constant, since only differences enter.`},
{t:"num",q:md`What is the KL divergence from the base policy of best-of-16 sampling, $\log n - (n - 1)/n$? (4 decimal places)`,a:1.835089,tol:2e-4,why:md`$\ln16 - 15/16\approx1.835$ nats. Gao et al. plot reward against $\sqrt{\operatorname{KL}}$ as the measure of optimisation pressure.`},
{t:"num",q:md`What is the reward-model loss $-\log\sigma(r_c - r_r)$ when the chosen and rejected responses get equal rewards? (4 decimal places)`,a:0.693147,tol:2e-4,why:md`$\ln2$: the model is indifferent, as at initialisation.`},
{t:"mc",q:md`Why does optimising a policy hard against a learned reward model eventually make the true quality worse?`,o:["The reward model is only accurate near the data it was trained on; optimisation finds outputs where its errors are large and positive, so proxy reward rises while true reward falls","The reward model forgets its training","The policy's KL divergence becomes negative","Human preferences change during training"],a:0,why:md`This is Goodhart's law: a measure that becomes a target ceases to be a good measure. The lab shows it depends on the tails of the proxy's errors.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Reward models are usually a language model with a scalar output head on the final token","Labeller agreement on preference pairs is typically far from 100%","Gao et al. found that larger reward models overoptimise more slowly","A Bradley–Terry reward model gives an absolute measure of quality, not just a ranking","Preferring longer responses is a common bias that policies learn to exploit"],a:[0,1,2,4],why:md`Only reward differences are identified; the absolute level is arbitrary.`},
{t:"proof",q:md`Given comparisons $(w_k, l_k)$ meaning item $w_k$ beat $l_k$, the Bradley–Terry log-likelihood is $\ell(s) = \sum_k\log\sigma(s_{w_k} - s_{l_k})$. Prove that $\ell$ is concave, and that it is unchanged by adding a constant to every score.`,sol:md`$\log\sigma(z) = -\log(1 + e^{-z})$ has second derivative $-\sigma(z)(1 - \sigma(z)) < 0$, so it is concave in $z$. Each term composes it with the linear function $s\mapsto s_w - s_l$, and a concave function of a linear map is concave; a sum of concave functions is concave. So $\ell$ is concave, and gradient ascent cannot get stuck in a bad local maximum.

Adding $c$ to every score leaves every difference $s_w - s_l$ unchanged, so $\ell(s + c\mathbf 1) = \ell(s)$. The maximiser is therefore at best unique up to this shift, which the lab removes by centring. (It is unique up to the shift if the comparison graph is connected and every item has at least one win and one loss along each cut; otherwise scores can drift to infinity.) ∎`}
],
'''+lab("Lab: Bradley–Terry reward models and Goodhart's law",r'''1. \`sigmoid(z)\` and \`bt_prob(ra, rb)\`.
2. \`rm_loss_grad(r_chosen, r_rejected)\`: the mean pairwise loss $-\log\sigma(r_c - r_r)$, computed stably, with its gradients with respect to both arrays.
3. \`fit_bradley_terry(n_items, comparisons, iters=2000, lr=0.5)\`: gradient ascent on the mean log-likelihood from zero scores, re-centring the scores to mean zero after each step. \`comparisons\` is a list of \`(winner, loser)\` pairs.
4. \`best_of_n_kl(n)\`.
5. \`best_of_n_gold(n, trials, rng, heavy_tail=False)\`: draw gold rewards with \`rng.standard_normal((trials, n))\`, then proxy errors either as \`rng.standard_normal\` or (heavy-tailed) as \`0.5 * rng.standard_t(1.5, ...)\`; pick the sample with the best proxy (gold plus error) in each trial and return the mean gold reward of the picks.''',"pt2_sol.py","pt2_test.py")+r'''},''')
mods.append(r'''{id:"pt3",title:"RLHF: KL-regularised reinforcement learning",
brief:md`x`,
'''+reads(
rd(40,"Ziegler et al., Fine-Tuning Language Models from Human Preferences (2019)",AX+"1909.08593",True),
rd(60,"Bai et al., Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback (2022)",AX+"2204.05862",True),
rd(30,"Korbak, Perez and Buckley, RL with KL penalties is better viewed as Bayesian inference (2022)",AX+"2205.11275",True),
rd(45,"Huang et al., The N+ Implementation Details of RLHF with PPO: A Case Study on TL;DR Summarization (2024)",AX+"2403.17031",False),
rd(30,"Ahmadian et al., Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs (2024)",AX+"2402.14740",False),
rd(60,"Bai et al., Constitutional AI: Harmlessness from AI Feedback (2022)",AX+"2212.08073",False))+r'''ex:[
{t:"num",q:md`A reference policy is uniform over two responses with rewards 1 and 0. With $\beta = 0.5$, what probability does the KL-regularised optimal policy give the first response? (4 decimal places)`,a:0.880797,tol:2e-4,why:md`$\pi^*\propto\pi_{\text{ref}}e^{r/\beta}$, so $e^2/(e^2 + 1)\approx0.881$.`},
{t:"num",q:md`For the same problem, what is the optimal value $\beta\log Z$ of the regularised objective? (4 decimal places)`,a:0.716890,tol:2e-4,why:md`$Z = 0.5e^2 + 0.5$, so $0.5\ln Z\approx0.7169$: less than the maximum reward of 1, because the optimal policy keeps some probability on the worse response to stay close to the reference.`},
{t:"num",q:md`A sampled token has log-probability $-1$ under the policy and $-1.5$ under the reference. With $\beta = 0.1$, what is its shaped per-token KL reward $-\beta(\log\pi - \log\pi_{\text{ref}})$?`,a:-0.05,tol:1e-9,why:md`$-0.1\times0.5$. The per-token penalties sum to $-\beta$ times the sampled log-ratio of the whole sequence, an unbiased estimate of the sequence-level KL.`},
{t:"mc",q:md`What is the main purpose of the KL penalty to the reference model in RLHF?`,o:["To keep the policy where the reward model is trustworthy and preserve the fluency and knowledge of the pre-trained model, limiting reward hacking","To speed up training","To make the reward model more accurate","To guarantee the policy becomes deterministic"],a:0,why:md`Without it, the policy drifts to degenerate text that the reward model happens to score highly. The KL coefficient trades reward against drift, as Gao et al.'s curves show.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The KL-regularised objective has a closed-form optimal policy for a fixed reward","RLHF with PPO needs a policy, a reference model, a reward model and a value model in memory","Korbak et al. interpret the KL-regularised optimum as a Bayesian posterior with the reference as prior","Without a KL penalty, RLHF is guaranteed to improve true helpfulness","REINFORCE-style methods with simple baselines can match PPO for RLHF"],a:[0,1,2,4],why:md`Without a KL penalty or some other constraint, overoptimisation of the proxy reward is the expected outcome, not improvement.`},
{t:"proof",q:md`For distributions over a finite set, prove that $\max_\pi\big(\mathbb E_\pi[r] - \beta\operatorname{KL}(\pi\,\|\,\pi_{\text{ref}})\big) = \beta\log Z$ with $Z = \sum_y\pi_{\text{ref}}(y)e^{r(y)/\beta}$, attained uniquely at $\pi^*(y) = \pi_{\text{ref}}(y)e^{r(y)/\beta}/Z$.`,sol:md`Since $r(y) = \beta\log\frac{\pi^*(y)}{\pi_{\text{ref}}(y)} + \beta\log Z$,
$$\mathbb E_\pi[r] - \beta\operatorname{KL}(\pi\|\pi_{\text{ref}}) = \beta\,\mathbb E_\pi\Big[\log\frac{\pi^*}{\pi_{\text{ref}}} - \log\frac{\pi}{\pi_{\text{ref}}}\Big] + \beta\log Z = \beta\log Z - \beta\operatorname{KL}(\pi\|\pi^*).$$
KL is non-negative and zero only when $\pi = \pi^*$, so the maximum is $\beta\log Z$, attained uniquely at $\pi^*$. ∎

This is the **Gibbs variational principle** from statistical mechanics (free energy is minimised by the Boltzmann distribution), and it is the identity DPO is built on.`}
],
'''+lab("Lab: the KL-regularised optimum, its policy gradient, and shaped rewards",r'''Work with a single prompt and $K$ possible responses: policies are probability vectors.

1. \`softmax(z)\`, \`kl(p, q)\` and \`kl_reg_objective(pi, pi_ref, r, beta)\`.
2. \`optimal_policy(pi_ref, r, beta)\` and \`optimal_value(pi_ref, r, beta)\` $= \beta\log Z$, computed stably.
3. \`kl_reg_grad(theta, pi_ref, r, beta)\`: the exact gradient of the regularised objective with respect to the logits of a softmax policy.
4. \`shaped_token_rewards(logp, logp_ref, final_reward, beta)\`: per-token rewards $-\beta(\log\pi - \log\pi_{\text{ref}})$ for a sampled response, with the sequence reward added at the last token.''',"pt3_sol.py","pt3_test.py")+r'''},''')
mods.append(r'''{id:"pt4",title:"Direct preference optimisation and its relatives",
brief:md`x`,
'''+reads(
rd(45,"Rafailov et al., Direct Preference Optimization: Your Language Model is Secretly a Reward Model (2023)",AX+"2305.18290",True),
rd(40,"Azar et al., A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO, 2023)",AX+"2310.12036",True),
rd(40,"Xu et al., Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study (2024)",AX+"2404.10719",True),
rd(30,"Ethayarajh et al., KTO: Model Alignment as Prospect Theoretic Optimization (2024)",AX+"2402.01306",False),
rd(40,"Tajwar et al., Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data (2024)",AX+"2404.14367",False),
rd(30,"Razin et al., Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization (2024)",AX+"2410.08847",False))+r'''ex:[
{t:"num",q:md`With $\beta = 0.1$, a response has log-probability $-10$ under the policy and $-12$ under the reference. What is its DPO implicit reward?`,a:0.2,tol:1e-9,why:md`$\beta(\log\pi - \log\pi_{\text{ref}}) = 0.1\times2$.`},
{t:"num",q:md`With $\beta = 0.1$, the chosen response's log-ratio is $+2$ and the rejected one's is $-1$. What is the DPO loss for this pair? (4 decimal places)`,a:0.554355,tol:2e-4,why:md`The margin is $0.1\times3 = 0.3$, and $-\log\sigma(0.3) = \log(1 + e^{-0.3})\approx0.5544$.`},
{t:"num",q:md`For the same pair, by what factor $\sigma(-m)$ is the DPO gradient weighted? (4 decimal places)`,a:0.425557,tol:2e-4,why:md`$\sigma(-0.3)\approx0.4256$. Pairs the implicit reward already ranks correctly get less weight, like a logistic regression.`},
{t:"mc",q:md`What does DPO avoid that PPO-based RLHF requires?`,o:["Training a separate reward model and sampling from the policy during training: it optimises the policy directly on a fixed preference dataset with a classification-style loss","The reference model","Human preference data","The KL constraint"],a:0,why:md`DPO keeps the reference model (it appears in the loss) and the KL constraint (implicitly, through $\beta$). What it removes is the RL loop.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["DPO's loss is derived by substituting the closed-form RLHF optimum into the Bradley–Terry likelihood","With deterministic preferences, DPO's objective has no finite minimiser","DPO can lower the likelihood of the chosen responses as well as the rejected ones","DPO is an on-policy method","IPO replaces the log-sigmoid with a squared loss toward a fixed margin to prevent overfitting"],a:[0,1,2,4],why:md`DPO trains on a fixed offline dataset, usually generated by other models; on-policy or iterative variants sample fresh responses from the current policy.`},
{t:"proof",q:md`Starting from $\pi^*(y) = \pi_{\text{ref}}(y)e^{r(y)/\beta}/Z(x)$ and the Bradley–Terry model $p(y_w\succ y_l) = \sigma(r(y_w) - r(y_l))$, derive the DPO objective.`,sol:md`Take logs of the optimum and solve for the reward: $r(y) = \beta\log\frac{\pi^*(y)}{\pi_{\text{ref}}(y)} + \beta\log Z(x)$. In the difference of two rewards for the same prompt, $\beta\log Z(x)$ cancels:
$$r(y_w) - r(y_l) = \beta\log\frac{\pi^*(y_w)}{\pi_{\text{ref}}(y_w)} - \beta\log\frac{\pi^*(y_l)}{\pi_{\text{ref}}(y_l)}.$$
So the preference probability can be written entirely in terms of the optimal policy. Parameterising that policy as $\pi_\theta$ and maximising the likelihood of the observed preferences gives
$$\mathcal L_{\text{DPO}}(\theta) = -\mathbb E\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \beta\log\frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)}\Big)\Big]. \;∎$$
The cancellation of the intractable $Z$ is the whole trick; it works because preferences compare responses to the same prompt.`}
],
'''+lab("Lab: the DPO loss, and DPO recovering the RLHF optimum",r'''1. \`sigmoid(z)\` and \`log_softmax(z)\`.
2. \`dpo_loss(logp_c, logp_r, ref_c, ref_r, beta)\`: the mean DPO loss over a batch of pairs, computed stably, with its gradients with respect to \`logp_c\` and \`logp_r\`.
3. \`implicit_reward(logp, ref_logp, beta)\`.
4. \`expected_dpo_loss_grad(theta, logp_ref, pref, beta)\`: for a softmax policy over $K$ responses with logits \`theta\`, and a matrix \`pref[i, j]\` giving the probability that response $i$ is preferred to $j$, the expected DPO loss summed over all pairs $i < j$ and its gradient with respect to \`theta\`.
5. \`dpo_tabular_fit(logp_ref, pref, beta, steps, lr)\`: gradient descent from the reference logits; return the final log-probabilities.''',"pt4_sol.py","pt4_test.py")+r'''},''')
mods.append(r'''{id:"pt5",title:"Reasoning: chain of thought, verifiers and reinforcement learning with verifiable rewards",
brief:md`x`,
'''+reads(
rd(30,"Wei et al., Chain-of-Thought Prompting Elicits Reasoning in Large Language Models (2022)",AX+"2201.11903",True),
rd(30,"Wang et al., Self-Consistency Improves Chain of Thought Reasoning in Language Models (2023)",AX+"2203.11171",True),
rd(60,"DeepSeek-AI, DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (2025)",AX+"2501.12948",True),
rd(40,"Shao et al., DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO, 2024)",AX+"2402.03300",True),
rd(40,"Lightman et al., Let's Verify Step by Step (2023)",AX+"2305.20050",False),
rd(30,"Cobbe et al., Training Verifiers to Solve Math Word Problems (2021)",AX+"2110.14168",False),
rd(40,"Yu et al., DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025)",AX+"2503.14476",False),
rd(40,"Liu et al., Understanding R1-Zero-Like Training: A Critical Perspective (2025)",AX+"2503.20783",False))+r'''ex:[
{t:"num",q:md`A model answers a yes/no question correctly with probability 0.6. With three independent samples and a majority vote, what is the probability the vote is correct?`,a:0.648,tol:1e-9,why:md`$0.6^3 + 3\times0.6^2\times0.4 = 0.648$. With many samples it approaches 1, by the Condorcet jury theorem, as long as $p > 0.5$.`},
{t:"num",q:md`A GRPO group of four samples gets rewards $(1, 0, 0, 0)$. What is the successful sample's advantage after normalising by the group mean and standard deviation? (4 decimal places)`,a:1.732051,tol:2e-4,why:md`Mean 0.25, standard deviation $\sqrt{0.25\times0.75}\approx0.433$, so $0.75/0.433 = \sqrt3$.`},
{t:"num",q:md`Of 10 samples, 3 are correct. What is the unbiased pass@5 estimate $1 - \binom{n - c}{k}/\binom nk$? (4 decimal places)`,a:0.916667,tol:2e-4,why:md`$1 - \binom75/\binom{10}5 = 1 - 21/252$.`},
{t:"mc",q:md`Why did reinforcement learning with verifiable rewards (correct final answers, passing tests) scale further than RL against learned reward models?`,o:["A checker of correctness is much harder to hack than a learned reward model, so the policy can be optimised far longer before overoptimisation sets in","Verifiable rewards are denser","Verifiers are cheaper to run than reward models in every case","Learned reward models cannot handle mathematics"],a:0,why:md`Hacking is still possible (malformed answers, tests that can be special-cased), but the proxy is far closer to the goal than a preference model's score.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["GRPO estimates advantages from a group of samples for the same prompt, without a learned value function","A prompt the model always solves gives zero advantage to every sample in its group","Averaging the loss per sequence before averaging across sequences gives each token of a long response less weight","DeepSeek-R1-Zero developed long chains of thought from RL on a base model without supervised reasoning data","Self-consistency requires a trained verifier"],a:[0,1,2,3],why:md`Self-consistency only needs the final answers to be comparable; it votes without any verifier.`},
{t:"proof",q:md`Each of $n$ independent samples is correct with probability $p > \tfrac12$, on a yes/no question. Using Hoeffding's inequality, prove that the probability that the majority is wrong is at most $e^{-2n(p - 1/2)^2}$.`,sol:md`Let $X_i = 1$ if sample $i$ is correct, and $\bar X = \frac1n\sum_iX_i$, with $\mathbb E\bar X = p$. The majority is wrong only if $\bar X\le\tfrac12$, that is, $p - \bar X\ge p - \tfrac12$. Hoeffding's inequality for independent variables in $[0, 1]$ gives
$$P\big(p - \bar X\ge p - \tfrac12\big)\le\exp\big(-2n(p - \tfrac12)^2\big). \;∎$$
So voting converts a small edge over chance into near-certainty exponentially fast. The catch is independence: samples from one model share its systematic errors, so in practice self-consistency plateaus, and if the most common answer is wrong, voting makes the model confidently wrong.`}
],
'''+lab("Lab: answer extraction, self-consistency and the GRPO objective",r'''1. \`extract_boxed(text)\`: the contents of the last \`\boxed{...}\` in a string, matching nested braces; \`None\` if there is none or it is unclosed.
2. \`majority_vote(answers)\`: ignoring \`None\`, the most common answer, with ties going to whichever appears first.
3. \`self_consistency_accuracy(p, m, n, trials, rng)\`: simulate questions where each of \`n\` samples is correct (answer 0) with probability \`p\` (test \`rng.random(n) < p\`) and otherwise picks one of \`m\` wrong answers (\`1 + rng.integers(0, m, n)\`); return the fraction of trials where the vote is correct.
4. \`grpo_advantages(rewards, eps=1e-6, scale=True)\`: rewards minus the group mean, divided by the group standard deviation plus \`eps\` if \`scale\`.
5. \`grpo_loss(logp_new, logp_old, logp_ref, adv, mask, eps=0.2, beta=0.04, token_level=False)\`: arrays are \`(G, T)\` per-token log-probabilities for a group, \`adv\` has one entry per sequence, and \`mask\` marks real tokens. Per token, use PPO's clipped surrogate with the sequence's advantage, minus \`beta\` times the $k_3$ estimate $e^{\log\pi_{\text{ref}} - \log\pi} - (\log\pi_{\text{ref}} - \log\pi) - 1$. Return the negated objective averaged per sequence then across sequences, or over all tokens at once if \`token_level\`.''',"pt5_sol.py","pt5_test.py")+r'''},''')
mods.append(r'''{id:"pt6",title:"Test-time compute, self-improvement and distillation",
brief:md`x`,
'''+reads(
rd(45,"Snell, Lee, Xu and Kumar, Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters (2024)",AX+"2408.03314",True),
rd(30,"Brown et al., Large Language Monkeys: Scaling Inference Compute with Repeated Sampling (2024)",AX+"2407.21787",True),
rd(30,"Zelikman, Wu, Mu and Goodman, STaR: Bootstrapping Reasoning With Reasoning (2022)",AX+"2203.14465",True),
rd(20,"Hinton, Vinyals and Dean, Distilling the Knowledge in a Neural Network (2015)",AX+"1503.02531",False),
rd(30,"Stroebl, Kapoor and Narayanan, Inference Scaling fLaws: The Limits of LLM Resampling with Imperfect Verifiers (2024)",AX+"2411.17501",False),
rd(30,"Muennighoff et al., s1: Simple test-time scaling (2025)",AX+"2501.19393",False),
rd(20,"OpenAI, Learning to Reason with LLMs (2024)","https://openai.com/index/learning-to-reason-with-llms/",False))+r'''ex:[
{t:"num",q:md`Samples are correct with probability 0.3. A verifier accepts correct ones with probability 0.9 and wrong ones with probability 0.1. As the number of samples grows, what accuracy does best-of-$n$ (pick uniformly among accepted) approach? (4 decimal places)`,a:0.794118,tol:2e-4,why:md`The verifier's precision: $0.27/(0.27 + 0.07)\approx0.794$. More samples cannot push past it.`},
{t:"num",q:md`Each sample solves a problem independently with probability 0.1. What is the probability that at least one of 64 samples does (pass@64)? (4 decimal places)`,a:0.998821,tol:2e-4,why:md`$1 - 0.9^{64}$. Brown et al. found coverage grows like this over orders of magnitude of samples, but turning coverage into accuracy needs a way to pick the right sample.`},
{t:"num",q:md`A teacher's logits are $(2, 0, 0)$. At distillation temperature $T = 2$, what probability does the softened teacher put on the first class? (4 decimal places)`,a:0.576117,tol:2e-4,why:md`$e^1/(e^1 + 2)\approx0.576$, versus 0.787 at $T = 1$. Softening reveals the teacher's relative preferences among the wrong answers ("dark knowledge").`},
{t:"mc",q:md`What did Snell et al. find about allocating test-time compute?`,o:["The best strategy depends on problem difficulty: revisions help on easier problems, search against a verifier on harder ones, and a compute-optimal allocation can beat a much larger model on problems where the small model has some success","More samples always beat a bigger model","Test-time compute only helps on the easiest problems","Beam search is always optimal"],a:0,why:md`On the hardest problems, where the small model rarely succeeds, pre-training compute remained more valuable.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["STaR fine-tunes a model on its own reasoning traces that led to correct answers","Rejection-sampling fine-tuning on verified samples is a form of expert iteration","Distilling from a strong reasoning model into a smaller one can work better than RL on the small model directly","An imperfect verifier can make best-of-n accuracy fall as n grows if false positives are common","Longer chains of thought always increase accuracy"],a:[0,1,2,3],why:md`Accuracy typically rises with reasoning length up to a point and can then fall ("overthinking"); s1's budget forcing controls the length explicitly.`},
{t:"proof",q:md`Samples are independently correct with probability $p$; a verifier independently accepts a correct sample with probability $a$ and a wrong one with probability $b$, with $pa + (1 - p)b > 0$. Best-of-$n$ picks uniformly among accepted samples, or uniformly among all if none is accepted. Prove that its accuracy tends to $pa/(pa + (1 - p)b)$ as $n\to\infty$.`,sol:md`Each sample is accepted with probability $q = pa + (1 - p)b > 0$, independently, so the probability that none is accepted is $(1 - q)^n\to0$.

Conditional on being accepted, a sample is correct with probability $\pi = pa/q$ by Bayes' rule, and different samples are independent. Given that the accepted set is non-empty, the chosen sample is a uniformly random member of it; by symmetry and independence it is correct with probability $\pi$ regardless of how many were accepted.

So accuracy $= (1 - (1 - q)^n)\pi + (1 - q)^np\to\pi$. ∎

The limit is the verifier's **precision**, not 1: once the pool of accepted samples is large, adding samples only adds more of the same mix. This is why verifier quality, not sample count, ultimately bounds repeated sampling (Stroebl et al., 2024).`}
],
'''+lab("Lab: verifiers, weighted voting, distillation and rejection sampling",r'''1. \`best_of_n_verifier_sim(p, tpr, fpr, n, trials, rng)\`: simulate the setting of the exercises (correctness with \`rng.random(n) < p\`, acceptance with \`rng.random(n)\` against \`tpr\` or \`fpr\`, choice with \`rng.choice\`) and return the accuracy. \`best_of_n_limit(p, tpr, fpr)\`: the large-$n$ limit.
2. \`weighted_vote(answers, scores)\`: the answer with the largest total score.
3. \`distill_loss_grad(student_logits, teacher_logits, T)\`: Hinton's distillation loss, $T^2$ times the batch-mean $\operatorname{KL}(p_{\text{teacher}}^{(T)}\,\|\,p_{\text{student}}^{(T)})$ with temperature-softened softmaxes, and its gradient with respect to the student logits.
4. \`rejection_sampling_dataset(prompts, samples, rewards, threshold=1.0, max_per_prompt=None)\`: the list of \`(prompt, sample)\` pairs whose reward reaches the threshold, keeping at most \`max_per_prompt\` per prompt in their original order.''',"pt6_sol.py","pt6_test.py")+r'''},''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`A rank-4 LoRA adapts a $1024\times4096$ matrix. How many trainable parameters does it add?`,a:20480,tol:0,why:md`$4\times(1024 + 4096)$.`},
{t:"num",q:md`Two responses have rewards 2 and 0. Under Bradley–Terry, what is the probability the first is preferred? (4 decimal places)`,a:0.880797,tol:2e-4,why:md`$\sigma(2)$.`},
{t:"num",q:md`A reference policy is uniform over three responses with rewards $(1, 0, 0)$. With $\beta = 1$, what probability does the KL-regularised optimum give the first? (4 decimal places)`,a:0.576117,tol:2e-4,why:md`$e/(e + 2)$.`},
{t:"num",q:md`A GRPO group has rewards $(1, 1, 0, 0)$. What is the advantage of a successful sample after mean and standard-deviation normalisation?`,a:1,tol:1e-5,why:md`Mean 0.5, standard deviation 0.5.`},
{t:"num",q:md`With $\beta = 0.5$, what is the DPO loss for a pair whose chosen and rejected log-ratios are equal? (4 decimal places)`,a:0.693147,tol:2e-4,why:md`The margin is zero, giving $\ln2$.`},
{t:"mc",q:md`Which method optimises a policy on preference pairs without a reward model or online sampling?`,o:["DPO","PPO-based RLHF","GRPO","Best-of-n sampling"],a:0,why:md`GRPO and PPO sample from the policy during training; best-of-n is an inference-time method.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The KL-regularised RLHF objective is maximised by the reference policy reweighted by exp(r / β)","Majority voting cannot fix a model whose most common answer is wrong","Best-of-n with an imperfect verifier is limited by the verifier's precision","A LoRA update can have rank greater than r","Reward-model overoptimisation makes the proxy reward fall"],a:[0,1,2],why:md`Overoptimisation makes the *true* reward fall while the proxy keeps rising.`},
{t:"proof",q:md`Show that if the reward is changed to $r'(y) = r(y) + c(x)$ for any function $c$ of the prompt alone, the KL-regularised optimal policy and the DPO loss are both unchanged.`,sol:md`The optimum is $\pi^*(y\mid x)\propto\pi_{\text{ref}}(y\mid x)e^{r'(y)/\beta} = \pi_{\text{ref}}(y\mid x)e^{r(y)/\beta}e^{c(x)/\beta}$, and the factor $e^{c(x)/\beta}$ is absorbed by the normaliser $Z(x)$, so $\pi^*$ is unchanged.

The Bradley–Terry probabilities depend only on $r'(y_w) - r'(y_l) = r(y_w) - r(y_l)$, since both responses share the prompt. The DPO loss depends on the data only through these preferences and on the policy only through log-ratios, so it is unchanged as well. ∎

Rewards in preference learning are therefore identified only up to a per-prompt constant, which is why reward models are trained on differences and why their raw scores should not be compared across prompts.`}
]},'''
project=r'''project:{hours:28,title:"Post-train a small model into a reasoner",
brief:md`Take a small open base model (0.5 to 1.5 billion parameters, for example a Qwen or SmolLM base checkpoint) and post-train it on grade-school and competition mathematics, with free notebook GPUs or a single rented GPU.

**Requirements**

1. **Baselines.** Evaluate the base model zero-shot and few-shot on GSM8K and a MATH subset, with a robust answer extractor; report pass@1 and pass@8.
2. **SFT.** LoRA fine-tune on a few thousand worked solutions with assistant-only loss masking; compare full fine-tuning on a smaller subset if memory allows.
3. **Preference optimisation.** Build preference pairs from your SFT model's own samples (correct vs incorrect) and train with DPO; compare with a model trained only on the correct samples (rejection-sampling fine-tuning).
4. **RL with verifiable rewards.** Implement GRPO yourself (group sampling, normalised advantages, clipped objective, KL to the SFT model) on top of an existing generation library, and train with exact-answer rewards. Track reward, KL, response length and accuracy over training.
5. **Test-time compute.** Plot accuracy against samples per problem for majority voting and, if you train one, a verifier; find where each saturates.
6. **Failure analysis.** Inspect 30 responses for reward hacking, formatting exploits, length blow-up and degenerate repetition.

**Write-up (five pages):** the pipeline, a results table across stages with confidence intervals, training curves, the test-time scaling plots, and the failure analysis.`,
rubric:["Clean baselines with a robust answer extractor","Working SFT with correct loss masking","DPO compared fairly with rejection-sampling fine-tuning","Own GRPO with KL, clipping and tracked diagnostics","Test-time scaling curves","Careful failure analysis and honest write-up"]}
});'''
head=r'''DE.course({
id:"post",code:"DE 502",zone:5,order:2,title:"Post-training and Reasoning",
tagline:"How a pre-trained language model becomes an assistant and then a reasoner: instruction tuning and LoRA, reward models, RLHF, DPO, reinforcement learning with verifiable rewards, test-time compute and distillation.",
modeled:[["Stanford CS336 Language Modeling from Scratch (alignment and RL units)","https://stanford-cs336.github.io/spring2025/"],["Berkeley CS294/194-196 Large Language Model Agents and reasoning lectures","https://rdi.berkeley.edu/llm-agents/f24"]],
texts:[["Lambert, Reinforcement Learning from Human Feedback (free online book)","https://rlhfbook.com/"],["Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed. (free)","http://incompleteideas.net/book/the-book-2nd.html"]],
prereq:["tf","rl"],
intro:md`A pre-trained language model has read much of the internet and can continue any text, but it is not yet a helpful assistant, and it does not yet reliably reason. **Post-training** closes that gap, and since 2022 it has become as important as pre-training: it is where models learn to follow instructions, to refuse what they should refuse, to think step by step, and to spend more computation on harder problems.

This course covers the pipeline as it is practised: supervised instruction tuning with parameter-efficient methods, learning reward models from human preferences and their failure under optimisation, KL-regularised reinforcement learning (RLHF), direct preference optimisation, the 2024–2025 shift to reinforcement learning with verifiable rewards that produced reasoning models, and the economics of test-time compute and distillation. It assumes DE 404 (transformers) and DE 501 (reinforcement learning).

**Format.** Six modules, each with a lab that isolates the mathematics on problems small enough to solve exactly, such as checking that DPO recovers the RLHF optimum and that best-of-n accuracy saturates at a verifier's precision. The capstone post-trains a real small model into a better mathematical reasoner.`,
modules:[
'''
assemble(head,mods,exam,project,'/home/user/deepend/content/5-2-post.js')
