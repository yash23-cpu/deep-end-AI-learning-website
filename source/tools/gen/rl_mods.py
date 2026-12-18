import sys; sys.path.insert(0,'/tmp/gen')
from common import *
LABDIR[0]='/tmp/rllab'
AX="https://arxiv.org/abs/"
SB="http://incompleteideas.net/book/the-book-2nd.html"
mods=[]
mods.append(r'''{id:"rl1",title:"Markov decision processes and dynamic programming",
brief:md`x`,
'''+reads(
rd(240,"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed. (2018), chapters 3 and 4",SB,True),
rd(90,"Silver, UCL Course on Reinforcement Learning, lectures 2 and 3 (video and slides)","https://www.davidsilver.uk/teaching/",True),
rd(60,"Szepesvári, Algorithms for Reinforcement Learning (2010), chapter 1","https://sites.ualberta.ca/~szepesva/rlbook.html",False),
rd(60,"Puterman, Markov Decision Processes: Discrete Stochastic Dynamic Programming (Wiley, 1994), chapter 6","https://doi.org/10.1002/9780470316887",False))+r'''ex:[
{t:"num",q:md`An agent receives reward 1 at every step forever, with discount factor 0.9. What is its return?`,a:10,tol:1e-9,why:md`$\sum_{t\ge0}0.9^t = 1/(1 - 0.9) = 10$. The discount sets an effective horizon of about $1/(1 - \gamma)$ steps.`},
{t:"num",q:md`A state gives reward 2, then with probability 0.5 ends the episode and with probability 0.5 returns to itself. With $\gamma = 1$, what is its value?`,a:4,tol:1e-9,why:md`$v = 2 + 0.5v$, so $v = 4$: the expected number of visits is 2.`},
{t:"num",q:md`Value iteration with $\gamma = 0.9$ shrinks the error $\|v_k - v^*\|_\infty$ by at least a factor $\gamma$ per iteration. How many iterations guarantee the error falls by a factor of $10^6$?`,a:132,tol:0,why:md`$k\ge\ln(10^{-6})/\ln0.9\approx131.1$, so 132. With $\gamma = 0.99$ it would take 1,375.`},
{t:"mc",q:md`Why does policy iteration terminate after finitely many iterations in a finite MDP?`,o:["Each iteration produces a strictly better policy until it stops changing, and there are finitely many deterministic policies","Because the Bellman operator is a contraction","Because values are bounded","It does not; it only converges in the limit"],a:0,why:md`The policy improvement theorem guarantees $v_{\pi'}\ge v_\pi$, with strict improvement somewhere unless $\pi$ is already optimal, so no policy repeats. In practice it converges in a handful of iterations.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Every finite MDP with γ < 1 has a deterministic optimal policy","The optimal value function is unique","The optimal policy is unique","Policy evaluation for a fixed policy is a linear system","Dynamic programming needs a model of the transition probabilities and rewards"],a:[0,1,3,4],why:md`Several policies can be optimal when actions tie; the optimal value function they share is unique, as the fixed point of a contraction.`},
{t:"proof",q:md`Let $(Tv)(s) = \max_a\big[R(s, a) + \gamma\sum_{s'}P(s'\mid s, a)v(s')\big]$. Prove that $\|Tv - Tw\|_\infty\le\gamma\|v - w\|_\infty$, and deduce that value iteration converges to a unique fixed point from any starting point.`,sol:md`For any functions $f, g$ of $a$, $|\max_af(a) - \max_ag(a)|\le\max_a|f(a) - g(a)|$. Hence, for each $s$,
$$|(Tv)(s) - (Tw)(s)|\le\max_a\gamma\Big|\sum_{s'}P(s'\mid s, a)(v(s') - w(s'))\Big|\le\gamma\max_a\sum_{s'}P(s'\mid s, a)\|v - w\|_\infty = \gamma\|v - w\|_\infty.$$
Taking the maximum over $s$ gives the contraction. The space of bounded functions with the sup norm is complete, so by the Banach fixed-point theorem $T$ has a unique fixed point $v^*$, and $\|T^kv_0 - v^*\|_\infty\le\gamma^k\|v_0 - v^*\|_\infty\to0$ for every $v_0$. ∎`}
],
'''+lab("Lab: policy evaluation, value iteration and policy iteration",r'''MDPs are arrays: \`P\` has shape \`(S, A, S)\` and \`R\` has shape \`(S, A)\` (expected reward). Policies are \`(S, A)\` arrays of action probabilities.

1. \`policy_matrices(P, R, pi)\` returning \`(P_pi, r_pi)\`, and \`evaluate_policy(P, R, pi, gamma)\` by solving the linear system exactly.
2. \`q_from_v(P, R, v, gamma)\`, \`bellman_optimality(P, R, v, gamma)\` (one application of $T$), and \`greedy(Q)\`, a deterministic policy taking the first maximising action.
3. \`value_iteration(P, R, gamma, tol=1e-10, max_iter=100000)\`: iterate from zero until successive values differ by less than \`tol\` in the max norm. Return \`(v, greedy_policy, iterations)\`.
4. \`policy_iteration(P, R, gamma)\`: start from the uniform policy; evaluate exactly, improve greedily, and stop when improvement no longer increases any action value. Return \`(pi, v, iterations)\`.
5. \`gridworld(rows, cols, goal, pits=(), step_reward=-1.0, goal_reward=0.0, pit_reward=-10.0, slip=0.0)\`: states numbered row by row; actions up, right, down, left; moving off the grid leaves you in place; the goal and pits are absorbing with zero reward. With probability \`slip\`, the move turns 90° left or right (half each). The reward for a transition is \`goal_reward\` or \`pit_reward\` when it enters the goal or a pit, and \`step_reward\` otherwise; \`R\` holds its expectation.''',"rl1_sol.py","rl1_test.py")+r'''},''')
mods.append(r'''{id:"rl2",title:"Learning from experience: Monte Carlo, temporal differences, SARSA and Q-learning",
brief:md`x`,
'''+reads(
rd(240,"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., chapters 5, 6 and 7",SB,True),
rd(45,"Sutton, Learning to Predict by the Methods of Temporal Differences (1988)","https://doi.org/10.1007/BF00115009",True),
rd(30,"Watkins and Dayan, Q-learning (1992)","https://doi.org/10.1007/BF00992698",False),
rd(90,"Silver, UCL Course on Reinforcement Learning, lectures 4 and 5","https://www.davidsilver.uk/teaching/",False))+r'''ex:[
{t:"num",q:md`TD(0) with $V(s) = 0.5$, reward 1, $V(s') = 0.8$, $\gamma = 0.9$ and $\alpha = 0.1$. What is the updated $V(s)$?`,a:0.622,tol:1e-9,why:md`$\delta = 1 + 0.9\times0.8 - 0.5 = 1.22$, so $V(s) = 0.5 + 0.122$.`},
{t:"num",q:md`Q-learning with $Q(s, a) = 2$, reward $-1$, $\max_{a'}Q(s', a') = 4$, $\gamma = 0.5$ and $\alpha = 0.5$. What is the updated $Q(s, a)$?`,a:1.5,tol:1e-9,why:md`Target $-1 + 0.5\times4 = 1$; $Q = 2 + 0.5(1 - 2) = 1.5$.`},
{t:"num",q:md`In the five-state random walk (states A–E, start at C, reward 1 only for exiting right), what is the true value of state D? (4 decimal places)`,a:0.666667,tol:2e-4,why:md`The values are $1/6, 2/6, \ldots, 5/6$: the probability of exiting right, by the gambler's-ruin argument.`},
{t:"mc",q:md`What makes Q-learning off-policy?`,o:[md`Its target uses $\max_{a'}Q(s', a')$, the greedy policy's value, regardless of which action the behaviour policy will actually take`,"It uses a replay buffer","It does not use a policy at all","It updates only at the end of the episode"],a:0,why:md`SARSA's target uses the action actually taken next, so it learns the value of the exploring policy itself. The cliff-walking lab shows the practical difference.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Monte Carlo targets are unbiased estimates of the value but have high variance","TD targets bootstrap from current estimates, which introduces bias but lowers variance","TD learning can update before the episode ends","Monte Carlo methods work in continuing tasks with no episodes","With an epsilon-greedy behaviour policy, SARSA converges to the value of the epsilon-greedy policy, not the optimal one"],a:[0,1,2,4],why:md`Monte Carlo needs complete returns, so it requires episodes that terminate.`},
{t:"proof",q:md`Fix $V$ and let $\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$, with $V$ of the terminal state equal to 0. Prove that for an episode ending at time $T$, the Monte Carlo error is a discounted sum of TD errors: $G_t - V(S_t) = \sum_{k=t}^{T-1}\gamma^{k-t}\delta_k$.`,sol:md`Since $G_t = R_{t+1} + \gamma G_{t+1}$,
$$G_t - V(S_t) = R_{t+1} + \gamma V(S_{t+1}) - V(S_t) + \gamma(G_{t+1} - V(S_{t+1})) = \delta_t + \gamma(G_{t+1} - V(S_{t+1})).$$
Unrolling to $T$, where $G_T = 0 = V(S_T)$, gives $G_t - V(S_t) = \delta_t + \gamma\delta_{t+1} + \cdots + \gamma^{T-1-t}\delta_{T-1}$. ∎

This identity is the bridge between the two methods. Weighting the TD errors by $(\gamma\lambda)^{k-t}$ instead interpolates between TD(0) ($\lambda = 0$) and Monte Carlo ($\lambda = 1$): TD($\lambda$), and the generalised advantage estimator of module 5.`}
],
'''+lab("Lab: Monte Carlo, TD(0), SARSA and Q-learning on the cliff",r'''1. \`mc_prediction(episodes, n_states, gamma)\`: first-visit Monte Carlo; each episode is a list of \`(state, reward)\` pairs, the reward being the one received after leaving that state. Unvisited states get 0.
2. \`td0_prediction(episodes, n_states, alpha, gamma)\`: each episode is a list of \`(s, r, s_next, done)\` transitions; process them in order, bootstrapping from 0 when \`done\`.
3. \`eps_greedy(Q, s, eps, rng)\`: with probability \`eps\` (test with \`rng.random()\`) a uniform action from \`rng.integers\`; otherwise a greedy action, breaking ties uniformly with \`rng.choice\`.
4. \`sarsa(step, start, nS, nA, episodes, alpha, gamma, eps, rng, max_steps=1000)\` and \`q_learning(...)\` with the same signature. \`step(s, a)\` returns \`(s_next, reward, done)\`. Return \`(Q, returns)\`, with the undiscounted return of each training episode.
5. \`greedy_rollout(step, start, Q, max_steps=200)\`: follow the greedy policy and return \`(return, path)\`.''',"rl2_sol.py","rl2_test.py")+r'''},''')
mods.append(r'''{id:"rl3",title:"Exploration: bandits, optimism and posterior sampling",
brief:md`x`,
'''+reads(
rd(60,"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., chapter 2",SB,True),
rd(180,"Lattimore and Szepesvári, Bandit Algorithms (2020), chapters 1, 7, 8 and 36","https://tor-lattimore.com/downloads/book/book.pdf",True),
rd(40,"Auer, Cesa-Bianchi and Fischer, Finite-time Analysis of the Multiarmed Bandit Problem (2002)","https://doi.org/10.1023/A:1013689704352",True),
rd(60,"Russo, Van Roy, Kazerouni, Osband and Wen, A Tutorial on Thompson Sampling (2018)",AX+"1707.02038",False),
rd(40,"Bellemare et al., Unifying Count-Based Exploration and Intrinsic Motivation (2016)",AX+"1606.01868",False))+r'''ex:[
{t:"num",q:md`An arm has empirical mean 0.4 after 10 pulls at round $t = 100$. What is its UCB1 index $\bar x + \sqrt{2\ln t/n}$? (4 decimal places)`,a:1.359705,tol:2e-4,why:md`$0.4 + \sqrt{2\ln100/10} = 0.4 + \sqrt{0.921}\approx1.3597$. The bonus shrinks as the arm is pulled and grows slowly with time.`},
{t:"num",q:md`Thompson sampling starts with a Beta(1, 1) prior on a Bernoulli arm and observes 7 successes and 3 failures. What is the posterior mean? (4 decimal places)`,a:0.666667,tol:2e-4,why:md`The posterior is Beta(8, 4), with mean $8/12$.`},
{t:"num",q:md`Epsilon-greedy with $\varepsilon = 0.1$ on four arms with gaps $(0.3, 0.1, 0.05, 0)$ explores uniformly 10% of the time. Even after it has identified the best arm, what regret does it accumulate over 10,000 further rounds, in expectation?`,a:112.5,tol:1e-6,why:md`$10{,}000\times0.1\times\frac{0.3 + 0.1 + 0.05 + 0}{4} = 112.5$. Fixed exploration costs regret linear in time, which is why optimism and posterior sampling, with logarithmic regret, are preferred.`},
{t:"mc",q:md`What does the Lai–Robbins lower bound say?`,o:["Any consistent algorithm must suffer regret growing at least logarithmically in the number of rounds, with a constant set by the KL divergences between arms","Regret can be made constant with enough exploration","Thompson sampling is optimal for every prior","Regret must grow linearly in the worst case"],a:0,why:md`UCB-style algorithms and Thompson sampling match this rate up to constants (exactly, for KL-UCB and Thompson sampling on Bernoulli arms).`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["UCB is an instance of optimism in the face of uncertainty","Thompson sampling chooses each arm with the posterior probability that it is the best","Greedy selection with no exploration can lock onto a suboptimal arm forever","Bandits are reinforcement learning problems with a single state","Count-based bonuses cannot be used in large state spaces"],a:[0,1,2,3],why:md`Pseudo-counts from density models (Bellemare et al.) and random network distillation extend count bonuses to images and other large spaces.`},
{t:"proof",q:md`Rewards lie in $[0, 1]$. After $n$ pulls of an arm with mean $\mu$ and empirical mean $\hat\mu$, use Hoeffding's inequality $P(\mu - \hat\mu\ge\varepsilon)\le e^{-2n\varepsilon^2}$ to show that $P\big(\mu > \hat\mu + \sqrt{2\ln t/n}\big)\le t^{-4}$.`,sol:md`Set $\varepsilon = \sqrt{2\ln t/n}$. Then $2n\varepsilon^2 = 4\ln t$, so
$$P\big(\mu - \hat\mu\ge\sqrt{2\ln t/n}\big)\le e^{-4\ln t} = t^{-4}.$$
So the UCB index underestimates the true mean only with tiny probability, and a union bound over arms and pull counts keeps the total failure probability summable over time. This is the core of Auer et al.'s proof that UCB1's expected regret is $O\big(\sum_{a:\Delta_a>0}\ln T/\Delta_a\big)$: an arm with gap $\Delta_a$ is pulled only until its bonus drops below about $\Delta_a$, which takes $O(\ln T/\Delta_a^2)$ pulls. ∎`}
],
'''+lab("Lab: epsilon-greedy, UCB1 and Thompson sampling",r'''Arms are Bernoulli with means \`means\`; \`pull(means, a, rng)\` returns 1.0 if \`rng.random() < means[a]\` and 0.0 otherwise. Each algorithm runs for \`T\` rounds and returns the array of arms pulled.

1. \`eps_greedy_bandit(means, T, eps, rng)\`: in round \`t\`, first draw \`rng.random()\`; then pull arm \`t\` for the first \`K\` rounds, explore uniformly (\`rng.integers(K)\`) when the draw is below \`eps\`, and otherwise pull the arm with the best empirical mean (first on ties).
2. \`ucb_index(sums, counts, t, c=2.0)\` $= \bar x + \sqrt{c\ln t/n}$ and \`ucb1(means, T, rng)\`: pull each arm once, then the arm with the largest index at round $t + 1$ (counting rounds from 1).
3. \`thompson(means, T, rng)\`: Beta(1, 1) priors; each round, sample every arm's mean with \`rng.beta(alpha, beta)\` and pull the largest.
4. \`regret(means, pulls)\`: the cumulative expected regret after each round.''',"rl3_sol.py","rl3_test.py")+r'''},''')
mods.append(r'''{id:"rl4",title:"Function approximation and deep Q-learning",
brief:md`x`,
'''+reads(
rd(180,"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., chapters 9 and 11",SB,True),
rd(40,"Mnih et al., Human-level control through deep reinforcement learning (2015)","https://doi.org/10.1038/nature14236",True),
rd(30,"van Hasselt, Guez and Silver, Deep Reinforcement Learning with Double Q-learning (2016)",AX+"1509.06461",True),
rd(60,"Tsitsiklis and Van Roy, An Analysis of Temporal-Difference Learning with Function Approximation (1997)","https://doi.org/10.1109/9.580874",False),
rd(30,"Hessel et al., Rainbow: Combining Improvements in Deep Reinforcement Learning (2018)",AX+"1710.02298",False),
rd(90,"Levine, Berkeley CS285 Deep Reinforcement Learning, lectures on value-based methods","https://rail.eecs.berkeley.edu/deeprlcourse/",False))+r'''ex:[
{t:"num",q:md`Ten actions each have true value $-0.1$, and each estimate has independent $\mathcal N(0, 1)$ noise. What is the expected value of the largest estimate? (2 decimal places)`,a:1.44,tol:0.01,why:md`The expected maximum of 10 standard normals is about 1.539, so $-0.1 + 1.539\approx1.44$: a large overestimate of a true maximum of $-0.1$. Q-learning's max operator builds this bias into its targets.`},
{t:"num",q:md`A target network is updated softly, $\bar\theta\leftarrow0.995\bar\theta + 0.005\theta$. After 1,000 updates, what weight does the initial $\bar\theta$ still carry? (4 significant figures)`,a:0.006654,tol:2e-5,why:md`$0.995^{1000}\approx0.00665$. The target lags the online network by roughly $1/\tau = 200$ steps.`},
{t:"num",q:md`Baird's counterexample has 7 states. How many weights does its linear value function have?`,a:8,tol:0,why:md`Eight, more than the number of states, so the true values are exactly representable; the divergence is not caused by a lack of capacity.`},
{t:"mc",q:md`Which three ingredients make up Sutton and Barto's deadly triad?`,o:["Function approximation, bootstrapping and off-policy training","Exploration, discounting and large action spaces","Neural networks, replay buffers and target networks","Stochastic rewards, partial observability and long horizons"],a:0,why:md`Any two are safe; all three together can diverge, as Baird's counterexample shows. DQN's replay buffer and target network are engineering responses to living with all three.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["On-policy linear TD(0) converges to a fixed point whose error is within a factor 1/(1 − γ) of the best linear approximation","Experience replay breaks the correlation between consecutive samples","Double Q-learning uses one estimator to select the maximising action and another to evaluate it","DQN learned to play Atari games from raw pixels using a single architecture and hyperparameter set","Semi-gradient TD is true gradient descent on the mean squared value error"],a:[0,1,2,3],why:md`Semi-gradient methods ignore the dependence of the target on the weights, so they are not gradient descent on any objective, which is one reason they can diverge.`},
{t:"proof",q:md`Let $\hat Q_1, \ldots, \hat Q_n$ be unbiased estimates of values $q_1, \ldots, q_n$. Prove that $\mathbb E[\max_i\hat Q_i]\ge\max_iq_i$. Then let $\hat Q'$ be a second, independent set of unbiased estimates, and $I = \arg\max_i\hat Q_i$. Prove that $\mathbb E[\hat Q'_I]\le\max_iq_i$.`,sol:md`The maximum is convex, so by Jensen's inequality $\mathbb E[\max_i\hat Q_i]\ge\max_i\mathbb E[\hat Q_i] = \max_iq_i$. (Directly: for each $j$, $\max_i\hat Q_i\ge\hat Q_j$, so $\mathbb E\max_i\hat Q_i\ge q_j$ for every $j$.)

For the double estimator, $I$ depends only on $\hat Q$, which is independent of $\hat Q'$, so
$$\mathbb E[\hat Q'_I] = \mathbb E\big[\mathbb E[\hat Q'_I\mid I]\big] = \mathbb E[q_I]\le\max_iq_i.$$
So the single estimator is biased upward and the double estimator is biased (weakly) downward. This is van Hasselt's double Q-learning. ∎`}
],
'''+lab("Lab: maximisation bias, the deadly triad and the TD fixed point",r'''1. \`eps_greedy(q, eps, rng)\` for a vector of action values, as in module 2.
2. \`maximization_bias_run(episodes, rng, double, n_b=10, alpha=0.1, eps=0.1)\`: Sutton and Barto's example 6.7. From state A, action 1 (right) ends the episode with reward 0; action 0 (left) moves to B with reward 0. From B, any of \`n_b\` actions ends the episode with reward drawn from \`rng.normal(-0.1, 1.0)\`. Run Q-learning (\`double=False\`) or double Q-learning (\`double=True\`, picking which table to update with \`rng.integers(2)\` and acting on the sum of the tables), with $\gamma = 1$. Return a 0/1 array: whether left was chosen at A in each episode. Follow the reference solution's order of random draws if you want to match it exactly; the tests only check averages.
3. \`baird_features()\`: the $7\times8$ feature matrix (states 1–6: $2e_i + e_8$; state 7: $e_7 + 2e_8$), and \`baird_expected_td(w, alpha, gamma)\`: one expected semi-gradient TD update in which every state is weighted equally and the target policy always moves to state 7 with reward 0.
4. \`td_fixed_point(Phi, P, r, d, gamma)\`: solve $\Phi^\top D(I - \gamma P)\Phi w = \Phi^\top Dr$, and \`expected_linear_td(Phi, P, r, d, gamma, alpha, iters)\`: iterate the expected on-policy TD update from $w = 0$.''',"rl4_sol.py","rl4_test.py")+r'''},''')
mods.append(r'''{id:"rl5",title:"Policy gradients and actor–critic methods",
brief:md`x`,
'''+reads(
rd(120,"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., chapter 13",SB,True),
rd(40,"Sutton, McAllester, Singh and Mansour, Policy Gradient Methods for Reinforcement Learning with Function Approximation (2000)","https://papers.nips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html",True),
rd(45,"Schulman, Moritz, Levine, Jordan and Abbeel, High-Dimensional Continuous Control Using Generalized Advantage Estimation (2016)",AX+"1506.02438",True),
rd(45,"Williams, Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning (1992)","https://doi.org/10.1007/BF00992696",False),
rd(40,"Mnih et al., Asynchronous Methods for Deep Reinforcement Learning (2016)",AX+"1602.01783",False),
rd(60,"Achiam, Spinning Up in Deep RL: Part 3, Intro to Policy Optimization","https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html",False))+r'''ex:[
{t:"num",q:md`What is the one-step TD error with reward 1, $\gamma = 0.99$, $V(s') = 2$ and $V(s) = 2.5$?`,a:0.48,tol:1e-9,why:md`$1 + 1.98 - 2.5 = 0.48$, which is GAE's advantage estimate when $\lambda = 0$.`},
{t:"num",q:md`What is the discounted return from the first step of the reward sequence $(0, 0, 1)$ with $\gamma = 0.9$?`,a:0.81,tol:1e-9,why:md`$0.9^2\times1$.`},
{t:"num",q:md`A softmax policy over two arms has $\pi = (0.5, 0.5)$ and rewards $(1, 3)$. What is $\partial J/\partial\theta_2$, where $J = \sum_a\pi_ar_a$?`,a:0.5,tol:1e-9,why:md`$\pi_2(r_2 - J) = 0.5(3 - 2)$. The gradient raises the logit of every action that beats the average.`},
{t:"mc",q:md`Why does subtracting a baseline $b(s)$ from the return leave the policy gradient unbiased?`,o:[md`$\mathbb E_{a\sim\pi}[\nabla\log\pi(a\mid s)] = 0$, so $\mathbb E[b(s)\nabla\log\pi(a\mid s)] = 0$ for any $b$ that does not depend on $a$`,"Because the baseline is learned","Because the return is unbiased","It does introduce bias, but a small one"],a:0,why:md`The proof below is one line. A baseline that depends on the action would bias the gradient, which is why advantage estimates use state values.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Policy gradient methods can handle continuous action spaces naturally","REINFORCE needs complete episode returns","Actor–critic methods use a learned value function to reduce the variance of the policy gradient","GAE with λ = 1 has the lowest variance","Policy gradients are on-policy: samples must come from the current policy, or be reweighted"],a:[0,1,2,4],why:md`$\lambda = 1$ gives Monte Carlo returns minus a baseline: unbiased but the highest variance. Lower $\lambda$ trades bias for variance.`},
{t:"proof",q:md`Prove that $\mathbb E_{a\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(a)] = 0$ for a distribution over a finite set, and use it to show that $\mathbb E[(G - b)\nabla\log\pi_\theta(a)] = \mathbb E[G\nabla\log\pi_\theta(a)]$ for any constant $b$.`,sol:md`$$\mathbb E_{a\sim\pi_\theta}[\nabla\log\pi_\theta(a)] = \sum_a\pi_\theta(a)\frac{\nabla\pi_\theta(a)}{\pi_\theta(a)} = \nabla\sum_a\pi_\theta(a) = \nabla1 = 0.$$
Then $\mathbb E[(G - b)\nabla\log\pi] = \mathbb E[G\nabla\log\pi] - b\,\mathbb E[\nabla\log\pi] = \mathbb E[G\nabla\log\pi]$. The same argument conditions on the state, so $b$ may depend on $s$. The variance, however, does depend on $b$: a baseline near $\mathbb E[G]$ removes the large common offset, as the lab shows. ∎`}
],
'''+lab("Lab: the policy gradient theorem, GAE and baselines",r'''1. \`softmax_policy(theta)\` row by row for an \`(S, A)\` table of logits.
2. \`exact_return(P, R, mu0, gamma, theta)\`: $J = \mu_0^\top v_\pi$ for the softmax policy.
3. \`policy_gradient(P, R, mu0, gamma, theta)\`: the exact gradient by the policy gradient theorem for a tabular softmax policy, $\partial J/\partial\theta_{s,a} = d_\pi(s)\,\pi(a\mid s)\,A_\pi(s, a)$, with the discounted state-visitation weights $d_\pi = (I - \gamma P_\pi^\top)^{-1}\mu_0$.
4. \`discounted_returns(rewards, gamma)\`.
5. \`gae(rewards, values, last_value, gamma, lam)\`: generalised advantage estimates for one trajectory, bootstrapping from \`last_value\` after the final step.
6. \`reinforce_bandit_grads(theta, means, n, rng, baseline=0.0)\`: draw \`n\` actions with \`rng.choice\` from the softmax policy, rewards \`means[a] + rng.standard_normal(n)\`, and return the \`(n, K)\` per-sample REINFORCE gradients $(r - b)\nabla_\theta\log\pi(a)$.''',"rl5_sol.py","rl5_test.py")+r'''},''')
mods.append(r'''{id:"rl6",title:"Trust regions, natural gradients and PPO",
brief:md`x`,
'''+reads(
rd(40,"Schulman et al., Trust Region Policy Optimization (2015)",AX+"1502.05477",True),
rd(30,"Schulman, Wolski, Dhariwal, Radford and Klimov, Proximal Policy Optimization Algorithms (2017)",AX+"1707.06347",True),
rd(45,"Huang et al., The 37 Implementation Details of Proximal Policy Optimization (2022)","https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/",True),
rd(30,"Kakade, A Natural Policy Gradient (2001)","https://papers.nips.cc/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html",False),
rd(45,"Kakade and Langford, Approximately Optimal Approximate Reinforcement Learning (2002)","https://dl.acm.org/doi/10.5555/645531.656005",False),
rd(15,"Schulman, Approximating KL Divergence (2020)","http://joschu.net/blog/kl-approx.html",False),
rd(40,"Engstrom et al., Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO (2020)",AX+"2005.12729",False))+r'''ex:[
{t:"num",q:md`For one sample, the probability ratio is 1.5 and the advantage is 2. What is PPO's clipped objective with $\varepsilon = 0.2$?`,a:2.4,tol:1e-9,why:md`$\min(1.5\times2, 1.2\times2) = 2.4$. The objective stops rewarding increases of the ratio beyond 1.2.`},
{t:"num",q:md`The ratio is 0.5 and the advantage is $-1$. What is the clipped objective with $\varepsilon = 0.2$?`,a:-0.8,tol:1e-9,why:md`$\min(-0.5, 0.8\times(-1)) = -0.8$: the pessimistic branch is the clipped one, so the policy gets no reward for pushing the ratio below 0.8.`},
{t:"num",q:md`Schulman's $k_3$ estimator of $\operatorname{KL}(q\,\|\,p)$ is $(r - 1) - \log r$ with $r = p(x)/q(x)$, $x\sim q$. What is its value for a sample with $r = 2$? (4 decimal places)`,a:0.306853,tol:2e-4,why:md`$1 - \ln2\approx0.3069$. It is never negative, unlike $-\log r$, and unbiased because $\mathbb E_q[r] = 1$.`},
{t:"mc",q:md`What problem do trust regions and PPO's clipping address?`,o:["A policy-gradient step that is too large changes the state distribution so much that the surrogate objective, estimated from old samples, no longer predicts performance, and performance can collapse","Policy gradients are biased","Value functions overestimate","Exploration is insufficient"],a:0,why:md`The surrogate is accurate only near the data-collecting policy; Kakade and Langford's and Schulman et al.'s bounds quantify how fast it degrades with KL divergence.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The natural gradient is invariant to how the policy is parameterised","TRPO enforces a KL constraint with conjugate gradients and a line search","PPO reuses each batch of samples for several epochs of minibatch updates","PPO's clipping guarantees the KL divergence stays below a bound","Implementation details such as advantage normalisation and learning-rate annealing substantially affect PPO's results"],a:[0,1,2,4],why:md`Clipping removes the incentive to move far but does not bound the KL; in practice many implementations also monitor KL and stop early.`},
{t:"proof",q:md`Prove the performance difference lemma: for policies $\pi, \pi'$ with discounted visitation $d_{\pi'}(s) = (1 - \gamma)\sum_t\gamma^tP(s_t = s\mid\pi')$, $J(\pi') - J(\pi) = \frac1{1 - \gamma}\mathbb E_{s\sim d_{\pi'}}\mathbb E_{a\sim\pi'}[A_\pi(s, a)]$.`,sol:md`Run $\pi'$ and write $A_\pi(s_t, a_t) = \mathbb E[r_t + \gamma V_\pi(s_{t+1}) - V_\pi(s_t)\mid s_t, a_t]$. Summing with discounts along a trajectory of $\pi'$, the value terms telescope:
$$\mathbb E_{\pi'}\Big[\sum_t\gamma^tA_\pi(s_t, a_t)\Big] = \mathbb E_{\pi'}\Big[\sum_t\gamma^tr_t\Big] - \mathbb E[V_\pi(s_0)] = J(\pi') - J(\pi).$$
Rewriting the left side as an expectation over the discounted visitation of $\pi'$ gives the factor $\frac1{1 - \gamma}$. ∎

The difficulty is that the expectation is over $d_{\pi'}$, the *new* policy's states, which we have no samples from. Replacing it with $d_\pi$ gives the surrogate objective that TRPO and PPO optimise, and it is accurate only while $\pi'$ stays close to $\pi$: hence the trust region.`}
],
'''+lab("Lab: PPO's clipped objective, KL estimators and the natural gradient",r'''1. \`ppo_clip_objective(logp_new, logp_old, adv, eps=0.2)\`: the mean clipped surrogate.
2. \`ppo_clip_grad(logp_new, logp_old, adv, eps=0.2)\`: its gradient with respect to each \`logp_new\` (an array). A sample contributes $r\hat A/N$ when the unclipped term is the minimum or the ratio lies inside the clip range, and 0 otherwise.
3. \`kl_estimators(logp, logq)\`: for samples $x\sim q$, return the arrays $(k_1, k_2, k_3) = (-\log r,\ \tfrac12(\log r)^2,\ (r - 1) - \log r)$ with $r = p(x)/q(x)$.
4. \`kl_categorical(p, q)\`, \`softmax(z)\`, \`fisher_softmax(pi)\` $= \operatorname{diag}(\pi) - \pi\pi^\top$, and \`natural_gradient(pi, grad)\` using the pseudo-inverse.
5. \`backtracking_step(f, kl, x, direction, max_kl, shrink=0.5, max_iter=20)\`: try steps $1, \tfrac12, \tfrac14, \ldots$ along \`direction\`, returning \`(new_x, step)\` for the first that improves \`f\` and keeps \`kl(x, new_x)\` within \`max_kl\`, or \`(x, 0.0)\` if none does.''',"rl6_sol.py","rl6_test.py")+r'''},''')
mods.append(r'''{id:"rl7",title:"Planning and models: Dyna, Monte Carlo tree search and AlphaZero",
brief:md`x`,
'''+reads(
rd(120,"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., chapter 8",SB,True),
rd(40,"Silver et al., Mastering the game of Go without human knowledge (AlphaGo Zero, 2017)","https://doi.org/10.1038/nature24270",True),
rd(40,"Schrittwieser et al., Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model (MuZero, 2020)",AX+"1911.08265",True),
rd(30,"Kocsis and Szepesvári, Bandit Based Monte-Carlo Planning (2006)","https://doi.org/10.1007/11871842_29",False),
rd(30,"Silver et al., Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm (AlphaZero, 2017)",AX+"1712.01815",False),
rd(60,"Levine, Kumar, Tucker and Fu, Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems (2020)",AX+"2005.01643",False),
rd(40,"Agarwal et al., Deep Reinforcement Learning at the Edge of the Statistical Precipice (2021)",AX+"2108.13264",False))+r'''ex:[
{t:"num",q:md`A PUCT node has $Q = 0.5$, prior $P = 0.2$, visit count $N = 3$, and its parent has 16 visits. With $c = 1.5$, what is its score $Q + cP\sqrt{N_{\text{parent}}}/(1 + N)$?`,a:0.8,tol:1e-9,why:md`$0.5 + 1.5\times0.2\times4/4 = 0.8$.`},
{t:"num",q:md`In Nim where each player removes 1 to 3 stones and taking the last stone wins, how many stones should you take from a pile of 10?`,a:2,tol:0,why:md`Leave a multiple of 4. The exercise proof shows why those positions lose for the player to move.`},
{t:"num",q:md`Dyna-Q performs 50 planning updates per real step. How many Q-value updates does it make over 1,000 real steps?`,a:51000,tol:0,why:md`$1000\times(1 + 50)$. Planning converts computation into sample efficiency.`},
{t:"mc",q:md`What replaced random rollouts in AlphaGo Zero's tree search?`,o:["A learned value network evaluating leaf positions, together with a policy network providing priors for selection","Hand-crafted evaluation functions","Deeper rollouts","Alpha–beta pruning"],a:0,why:md`Search improves the policy (the visit counts are a better policy than the network's prior), and the network is trained toward the search's output and the game result: a policy iteration loop.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["MuZero plans with a learned model that predicts rewards, values and policies, not observations","Errors in a learned model compound over long planning horizons","Offline RL is hard because a learned Q-function can overestimate actions the dataset never tried","UCT applies a bandit algorithm at each node of the search tree","Model-based methods always outperform model-free methods asymptotically"],a:[0,1,2,3],why:md`Model errors can cap asymptotic performance; model-based methods typically win on sample efficiency, not necessarily on final performance.`},
{t:"proof",q:md`In Nim with one pile where a move removes 1, 2 or 3 stones and taking the last stone wins, prove that the player to move loses (against perfect play) exactly when the pile is a multiple of 4.`,sol:md`Induction on the pile size $n$. For $n = 0$ the player to move has already lost (the opponent took the last stone), and 0 is a multiple of 4.

Suppose the claim holds for all piles smaller than $n$. If $n$ is a multiple of 4, every move leaves $n - k$ with $k\in\{1, 2, 3\}$, which is not a multiple of 4, so by induction the opponent wins from there. If $n$ is not a multiple of 4, taking $k = n\bmod4\in\{1, 2, 3\}$ leaves a multiple of 4, a losing position for the opponent. ∎

This is backward induction, dynamic programming on a game tree. MCTS discovers the same answer by sampling, without being told the structure, which is what the lab checks.`}
],
'''+lab("Lab: Dyna-Q and Monte Carlo tree search",r'''1. \`eps_greedy(q, eps, rng)\` as before.
2. \`dyna_q(step, start, nS, nA, episodes, n_plan, alpha, gamma, eps, rng, max_steps=5000)\`: after each real Q-learning update, record the transition in a deterministic model (a dictionary from \`(s, a)\` to \`(s_next, r, done)\`), then perform \`n_plan\` Q-learning updates on previously seen pairs chosen uniformly with \`rng.integers\`. Return \`(Q, episode_lengths)\`.
3. \`puct_score(Q, N, P, N_parent, c=1.5)\`.
4. \`nim_moves(pile)\` and \`mcts_nim(pile, n_sims, rng, c=1.4)\`: UCT for one-pile Nim (take 1–3, taking the last stone wins). Store visit counts and win totals per pile size from the mover's perspective; try untried moves first, then select by UCB1; expand one new node per simulation and evaluate it with a uniformly random rollout. Return the most-visited move at the root.''',"rl7_sol.py","rl7_test.py")+r'''},''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`A state gives reward 1 and then, with probability 0.8, returns to itself; otherwise the episode ends. With $\gamma = 0.9$, what is its value? (4 decimal places)`,a:3.571429,tol:2e-4,why:md`$v = 1 + 0.9\times0.8v$, so $v = 1/0.28\approx3.5714$.`},
{t:"num",q:md`SARSA with $Q(s, a) = 1$, reward 0, $Q(s', a') = 2$ for the next action actually chosen, $\gamma = 0.9$ and $\alpha = 0.5$. What is the new $Q(s, a)$?`,a:1.4,tol:1e-9,why:md`Target $1.8$; $1 + 0.5\times0.8 = 1.4$.`},
{t:"num",q:md`A softmax policy over three actions is uniform, and the rewards are $(0, 0, 3)$. What is $\partial J/\partial\theta_3$? (4 decimal places)`,a:0.666667,tol:2e-4,why:md`$\pi_3(r_3 - J) = \tfrac13(3 - 1)$.`},
{t:"num",q:md`PPO with $\varepsilon = 0.2$: ratio 1.3, advantage $-1$. What is the clipped objective for this sample?`,a:-1.3,tol:1e-9,why:md`$\min(-1.3, -1.2) = -1.3$: when the advantage is negative and the ratio has grown, the unclipped, more pessimistic term applies, so the gradient still pushes the ratio down.`},
{t:"num",q:md`How many stones should the first player take from a Nim pile of 7 (take 1–3, last stone wins)?`,a:3,tol:0,why:md`Leave 4.`},
{t:"mc",q:md`Which algorithm learns the value of the policy it is executing, including its exploration?`,o:["SARSA","Q-learning","Double Q-learning","DQN"],a:0,why:md`The other three bootstrap from greedy actions, so they are off-policy.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The Bellman optimality operator is a γ-contraction in the max norm","Q-learning's max creates an upward bias when values are estimated with noise","A baseline that depends on the action keeps the policy gradient unbiased","UCB1's regret grows logarithmically with time","Function approximation, bootstrapping and off-policy learning together can cause divergence"],a:[0,1,3,4],why:md`Only baselines independent of the action leave the gradient unbiased.`},
{t:"proof",q:md`Prove the policy improvement theorem: if $\pi'$ is greedy with respect to $q_\pi$, then $v_{\pi'}(s)\ge v_\pi(s)$ for every state.`,sol:md`Greediness gives $q_\pi(s, \pi'(s))\ge\sum_a\pi(a\mid s)q_\pi(s, a) = v_\pi(s)$ for every $s$. Then
$$v_\pi(s)\le q_\pi(s, \pi'(s)) = \mathbb E[R_{t+1} + \gamma v_\pi(S_{t+1})\mid S_t = s, A_t = \pi'(s)]\le\mathbb E_{\pi'}[R_{t+1} + \gamma q_\pi(S_{t+1}, \pi'(S_{t+1}))\mid S_t = s],$$
and repeating the substitution $k$ times gives $v_\pi(s)\le\mathbb E_{\pi'}\big[\sum_{i=0}^{k-1}\gamma^iR_{t+i+1} + \gamma^kv_\pi(S_{t+k})\big]$. Letting $k\to\infty$ (values are bounded and $\gamma < 1$) gives $v_\pi(s)\le v_{\pi'}(s)$. ∎`}
]},'''
project=r'''project:{hours:26,title:"From tabular agents to deep RL, reported honestly",
brief:md`Implement, train and evaluate reinforcement learning agents of increasing power, using Gymnasium environments.

**Requirements**

1. **Tabular baseline.** Q-learning and SARSA on FrozenLake (slippery), with value iteration on the known model as ground truth; compare learned and optimal values.
2. **DQN.** Your own implementation with experience replay, a target network and double Q-learning, on CartPole and then LunarLander. Ablate the target network and double Q.
3. **PPO.** Your own implementation with GAE, clipping, value loss, entropy bonus and advantage normalisation, on LunarLander and one continuous-control task (for example HalfCheetah or a Pendulum variant). Follow the "37 implementation details" checklist and say which ones mattered.
4. **Search.** AlphaZero-style MCTS with a small policy–value network for Connect Four (or another small board game), trained by self-play; measure its win rate against your plain MCTS and against random play.
5. **Reporting.** At least five seeds per configuration; report interquartile means with bootstrap confidence intervals and performance profiles (Agarwal et al., 2021), not single best runs.

**Write-up (five pages):** the algorithms, learning curves with uncertainty, the ablations, the self-play results, and what failed along the way.`,
rubric:["Tabular methods validated against dynamic programming","Working DQN with replay, target network and double Q, with ablations","Working PPO with GAE on discrete and continuous tasks","Self-play MCTS agent beating plain MCTS","Multi-seed results with proper uncertainty reporting","Honest write-up, including failures"]}
});'''
head=r'''DE.course({
id:"rl",code:"DE 501",zone:5,order:1,title:"Reinforcement Learning",
tagline:"Markov decision processes and dynamic programming, temporal-difference learning, exploration, deep Q-learning, policy gradients and PPO, and planning with search, from first principles to AlphaZero.",
modeled:[["Berkeley CS285 Deep Reinforcement Learning","https://rail.eecs.berkeley.edu/deeprlcourse/"],["Stanford CS234 Reinforcement Learning","https://web.stanford.edu/class/cs234/"],["UCL / DeepMind Reinforcement Learning (David Silver)","https://www.davidsilver.uk/teaching/"]],
texts:[["Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed. (free)","http://incompleteideas.net/book/the-book-2nd.html"],["Lattimore and Szepesvári, Bandit Algorithms (free)","https://tor-lattimore.com/downloads/book/book.pdf"],["Szepesvári, Algorithms for Reinforcement Learning (free)","https://sites.ualberta.ca/~szepesva/rlbook.html"]],
prereq:["dl"],
intro:md`Supervised learning is told the right answer. Reinforcement learning is told only how well it did, often long after the decision that mattered, and must explore to find out what it does not know. This is the setting of games, robotics and control, and, since 2022, of the post-training that turns a pre-trained language model into an assistant or a reasoning model (DE 502).

The course follows Sutton and Barto with Berkeley's CS285 for the deep RL material. It moves from exact dynamic programming, through learning from sampled experience, exploration, and the instabilities of combining all this with function approximation, to the policy-gradient methods (PPO above all) and search algorithms (MCTS, AlphaZero) on which modern systems are built.

**Format.** Seven modules, each with a lab that reproduces a classic result exactly: the cliff-walking comparison of SARSA and Q-learning, maximisation bias, Baird's divergence, the policy gradient theorem against finite differences, and MCTS discovering the winning strategy in Nim.`,
modules:[
'''
assemble(head,mods,exam,project,'/home/user/deepend/content/5-1-rl.js')
