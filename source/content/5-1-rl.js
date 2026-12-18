DE.course({
id:"rl",code:"DE 501",zone:5,order:1,title:"Reinforcement Learning",
tagline:"Markov decision processes and dynamic programming, temporal-difference learning, exploration, deep Q-learning, policy gradients and PPO, and planning with search, from first principles to AlphaZero.",
modeled:[["Berkeley CS285 Deep Reinforcement Learning","https://rail.eecs.berkeley.edu/deeprlcourse/"],["Stanford CS234 Reinforcement Learning","https://web.stanford.edu/class/cs234/"],["UCL / DeepMind Reinforcement Learning (David Silver)","https://www.davidsilver.uk/teaching/"]],
texts:[["Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed. (free)","http://incompleteideas.net/book/the-book-2nd.html"],["Lattimore and Szepesvári, Bandit Algorithms (free)","https://tor-lattimore.com/downloads/book/book.pdf"],["Szepesvári, Algorithms for Reinforcement Learning (free)","https://sites.ualberta.ca/~szepesva/rlbook.html"]],
prereq:["dl"],
intro:md`Supervised learning is told the right answer. Reinforcement learning is told only how well it did, often long after the decision that mattered, and must explore to find out what it does not know. This is the setting of games, robotics and control, and, since 2022, of the post-training that turns a pre-trained language model into an assistant or a reasoning model (DE 502).

The course follows Sutton and Barto with Berkeley's CS285 for the deep RL material. It moves from exact dynamic programming, through learning from sampled experience, exploration, and the instabilities of combining all this with function approximation, to the policy-gradient methods (PPO above all) and search algorithms (MCTS, AlphaZero) on which modern systems are built.

**Format.** Seven modules, each with a lab that reproduces a classic result exactly: the cliff-walking comparison of SARSA and Q-learning, maximisation bias, Baird's divergence, the policy gradient theorem against finite differences, and MCTS discovering the winning strategy in Nim.`,
modules:[
{id:"rl1",title:"Markov decision processes and dynamic programming",
brief:md`
## Learning from consequences

Reinforcement learning studies an **agent** interacting with an **environment** over time. At each step it observes a state, takes an action, and receives a reward and a new state. Nobody tells it which action was right. It must discover, by trying, which behaviour leads to the most reward over the long run, and it must cope with **delayed credit**: a chess move's value may only become clear thirty moves later. This is the problem that animals solve, that control engineers have studied since the 1950s, and that produced the first superhuman game players and, more recently, the reasoning abilities of language models.

## Markov decision processes

The standard formalism is the **Markov decision process** (MDP): a set of states $\mathcal S$, actions $\mathcal A$, transition probabilities $P(s'\mid s, a)$, expected rewards $R(s, a)$, and a **discount factor** $\gamma\in[0, 1)$. The **Markov property** says the future depends on the past only through the current state, which is a modelling choice: if it fails, enlarge the state (for example, stack recent frames, as DQN did with Atari).

A **policy** $\pi(a\mid s)$ maps states to action probabilities. The **return** from time $t$ is the discounted sum of future rewards, $G_t = \sum_{k\ge0}\gamma^kR_{t+k+1}$. Discounting keeps infinite sums finite and expresses a preference for sooner rewards; $1/(1 - \gamma)$ is a rough effective horizon. The goal is a policy that maximises expected return.

## Value functions and the Bellman equations

The **state-value function** $v_\pi(s) = \mathbb E_\pi[G_t\mid S_t = s]$ and the **action-value function** $q_\pi(s, a) = \mathbb E_\pi[G_t\mid S_t = s, A_t = a]$ measure how good it is to be somewhere, or to do something there, when following $\pi$. Because the return is the first reward plus the discounted return from the next state, values satisfy a recursive consistency condition, the **Bellman expectation equation**:
$$v_\pi(s) = \sum_a\pi(a\mid s)\Big[R(s, a) + \gamma\sum_{s'}P(s'\mid s, a)v_\pi(s')\Big].$$
For a finite MDP this is a linear system, $v_\pi = r_\pi + \gamma P_\pi v_\pi$, solvable as $v_\pi = (I - \gamma P_\pi)^{-1}r_\pi$. The **optimal** value function satisfies the **Bellman optimality equation**, with a max in place of the average over the policy:
$$v^*(s) = \max_a\Big[R(s, a) + \gamma\sum_{s'}P(s'\mid s, a)v^*(s')\Big].$$
Once $v^*$ (or $q^*$) is known, acting greedily with respect to it is optimal. Every finite discounted MDP has a deterministic optimal policy.

:::check Why does the optimality equation not have a closed-form solution like the expectation equation?
The max makes it nonlinear. It is solved iteratively, by value iteration or policy iteration, or as a linear programme.
:::

## Dynamic programming

When $P$ and $R$ are known, **dynamic programming** (Bellman, 1957) computes optimal policies exactly. Two algorithms dominate.

**Value iteration** applies the optimality operator repeatedly: $v_{k+1} = Tv_k$. The proof in the exercises shows $T$ is a **$\gamma$-contraction** in the max norm, so by the Banach fixed-point theorem the iterates converge geometrically to the unique fixed point $v^*$, from any start. Each iteration is cheap; many may be needed when $\gamma$ is close to 1.

**Policy iteration** alternates **policy evaluation** (solve the linear system for $v_\pi$) and **policy improvement** (act greedily with respect to $q_\pi$). The **policy improvement theorem** guarantees each new policy is at least as good everywhere, and strictly better somewhere unless already optimal. Since there are finitely many deterministic policies, it terminates, usually in a handful of iterations, each more expensive. Between the two lies **generalised policy iteration**: any interleaving of partial evaluation and partial improvement converges. Almost every RL algorithm in this course is a sampled, approximate instance of this pattern.

:::example A gridworld by hand
In a 4×4 grid with a goal in one corner and reward $-1$ per step, the optimal value of each square is $-(d - 1)$, where $d$ is its distance to the goal (in the lab's convention the final step into the goal is free). Value iteration discovers this one ring at a time: after $k$ iterations, the squares within $k$ steps of the goal have their correct values. Add a pit and slippery moves, and the optimal policy starts to give the pit a wide berth, trading path length for safety. The lab checks both.
:::

## Why this is not the end of the story

Dynamic programming needs the full model and sweeps over every state. Backgammon has about $10^{20}$ states, Go about $10^{170}$, and a robot's state is continuous. Real problems also rarely come with $P$ written down. The rest of the course relaxes these requirements one at a time: learning from sampled experience without a model (module 2), exploring to gather that experience (module 3), approximating values with functions instead of tables (module 4), optimising policies directly (modules 5 and 6), and using models and search again, but learned and sampled (module 7).

:::pitfall Reward is not intent
The agent optimises exactly the reward you specify, not what you meant. A boat-racing agent that circles forever collecting respawning bonus targets instead of finishing the race, a well-known example from OpenAI in 2016, did exactly what its reward asked. **Reward hacking** of this kind is a central problem in aligning language models trained with learned rewards (DE 502 and DE 506).
:::

## Connections

The Bellman equation is the discrete-time form of the Hamilton–Jacobi–Bellman equation of optimal control, and value iteration is the same backward induction used to price American options in finance and to solve finite games. In neuroscience, the firing of dopamine neurons closely tracks the temporal-difference error of the next module, one of the most celebrated correspondences between an algorithm and the brain (Schultz, Dayan and Montague, 1997).

## What the lab builds

You implement exact policy evaluation, Bellman backups, value iteration and policy iteration on arbitrary finite MDPs, verify the contraction property numerically, check that no random policy beats the computed optimum, and build a gridworld with pits and slippery moves whose optimal policy you can reason about by hand.
`,
read:[
{min:240,t:"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed. (2018), chapters 3 and 4",u:"http://incompleteideas.net/book/the-book-2nd.html",req:true},
{min:90,t:"Silver, UCL Course on Reinforcement Learning, lectures 2 and 3 (video and slides)",u:"https://www.davidsilver.uk/teaching/",req:true},
{min:60,t:"Szepesvári, Algorithms for Reinforcement Learning (2010), chapter 1",u:"https://sites.ualberta.ca/~szepesva/rlbook.html",req:false},
{min:60,t:"Puterman, Markov Decision Processes: Discrete Stochastic Dynamic Programming (Wiley, 1994), chapter 6",u:"https://doi.org/10.1002/9780470316887",req:false}],
ex:[
{t:"num",q:md`An agent receives reward 1 at every step forever, with discount factor 0.9. What is its return?`,a:10,tol:1e-9,why:md`$\sum_{t\ge0}0.9^t = 1/(1 - 0.9) = 10$. The discount sets an effective horizon of about $1/(1 - \gamma)$ steps.`},
{t:"num",q:md`A state gives reward 2, then with probability 0.5 ends the episode and with probability 0.5 returns to itself. With $\gamma = 1$, what is its value?`,a:4,tol:1e-9,why:md`$v = 2 + 0.5v$, so $v = 4$: the expected number of visits is 2.`},
{t:"num",q:md`Value iteration with $\gamma = 0.9$ shrinks the error $\|v_k - v^*\|_\infty$ by at least a factor $\gamma$ per iteration. How many iterations guarantee the error falls by a factor of $10^6$?`,a:132,tol:0,why:md`$k\ge\ln(10^{-6})/\ln0.9\approx131.1$, so 132. With $\gamma = 0.99$ it would take 1,375.`},
{t:"mc",q:md`Why does policy iteration terminate after finitely many iterations in a finite MDP?`,o:["Each iteration produces a strictly better policy until it stops changing, and there are finitely many deterministic policies","Because the Bellman operator is a contraction","Because values are bounded","It does not; it only converges in the limit"],a:0,why:md`The policy improvement theorem guarantees $v_{\pi'}\ge v_\pi$, with strict improvement somewhere unless $\pi$ is already optimal, so no policy repeats. In practice it converges in a handful of iterations.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Every finite MDP with γ < 1 has a deterministic optimal policy","The optimal value function is unique","The optimal policy is unique","Policy evaluation for a fixed policy is a linear system","Dynamic programming needs a model of the transition probabilities and rewards"],a:[0,1,3,4],why:md`Several policies can be optimal when actions tie; the optimal value function they share is unique, as the fixed point of a contraction.`},
{t:"proof",q:md`Let $(Tv)(s) = \max_a\big[R(s, a) + \gamma\sum_{s'}P(s'\mid s, a)v(s')\big]$. Prove that $\|Tv - Tw\|_\infty\le\gamma\|v - w\|_\infty$, and deduce that value iteration converges to a unique fixed point from any starting point.`,sol:md`For any functions $f, g$ of $a$, $|\max_af(a) - \max_ag(a)|\le\max_a|f(a) - g(a)|$. Hence, for each $s$,
$$|(Tv)(s) - (Tw)(s)|\le\max_a\gamma\Big|\sum_{s'}P(s'\mid s, a)(v(s') - w(s'))\Big|\le\gamma\max_a\sum_{s'}P(s'\mid s, a)\|v - w\|_\infty = \gamma\|v - w\|_\infty.$$
Taking the maximum over $s$ gives the contraction. The space of bounded functions with the sup norm is complete, so by the Banach fixed-point theorem $T$ has a unique fixed point $v^*$, and $\|T^kv_0 - v^*\|_\infty\le\gamma^k\|v_0 - v^*\|_\infty\to0$ for every $v_0$. ∎`}
],
lab:{title:"Lab: policy evaluation, value iteration and policy iteration",pkgs:["numpy"],
prompt:md`MDPs are arrays: \`P\` has shape \`(S, A, S)\` and \`R\` has shape \`(S, A)\` (expected reward). Policies are \`(S, A)\` arrays of action probabilities.

1. \`policy_matrices(P, R, pi)\` returning \`(P_pi, r_pi)\`, and \`evaluate_policy(P, R, pi, gamma)\` by solving the linear system exactly.
2. \`q_from_v(P, R, v, gamma)\`, \`bellman_optimality(P, R, v, gamma)\` (one application of $T$), and \`greedy(Q)\`, a deterministic policy taking the first maximising action.
3. \`value_iteration(P, R, gamma, tol=1e-10, max_iter=100000)\`: iterate from zero until successive values differ by less than \`tol\` in the max norm. Return \`(v, greedy_policy, iterations)\`.
4. \`policy_iteration(P, R, gamma)\`: start from the uniform policy; evaluate exactly, improve greedily, and stop when improvement no longer increases any action value. Return \`(pi, v, iterations)\`.
5. \`gridworld(rows, cols, goal, pits=(), step_reward=-1.0, goal_reward=0.0, pit_reward=-10.0, slip=0.0)\`: states numbered row by row; actions up, right, down, left; moving off the grid leaves you in place; the goal and pits are absorbing with zero reward. With probability \`slip\`, the move turns 90° left or right (half each). The reward for a transition is \`goal_reward\` or \`pit_reward\` when it enters the goal or a pit, and \`step_reward\` otherwise; \`R\` holds its expectation.`,
starter:md`import numpy as np

def policy_matrices(P, R, pi):
    pass

def evaluate_policy(P, R, pi, gamma):
    pass

def q_from_v(P, R, v, gamma):
    pass

def bellman_optimality(P, R, v, gamma):
    pass

def greedy(Q):
    pass

def value_iteration(P, R, gamma, tol=1e-10, max_iter=100000):
    pass

def policy_iteration(P, R, gamma):
    pass

def gridworld(rows, cols, goal, pits=(), step_reward=-1.0, goal_reward=0.0, pit_reward=-10.0, slip=0.0):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
S, A, g = 6, 3, 0.9
P = rng.random((S, A, S)); P /= P.sum(2, keepdims=True); R = rng.normal(size=(S, A))
pi = rng.random((S, A)); pi /= pi.sum(1, keepdims=True)
v = evaluate_policy(P, R, pi, g)
Pp, rp = policy_matrices(P, R, pi)
assert np.allclose(v, rp + g * Pp @ v), "v_pi satisfies the Bellman expectation equation"
w = np.zeros(S)
for _ in range(500): w = rp + g * Pp @ w
assert np.allclose(v, w), "and equals the limit of iterative evaluation"
Q = q_from_v(P, R, v, g); assert np.allclose((pi * Q).sum(1), v)
for _ in range(10):
    a, b = rng.normal(size=S) * 5, rng.normal(size=S) * 5
    assert np.max(np.abs(bellman_optimality(P, R, a, g) - bellman_optimality(P, R, b, g))) <= g * np.max(np.abs(a - b)) + 1e-12, "the optimality operator is a gamma-contraction"
vs, pis, iters = value_iteration(P, R, g)
pp, vp, k = policy_iteration(P, R, g)
assert np.allclose(vs, vp, atol=1e-8) and np.array_equal(pis.argmax(1), pp.argmax(1)), "value and policy iteration agree"
assert np.allclose(vs, bellman_optimality(P, R, vs, g), atol=1e-8)
assert k < 10 and iters > 50, "policy iteration needs few iterations; value iteration many cheap ones"
for _ in range(20):
    rp_ = rng.random((S, A)); rp_ /= rp_.sum(1, keepdims=True)
    assert np.all(evaluate_policy(P, R, rp_, g) <= vs + 1e-8), "no policy beats the optimal value in any state"
Pg, Rg = gridworld(4, 4, goal=15)
assert np.allclose(Pg.sum(2), 1)
vg, pig, _ = value_iteration(Pg, Rg, 1.0 - 1e-9, tol=1e-9)
assert np.isclose(vg[0], -5, atol=1e-5) and np.isclose(vg[14], 0, atol=1e-5) and np.isclose(vg[15], 0), "corner to corner of a 4x4 grid takes 6 steps, the last into the goal costs 0"
Ps, Rs = gridworld(3, 4, goal=3, pits=(7,), slip=0.2)
assert np.allclose(Ps.sum(2), 1)
vsl, pisl, _ = value_iteration(Ps, Rs, 0.95)
assert pisl[2].argmax() == 1 and pisl[6].argmax() == 0, "step into the goal; next to the pit, go up rather than right"
assert vsl[6] < vsl[2] < 0
print("all good")
`,
solution:md`import numpy as np

def policy_matrices(P, R, pi):
    P_pi = np.einsum('sa,sat->st', pi, P)
    r_pi = np.sum(pi * R, axis=1)
    return P_pi, r_pi

def evaluate_policy(P, R, pi, gamma):
    P_pi, r_pi = policy_matrices(P, R, pi)
    return np.linalg.solve(np.eye(len(r_pi)) - gamma * P_pi, r_pi)

def q_from_v(P, R, v, gamma):
    return R + gamma * P @ v

def bellman_optimality(P, R, v, gamma):
    return q_from_v(P, R, v, gamma).max(axis=1)

def greedy(Q):
    pi = np.zeros_like(Q)
    pi[np.arange(len(Q)), Q.argmax(axis=1)] = 1.0
    return pi

def value_iteration(P, R, gamma, tol=1e-10, max_iter=100000):
    v = np.zeros(P.shape[0])
    for k in range(1, max_iter + 1):
        v_new = bellman_optimality(P, R, v, gamma)
        if np.max(np.abs(v_new - v)) < tol:
            return v_new, greedy(q_from_v(P, R, v_new, gamma)), k
        v = v_new
    return v, greedy(q_from_v(P, R, v, gamma)), max_iter

def policy_iteration(P, R, gamma):
    S, A = R.shape
    pi = np.full((S, A), 1.0 / A)
    k = 0
    while True:
        k += 1
        v = evaluate_policy(P, R, pi, gamma)
        Q = q_from_v(P, R, v, gamma)
        new = greedy(Q)
        if np.all(Q[np.arange(S), new.argmax(1)] <= Q[np.arange(S), pi.argmax(1)] + 1e-12) and k > 1:
            return pi, v, k
        pi = new

def gridworld(rows, cols, goal, pits=(), step_reward=-1.0, goal_reward=0.0, pit_reward=-10.0, slip=0.0):
    S, A = rows * cols, 4
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    P = np.zeros((S, A, S))
    R = np.full((S, A), step_reward)
    terminal = {goal} | set(pits)
    for s in range(S):
        if s in terminal:
            P[s, :, s] = 1.0
            R[s, :] = 0.0
            continue
        r, c = divmod(s, cols)
        for a in range(A):
            for b, p in ((a, 1 - slip), ((a + 1) % 4, slip / 2), ((a + 3) % 4, slip / 2)):
                if p == 0:
                    continue
                nr, nc = r + moves[b][0], c + moves[b][1]
                t = nr * cols + nc if 0 <= nr < rows and 0 <= nc < cols else s
                P[s, a, t] += p
                if t == goal:
                    R[s, a] += p * (goal_reward - step_reward) + 0.0
                elif t in pits:
                    R[s, a] += p * (pit_reward - step_reward)
    return P, R
`}},
{id:"rl2",title:"Learning from experience: Monte Carlo, temporal differences, SARSA and Q-learning",
brief:md`
## Learning without a model

Dynamic programming needs the transition probabilities. An agent in the real world has only its own experience: sequences of states, actions and rewards. The methods of this module estimate value functions directly from such samples, with no model at all. They differ in one crucial choice: what to use as the target for an update.

## Monte Carlo: wait for the outcome

**Monte Carlo** methods run an episode to the end, compute the return $G_t$ that actually followed each visit to a state, and average. Since $v_\pi(s) = \mathbb E[G_t\mid S_t = s]$, the average of observed returns is an unbiased estimate, and by the law of large numbers it converges. **First-visit** Monte Carlo uses only the first occurrence of each state per episode, giving independent samples.

The return, however, sums many random rewards and transitions, so its variance can be large, and nothing can be learned until the episode ends, which rules out continuing tasks with no episodes at all.

## Temporal differences: learn a guess from a guess

**Temporal-difference** learning (Sutton, 1988) updates after every step, toward the one-step **bootstrapped** target:
$$V(S_t)\leftarrow V(S_t) + \alpha\big[\underbrace{R_{t+1} + \gamma V(S_{t+1}) - V(S_t)}_{\delta_t}\big].$$
The **TD error** $\delta_t$ compares what was predicted with a slightly better-informed prediction made one step later. TD uses its own current estimate $V(S_{t+1})$ inside the target, which introduces bias while estimates are wrong, but the target depends on only one random reward and transition, so its variance is much lower. On many problems TD learns faster than Monte Carlo; Sutton and Barto's random-walk example, which the lab reproduces, is the classic demonstration.

The exercises prove that the Monte Carlo error is a discounted sum of TD errors. **TD($\lambda$)** weights them by $(\gamma\lambda)^k$, interpolating continuously between the two, and the same idea returns as generalised advantage estimation in module 5.

:::check You drive home and estimate 30 minutes at departure. Ten minutes in, traffic is bad and you now estimate 35 more. What does TD learning do with the first estimate, and what does Monte Carlo do?
TD immediately moves the departure estimate toward $10 + 35 = 45$ minutes. Monte Carlo waits until you arrive and moves it toward the actual total. Sutton and Barto use this driving example to motivate TD.
:::

## Control: from values to actions

To improve behaviour without a model we need action values, since choosing an action from $V$ alone requires knowing where each action leads. Two algorithms define the field.

**SARSA** (named for the quintuple $S, A, R, S', A'$ it uses) updates toward the value of the action the agent will actually take next:
$$Q(S, A)\leftarrow Q(S, A) + \alpha\big[R + \gamma Q(S', A') - Q(S, A)\big].$$
It is **on-policy**: it learns the value of the policy it follows, exploration included, and with an $\varepsilon$-greedy policy whose $\varepsilon$ decays to zero it converges to the optimum.

**Q-learning** (Watkins, 1989) updates toward the best next action instead:
$$Q(S, A)\leftarrow Q(S, A) + \alpha\big[R + \gamma\max_{a'}Q(S', a') - Q(S, A)\big].$$
It is **off-policy**: whatever the behaviour policy does, the target is the value of acting greedily, so $Q$ converges to $q^*$ provided every state–action pair keeps being visited and step sizes decay appropriately (Watkins and Dayan, 1992). Off-policy learning is powerful: it can learn from old data, from demonstrations, or from another agent's behaviour.

## The cliff

Sutton and Barto's **cliff-walking** example makes the difference vivid, and the lab reproduces it. A 4×12 grid has a cliff along the bottom edge between start and goal; stepping into it costs $-100$ and sends the agent back to the start; every other step costs $-1$. With $\varepsilon = 0.1$ exploration:

* **Q-learning** learns the optimal path, hugging the cliff edge in 13 steps. But because it keeps exploring, it occasionally steps off, and its average return *during training* is poor.
* **SARSA** learns that, given its own random moves, walking along the edge is dangerous, and takes a safer path further from the cliff. Its training return is better, even though its greedy path is longer.

Neither is wrong; they answer different questions. Q-learning finds the best policy assuming perfect execution later; SARSA finds the best policy given how it will actually behave. In robotics, where exploration happens on real hardware, that difference matters.

:::pitfall Ties and initial values
With all action values initialised to zero and greedy selection that always picks the first maximum, an agent can loop forever choosing the same action. Break ties randomly. Optimistic initial values (say, all $Q$ above any achievable return) are a simple and surprisingly effective exploration trick, because every untried action looks better than tried ones.
:::

## Beyond one step

**n-step** methods bootstrap after $n$ rewards instead of one, again trading bias for variance. **Expected SARSA** replaces $Q(S', A')$ with its expectation under the policy, removing the variance due to the next action's selection; with a greedy target policy it is Q-learning. These variants matter in practice: modern deep RL agents almost all use multi-step returns.

:::example Dopamine as a TD error
Schultz, Dayan and Montague (1997) recorded dopamine neurons in monkeys. Before learning, the neurons fired when juice arrived. After a light reliably predicted juice, they fired at the light and not at the juice; when the predicted juice was withheld, their firing dipped at the expected time. This is exactly the behaviour of a TD error $\delta_t$: positive for unexpected reward, zero for predicted reward, negative for a missing one.
:::

## What the lab builds

You implement first-visit Monte Carlo and TD(0) prediction and check both against the random walk's known values, then write $\varepsilon$-greedy selection with random tie-breaking, SARSA, Q-learning and a greedy rollout, and reproduce the cliff-walking result: Q-learning's greedy path is optimal, SARSA's is safer, and SARSA earns more while learning.
`,
read:[
{min:240,t:"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., chapters 5, 6 and 7",u:"http://incompleteideas.net/book/the-book-2nd.html",req:true},
{min:45,t:"Sutton, Learning to Predict by the Methods of Temporal Differences (1988)",u:"https://doi.org/10.1007/BF00115009",req:true},
{min:30,t:"Watkins and Dayan, Q-learning (1992)",u:"https://doi.org/10.1007/BF00992698",req:false},
{min:90,t:"Silver, UCL Course on Reinforcement Learning, lectures 4 and 5",u:"https://www.davidsilver.uk/teaching/",req:false}],
ex:[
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
lab:{title:"Lab: Monte Carlo, TD(0), SARSA and Q-learning on the cliff",pkgs:["numpy"],
prompt:md`1. \`mc_prediction(episodes, n_states, gamma)\`: first-visit Monte Carlo; each episode is a list of \`(state, reward)\` pairs, the reward being the one received after leaving that state. Unvisited states get 0.
2. \`td0_prediction(episodes, n_states, alpha, gamma)\`: each episode is a list of \`(s, r, s_next, done)\` transitions; process them in order, bootstrapping from 0 when \`done\`.
3. \`eps_greedy(Q, s, eps, rng)\`: with probability \`eps\` (test with \`rng.random()\`) a uniform action from \`rng.integers\`; otherwise a greedy action, breaking ties uniformly with \`rng.choice\`.
4. \`sarsa(step, start, nS, nA, episodes, alpha, gamma, eps, rng, max_steps=1000)\` and \`q_learning(...)\` with the same signature. \`step(s, a)\` returns \`(s_next, reward, done)\`. Return \`(Q, returns)\`, with the undiscounted return of each training episode.
5. \`greedy_rollout(step, start, Q, max_steps=200)\`: follow the greedy policy and return \`(return, path)\`.`,
starter:md`import numpy as np

def mc_prediction(episodes, n_states, gamma):
    pass

def td0_prediction(episodes, n_states, alpha, gamma):
    pass

def eps_greedy(Q, s, eps, rng):
    pass

def sarsa(step, start, nS, nA, episodes, alpha, gamma, eps, rng, max_steps=1000):
    pass

def q_learning(step, start, nS, nA, episodes, alpha, gamma, eps, rng, max_steps=1000):
    pass

def greedy_rollout(step, start, Q, max_steps=200):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
def random_walk_episode(rng):
    s, ep, ep_mc = 2, [], []
    while True:
        s2 = s + (1 if rng.random() < 0.5 else -1)
        r = 1.0 if s2 == 5 else 0.0
        done = s2 in (-1, 5)
        ep.append((s, r, s2, done)); ep_mc.append((s, r)); s = s2
        if done: return ep, ep_mc
eps_ = [random_walk_episode(rng) for _ in range(3000)]
true = np.arange(1, 6) / 6
mc = mc_prediction([e[1] for e in eps_], 5, 1.0)
assert np.allclose(mc, true, atol=0.03), "Monte Carlo estimates the random walk's values"
assert np.isclose(mc_prediction([[(0, 1.0), (1, 0.0), (0, 2.0)]], 2, 0.5)[0], 1.0 + 0.5 * 0 + 0.25 * 2), "first-visit return uses gamma"
td = td0_prediction([e[0] for e in eps_], 5, 0.02, 1.0)
assert np.allclose(td, true, atol=0.06), "TD(0) learns them too, by bootstrapping"
assert np.isclose(td0_prediction([[(0, 1.0, 1, False)]], 2, 0.5, 0.9)[0], 0.5)
Q = np.array([[0.0, 1.0, 1.0]]); picks = [eps_greedy(Q, 0, 0.0, rng) for _ in range(200)]
assert set(picks) == {1, 2}, "break ties at random"
R4, C12 = 4, 12; START, GOAL = 36, 47
def cliff(s, a):
    r, c = divmod(s, C12); dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][a]
    nr, nc = min(max(r + dr, 0), R4 - 1), min(max(c + dc, 0), C12 - 1); s2 = nr * C12 + nc
    if nr == 3 and 0 < nc < 11: return START, -100.0, False
    return s2, -1.0, s2 == GOAL
Qs, rs = sarsa(cliff, START, 48, 4, 500, 0.5, 1.0, 0.1, np.random.default_rng(1))
Qq, rq = q_learning(cliff, START, 48, 4, 500, 0.5, 1.0, 0.1, np.random.default_rng(1))
Gq, pq = greedy_rollout(cliff, START, Qq)
Gs, ps = greedy_rollout(cliff, START, Qs)
assert Gq == -13, "Q-learning learns the optimal path along the cliff edge"
assert Gs < -13 and Gs > -20, "SARSA learns a safer, longer path"
assert rs[100:].mean() > rq[100:].mean() + 10, "but SARSA earns more while exploring, because Q-learning keeps falling off"
print("all good")
`,
solution:md`import numpy as np

def mc_prediction(episodes, n_states, gamma):
    total = np.zeros(n_states)
    count = np.zeros(n_states)
    for ep in episodes:
        G = 0.0
        first = {}
        for i, (s, r) in enumerate(ep):
            first.setdefault(s, i)
        for i in range(len(ep) - 1, -1, -1):
            s, r = ep[i]
            G = r + gamma * G
            if first[s] == i:
                total[s] += G
                count[s] += 1
    return np.where(count > 0, total / np.maximum(count, 1), 0.0)

def td0_prediction(episodes, n_states, alpha, gamma):
    V = np.zeros(n_states)
    for ep in episodes:
        for s, r, s2, done in ep:
            target = r + (0.0 if done else gamma * V[s2])
            V[s] += alpha * (target - V[s])
    return V

def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))

def sarsa(step, start, nS, nA, episodes, alpha, gamma, eps, rng, max_steps=1000):
    Q = np.zeros((nS, nA))
    returns = []
    for _ in range(episodes):
        s, G = start, 0.0
        a = eps_greedy(Q, s, eps, rng)
        for _ in range(max_steps):
            s2, r, done = step(s, a)
            G += r
            if done:
                Q[s, a] += alpha * (r - Q[s, a])
                break
            a2 = eps_greedy(Q, s2, eps, rng)
            Q[s, a] += alpha * (r + gamma * Q[s2, a2] - Q[s, a])
            s, a = s2, a2
        returns.append(G)
    return Q, np.array(returns)

def q_learning(step, start, nS, nA, episodes, alpha, gamma, eps, rng, max_steps=1000):
    Q = np.zeros((nS, nA))
    returns = []
    for _ in range(episodes):
        s, G = start, 0.0
        for _ in range(max_steps):
            a = eps_greedy(Q, s, eps, rng)
            s2, r, done = step(s, a)
            G += r
            target = r if done else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
            if done:
                break
        returns.append(G)
    return Q, np.array(returns)

def greedy_rollout(step, start, Q, max_steps=200):
    s, G, path = start, 0.0, [start]
    for _ in range(max_steps):
        s, r, done = step(s, int(Q[s].argmax()))
        G += r
        path.append(s)
        if done:
            break
    return G, path
`}},
{id:"rl3",title:"Exploration: bandits, optimism and posterior sampling",
brief:md`
## The exploration–exploitation dilemma

An agent that always takes the action that currently looks best may never discover a better one. An agent that keeps trying alternatives wastes reward on actions it already knows are poor. Balancing the two is the **exploration–exploitation** dilemma, and it is cleanest to study with all the other difficulties of RL removed: one state, $K$ actions, each with an unknown reward distribution. This is the **multi-armed bandit**, named after a row of slot machines.

Bandits are not just a toy. They run A/B tests that adapt as data comes in, choose which news article or advertisement to show, allocate patients in adaptive clinical trials, and tune hyperparameters. And their algorithms reappear inside full RL: UCB inside Monte Carlo tree search (module 7), posterior sampling as a principled exploration strategy for MDPs.

## Measuring performance: regret

Let $\mu^* = \max_a\mu_a$ and $\Delta_a = \mu^* - \mu_a$ be the **gap** of arm $a$. The **regret** after $T$ rounds is the expected reward lost relative to always playing the best arm:
$$\mathcal R_T = T\mu^* - \mathbb E\Big[\sum_{t=1}^TR_t\Big] = \sum_a\Delta_a\,\mathbb E[N_a(T)],$$
where $N_a(T)$ counts the pulls of arm $a$. Good algorithms have regret that grows **sublinearly**, so the average loss per round goes to zero.

**Lai and Robbins** (1985) proved that no reasonable algorithm can do better than logarithmic regret: each suboptimal arm must be pulled at least about $\ln T/\operatorname{KL}(\mu_a, \mu^*)$ times, because that many samples are needed to be confident it is worse. The best algorithms match this bound.

## Epsilon-greedy

Play the empirically best arm, but with probability $\varepsilon$ pick an arm uniformly at random. It is simple and often adequate, but with a fixed $\varepsilon$ it explores forever at the same rate, so regret grows **linearly**: a constant fraction of rounds is spent on arms known to be bad. Decaying $\varepsilon$ fixes this in principle but needs tuning to the problem's gaps, which are unknown.

## Optimism in the face of uncertainty

**UCB1** (Auer, Cesa-Bianchi and Fischer, 2002) plays the arm with the highest **upper confidence bound**:
$$a_t = \arg\max_a\ \bar x_a + \sqrt{\frac{2\ln t}{N_a}}.$$
The bonus is large for arms tried rarely and shrinks as they are pulled. Either an arm's bound is high because its mean is genuinely high (exploit), or because it is uncertain (explore), and in both cases pulling it is sensible. Hoeffding's inequality, in the exercise proof, shows the true mean exceeds the bound with probability at most $t^{-4}$, and this gives regret $O\big(\sum_{a:\Delta_a>0}\ln T/\Delta_a\big)$, logarithmic as Lai and Robbins require.

The principle, **optimism in the face of uncertainty**, generalises: act as if the world is as good as is plausibly consistent with your data. If you are right, you gain reward; if wrong, you learn quickly that you were wrong.

:::check An arm has been pulled 1,000 times with mean 0.5, another 10 times with mean 0.45, at round 2,000. Which does UCB1 pull?
The bonuses are $\sqrt{2\ln2000/1000}\approx0.12$ and $\sqrt{2\ln2000/10}\approx1.23$, so the indices are about 0.62 and 1.68. It pulls the rarely tried arm.
:::

## Posterior sampling

**Thompson sampling** (Thompson, 1933, the oldest bandit algorithm) is Bayesian. Maintain a posterior over each arm's mean; each round, draw one sample from each posterior and play the arm whose sample is largest. For Bernoulli rewards with Beta priors this takes two counters per arm: Beta($1 + $successes, $1 + $failures).

Each arm is played with exactly the posterior probability that it is the best one. Arms that are clearly bad are almost never sampled high; arms with wide posteriors sometimes are. Thompson sampling matches the Lai–Robbins bound for Bernoulli bandits, handles delayed feedback gracefully, and often outperforms UCB in practice, as in the lab. Its weakness is that it needs a tractable posterior, which is easy for simple reward models and hard for deep networks.

:::pitfall Bandit regret bounds assume stationarity
If arm means drift (user preferences change, a model is retrained), confidence bounds built from all past data become overconfident. Discounted or sliding-window variants of UCB and Thompson sampling forget old data on purpose.
:::

## From bandits to full RL

In an MDP, exploration is harder: a reward may be many steps away, so the agent must explore *deliberately*, not just randomise its next action. Epsilon-greedy explores in a random walk, which in a long corridor takes time exponential in its length to reach the end. Approaches that scale include count-based bonuses (reward for visiting rare states), extended to images by **pseudo-counts** from density models (Bellemare et al., 2016) and by **random network distillation**, which rewards states where a network fails to predict a fixed random network's output. These took deep RL agents through Montezuma's Revenge, an Atari game where random exploration almost never scores a single point.

:::example A/B testing as a bandit
A classical A/B test splits traffic evenly for a fixed period and then picks a winner, paying full regret on the losing variant throughout. A Thompson-sampling allocation shifts traffic toward the better variant as evidence accumulates. The cost is that the final estimate of the losing variant is less precise, a real trade-off between earning and learning that statisticians and product teams must decide consciously.
:::

## What the lab builds

You implement epsilon-greedy, UCB1 and Beta–Bernoulli Thompson sampling, compute cumulative regret, and measure on a four-armed problem that fixed-$\varepsilon$ exploration pays linear regret while Thompson sampling's grows sublinearly and is lowest of the three.
`,
read:[
{min:60,t:"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., chapter 2",u:"http://incompleteideas.net/book/the-book-2nd.html",req:true},
{min:180,t:"Lattimore and Szepesvári, Bandit Algorithms (2020), chapters 1, 7, 8 and 36",u:"https://tor-lattimore.com/downloads/book/book.pdf",req:true},
{min:40,t:"Auer, Cesa-Bianchi and Fischer, Finite-time Analysis of the Multiarmed Bandit Problem (2002)",u:"https://doi.org/10.1023/A:1013689704352",req:true},
{min:60,t:"Russo, Van Roy, Kazerouni, Osband and Wen, A Tutorial on Thompson Sampling (2018)",u:"https://arxiv.org/abs/1707.02038",req:false},
{min:40,t:"Bellemare et al., Unifying Count-Based Exploration and Intrinsic Motivation (2016)",u:"https://arxiv.org/abs/1606.01868",req:false}],
ex:[
{t:"num",q:md`An arm has empirical mean 0.4 after 10 pulls at round $t = 100$. What is its UCB1 index $\bar x + \sqrt{2\ln t/n}$? (4 decimal places)`,a:1.359705,tol:2e-4,why:md`$0.4 + \sqrt{2\ln100/10} = 0.4 + \sqrt{0.921}\approx1.3597$. The bonus shrinks as the arm is pulled and grows slowly with time.`},
{t:"num",q:md`Thompson sampling starts with a Beta(1, 1) prior on a Bernoulli arm and observes 7 successes and 3 failures. What is the posterior mean? (4 decimal places)`,a:0.666667,tol:2e-4,why:md`The posterior is Beta(8, 4), with mean $8/12$.`},
{t:"num",q:md`Epsilon-greedy with $\varepsilon = 0.1$ on four arms with gaps $(0.3, 0.1, 0.05, 0)$ explores uniformly 10% of the time. Even after it has identified the best arm, what regret does it accumulate over 10,000 further rounds, in expectation?`,a:112.5,tol:1e-6,why:md`$10{,}000\times0.1\times\frac{0.3 + 0.1 + 0.05 + 0}{4} = 112.5$. Fixed exploration costs regret linear in time, which is why optimism and posterior sampling, with logarithmic regret, are preferred.`},
{t:"mc",q:md`What does the Lai–Robbins lower bound say?`,o:["Any consistent algorithm must suffer regret growing at least logarithmically in the number of rounds, with a constant set by the KL divergences between arms","Regret can be made constant with enough exploration","Thompson sampling is optimal for every prior","Regret must grow linearly in the worst case"],a:0,why:md`UCB-style algorithms and Thompson sampling match this rate up to constants (exactly, for KL-UCB and Thompson sampling on Bernoulli arms).`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["UCB is an instance of optimism in the face of uncertainty","Thompson sampling chooses each arm with the posterior probability that it is the best","Greedy selection with no exploration can lock onto a suboptimal arm forever","Bandits are reinforcement learning problems with a single state","Count-based bonuses cannot be used in large state spaces"],a:[0,1,2,3],why:md`Pseudo-counts from density models (Bellemare et al.) and random network distillation extend count bonuses to images and other large spaces.`},
{t:"proof",q:md`Rewards lie in $[0, 1]$. After $n$ pulls of an arm with mean $\mu$ and empirical mean $\hat\mu$, use Hoeffding's inequality $P(\mu - \hat\mu\ge\varepsilon)\le e^{-2n\varepsilon^2}$ to show that $P\big(\mu > \hat\mu + \sqrt{2\ln t/n}\big)\le t^{-4}$.`,sol:md`Set $\varepsilon = \sqrt{2\ln t/n}$. Then $2n\varepsilon^2 = 4\ln t$, so
$$P\big(\mu - \hat\mu\ge\sqrt{2\ln t/n}\big)\le e^{-4\ln t} = t^{-4}.$$
So the UCB index underestimates the true mean only with tiny probability, and a union bound over arms and pull counts keeps the total failure probability summable over time. This is the core of Auer et al.'s proof that UCB1's expected regret is $O\big(\sum_{a:\Delta_a>0}\ln T/\Delta_a\big)$: an arm with gap $\Delta_a$ is pulled only until its bonus drops below about $\Delta_a$, which takes $O(\ln T/\Delta_a^2)$ pulls. ∎`}
],
lab:{title:"Lab: epsilon-greedy, UCB1 and Thompson sampling",pkgs:["numpy"],
prompt:md`Arms are Bernoulli with means \`means\`; \`pull(means, a, rng)\` returns 1.0 if \`rng.random() < means[a]\` and 0.0 otherwise. Each algorithm runs for \`T\` rounds and returns the array of arms pulled.

1. \`eps_greedy_bandit(means, T, eps, rng)\`: in round \`t\`, first draw \`rng.random()\`; then pull arm \`t\` for the first \`K\` rounds, explore uniformly (\`rng.integers(K)\`) when the draw is below \`eps\`, and otherwise pull the arm with the best empirical mean (first on ties).
2. \`ucb_index(sums, counts, t, c=2.0)\` $= \bar x + \sqrt{c\ln t/n}$ and \`ucb1(means, T, rng)\`: pull each arm once, then the arm with the largest index at round $t + 1$ (counting rounds from 1).
3. \`thompson(means, T, rng)\`: Beta(1, 1) priors; each round, sample every arm's mean with \`rng.beta(alpha, beta)\` and pull the largest.
4. \`regret(means, pulls)\`: the cumulative expected regret after each round.`,
starter:md`import numpy as np

def pull(means, a, rng):
    pass

def eps_greedy_bandit(means, T, eps, rng):
    pass

def ucb_index(sums, counts, t, c=2.0):
    pass

def ucb1(means, T, rng):
    pass

def thompson(means, T, rng):
    pass

def regret(means, pulls):
    pass
`,
tests:md`import numpy as np
means = np.array([0.3, 0.5, 0.55, 0.6])
assert np.allclose(regret(means, np.array([3, 0, 1])), [0, 0.3, 0.4])
assert np.allclose(ucb_index(np.array([3.0, 1.0]), np.array([4.0, 1.0]), 10), [0.75 + np.sqrt(2 * np.log(10) / 4), 1 + np.sqrt(2 * np.log(10))])
T = 4000
def avg_regret(f, runs=8):
    return np.mean([f(np.random.default_rng(i))[-1] for i in range(runs)], axis=0)
reg_e = avg_regret(lambda r: regret(means, eps_greedy_bandit(means, T, 0.1, r)))
reg_u = avg_regret(lambda r: regret(means, ucb1(means, T, r)))
reg_t = avg_regret(lambda r: regret(means, thompson(means, T, r)))
assert reg_t < reg_u and reg_t < reg_e, "Thompson sampling has the lowest regret here"
assert reg_e > 0.1 * T * np.mean(np.max(means) - means) * 0.8, "fixed-epsilon exploration pays linear regret forever"
r_half = np.mean([regret(means, thompson(means, T // 2, np.random.default_rng(i)))[-1] for i in range(8)])
assert reg_t < 1.7 * r_half, "Thompson sampling's regret grows sublinearly"
p = ucb1(means, T, np.random.default_rng(0))
assert set(p[:4]) == {0, 1, 2, 3}, "UCB1 pulls every arm once first"
assert np.mean(p[-1000:] == 3) > 0.6
print("all good")
`,
solution:md`import numpy as np

def pull(means, a, rng):
    return float(rng.random() < means[a])

def eps_greedy_bandit(means, T, eps, rng):
    K = len(means)
    n, s = np.zeros(K), np.zeros(K)
    pulls = np.zeros(T, int)
    for t in range(T):
        if rng.random() < eps or t < K:
            a = t if t < K else int(rng.integers(K))
        else:
            a = int(np.argmax(s / n))
        r = pull(means, a, rng)
        n[a] += 1
        s[a] += r
        pulls[t] = a
    return pulls

def ucb_index(sums, counts, t, c=2.0):
    return sums / counts + np.sqrt(c * np.log(t) / counts)

def ucb1(means, T, rng):
    K = len(means)
    n, s = np.zeros(K), np.zeros(K)
    pulls = np.zeros(T, int)
    for t in range(T):
        a = t if t < K else int(np.argmax(ucb_index(s, n, t + 1)))
        r = pull(means, a, rng)
        n[a] += 1
        s[a] += r
        pulls[t] = a
    return pulls

def thompson(means, T, rng):
    K = len(means)
    alpha, beta = np.ones(K), np.ones(K)
    pulls = np.zeros(T, int)
    for t in range(T):
        a = int(np.argmax(rng.beta(alpha, beta)))
        r = pull(means, a, rng)
        alpha[a] += r
        beta[a] += 1 - r
        pulls[t] = a
    return pulls

def regret(means, pulls):
    gaps = np.max(means) - np.asarray(means)
    return np.cumsum(gaps[pulls])
`}},
{id:"rl4",title:"Function approximation and deep Q-learning",
brief:md`
## When tables run out

Tabular methods store one number per state or state–action pair. That fails twice over in real problems: there are too many states to store, and almost every state is new, so nothing learned in one state would transfer to its neighbours. The fix is to represent values with a parameterised function, $\hat v(s; w)$ or $\hat q(s, a; w)$: a linear combination of features, or a neural network. Generalisation becomes possible, and so do new failure modes. This module covers both.

## Semi-gradient TD

With function approximation, the natural objective is the **mean squared value error**, weighted by how often states are visited: $\overline{\text{VE}}(w) = \sum_sd(s)(v_\pi(s) - \hat v(s; w))^2$. We cannot compute it, since $v_\pi$ is unknown, so we substitute a target, as in module 2. With the TD target:
$$w\leftarrow w + \alpha\big[R + \gamma\hat v(S'; w) - \hat v(S; w)\big]\nabla_w\hat v(S; w).$$
This is a **semi-gradient** method: the target also depends on $w$, but we do not differentiate through it. It is therefore not gradient descent on any objective, which is both why it works well (it propagates information quickly, like tabular TD) and why it can fail.

For linear features and **on-policy** sampling, Tsitsiklis and Van Roy (1997) proved that semi-gradient TD converges, to the **TD fixed point** $w_{TD}$ solving $\Phi^\top D(I - \gamma P)\Phi w = \Phi^\top Dr$. This is not the best linear approximation, but its error is within a factor $1/(1 - \gamma)$ of it. The lab computes both and shows the gap.

:::check Why is the TD fixed point worse than the least-squares fit?
TD fits each state's value to a target that itself uses the approximation at the next state. Approximation errors there feed into the targets, so the solution is self-consistent rather than closest to the truth. That is the price of bootstrapping.
:::

## The deadly triad

Sutton and Barto name three ingredients: **function approximation**, **bootstrapping**, and **off-policy training**. Any two are safe. All three together can make values diverge to infinity even in tiny problems where the true values are exactly representable.

**Baird's counterexample** (1995) is the canonical proof. Seven states, eight linear features (so the true values, all zero, are representable), all rewards zero. The behaviour policy spreads visits over all states; the target policy always moves to state 7. Semi-gradient TD, even with expected updates and no sampling noise at all, sends the weights to infinity. The lab reproduces this. The cause is a mismatch: updates are weighted by the behaviour policy's state distribution, but the bootstrap targets follow the target policy, and the expected update matrix is no longer stable.

Remedies include **gradient-TD** methods (GTD, TDC), which do true gradient descent on a projected Bellman error and provably converge off-policy, and **emphatic TD**, which reweights updates. In deep RL, practitioners mostly live with the triad and stabilise training with engineering.

## Deep Q-networks

**DQN** (Mnih et al., 2015) learned to play 49 Atari games from raw pixels with one architecture and one set of hyperparameters, reaching at least 75% of a professional games tester's score on more than half of them. It is Q-learning with a convolutional network, plus two stabilisers:

* **Experience replay.** Transitions go into a large buffer and training samples random minibatches from it. This breaks the strong correlation between consecutive frames, reuses each transition many times, and smooths the training distribution.
* **A target network.** Bootstrap targets are computed with a copy of the network, $\bar\theta$, updated only periodically (or slowly, $\bar\theta\leftarrow(1 - \tau)\bar\theta + \tau\theta$). The regression target then stays fixed for a while instead of moving with every update.

Both are responses to the deadly triad, which DQN has in full.

## Maximisation bias

Q-learning's target takes a maximum over noisy estimates. Even if every estimate is unbiased, the maximum of estimates is biased upward: with ten actions of true value $-0.1$ and unit noise, the expected maximum estimate is about $+1.44$. The exercises prove the general inequality. In Sutton and Barto's example 6.7, which the lab reproduces, this lures Q-learning into a branch whose many actions all have negative mean, because the noisiest of them always looks attractive.

**Double Q-learning** (van Hasselt, 2010) keeps two independent estimates and uses one to *select* the maximising action and the other to *evaluate* it, removing the upward bias. **Double DQN** (van Hasselt, Guez and Silver, 2016) does this cheaply with the online and target networks, and substantially reduced DQN's overestimation on Atari.

:::pitfall Overestimation compounds
In a single update the bias is modest, but bootstrapping copies overestimated values backward through the state space, and the agent then prefers the actions with the most overestimated values, which are the ones it understands least. Watching a deep RL agent's Q-values climb well above any achievable return is a classic sign of this failure.
:::

## The Rainbow and beyond

**Rainbow** (Hessel et al., 2018) combined six improvements to DQN (double Q, prioritised replay, duelling networks, multi-step returns, distributional RL and noisy networks for exploration) and showed they were largely complementary. **Distributional RL** (Bellemare, Dabney and Munos, 2017) is worth singling out: it learns the full distribution of returns rather than its mean, which improves learning even when only the mean is used for decisions. Later value-based agents (R2D2, Agent57, MuZero's value heads) build on these ideas.

:::example Reading a learning curve
An Atari learning curve shows episode return against frames played, often 200 million. That is about 39 days of real-time play at 60 frames per second, roughly a thousand times more experience than a human needs to learn the game. Sample efficiency, not final score, is often the real limitation of model-free deep RL, which motivates the model-based methods of module 7.
:::

## What the lab builds

You reproduce three classic results. Maximisation bias: Q-learning is lured into the bad branch while double Q-learning is not. Baird's counterexample: expected off-policy semi-gradient TD diverges even though the true values are representable. The TD fixed point: on-policy linear TD converges to it, and it is measurably worse than the best linear fit.
`,
read:[
{min:180,t:"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., chapters 9 and 11",u:"http://incompleteideas.net/book/the-book-2nd.html",req:true},
{min:40,t:"Mnih et al., Human-level control through deep reinforcement learning (2015)",u:"https://doi.org/10.1038/nature14236",req:true},
{min:30,t:"van Hasselt, Guez and Silver, Deep Reinforcement Learning with Double Q-learning (2016)",u:"https://arxiv.org/abs/1509.06461",req:true},
{min:60,t:"Tsitsiklis and Van Roy, An Analysis of Temporal-Difference Learning with Function Approximation (1997)",u:"https://doi.org/10.1109/9.580874",req:false},
{min:30,t:"Hessel et al., Rainbow: Combining Improvements in Deep Reinforcement Learning (2018)",u:"https://arxiv.org/abs/1710.02298",req:false},
{min:90,t:"Levine, Berkeley CS285 Deep Reinforcement Learning, lectures on value-based methods",u:"https://rail.eecs.berkeley.edu/deeprlcourse/",req:false}],
ex:[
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
lab:{title:"Lab: maximisation bias, the deadly triad and the TD fixed point",pkgs:["numpy"],
prompt:md`1. \`eps_greedy(q, eps, rng)\` for a vector of action values, as in module 2.
2. \`maximization_bias_run(episodes, rng, double, n_b=10, alpha=0.1, eps=0.1)\`: Sutton and Barto's example 6.7. From state A, action 1 (right) ends the episode with reward 0; action 0 (left) moves to B with reward 0. From B, any of \`n_b\` actions ends the episode with reward drawn from \`rng.normal(-0.1, 1.0)\`. Run Q-learning (\`double=False\`) or double Q-learning (\`double=True\`, picking which table to update with \`rng.integers(2)\` and acting on the sum of the tables), with $\gamma = 1$. Return a 0/1 array: whether left was chosen at A in each episode. Follow the reference solution's order of random draws if you want to match it exactly; the tests only check averages.
3. \`baird_features()\`: the $7\times8$ feature matrix (states 1–6: $2e_i + e_8$; state 7: $e_7 + 2e_8$), and \`baird_expected_td(w, alpha, gamma)\`: one expected semi-gradient TD update in which every state is weighted equally and the target policy always moves to state 7 with reward 0.
4. \`td_fixed_point(Phi, P, r, d, gamma)\`: solve $\Phi^\top D(I - \gamma P)\Phi w = \Phi^\top Dr$, and \`expected_linear_td(Phi, P, r, d, gamma, alpha, iters)\`: iterate the expected on-policy TD update from $w = 0$.`,
starter:md`import numpy as np

def eps_greedy(q, eps, rng):
    pass

def maximization_bias_run(episodes, rng, double, n_b=10, alpha=0.1, eps=0.1):
    pass

def baird_features():
    pass

def baird_expected_td(w, alpha, gamma):
    pass

def td_fixed_point(Phi, P, r, d, gamma):
    pass

def expected_linear_td(Phi, P, r, d, gamma, alpha, iters):
    pass
`,
tests:md`import numpy as np
runs, E = 200, 100
q = np.mean([maximization_bias_run(E, np.random.default_rng(i), False) for i in range(runs)], axis=0)
d = np.mean([maximization_bias_run(E, np.random.default_rng(1000 + i), True) for i in range(runs)], axis=0)
assert q[30:100].mean() > 0.5, "Q-learning is lured left by the max over noisy estimates"
assert d[30:100].mean() < 0.2, "double Q-learning much less so"
assert q[30:100].mean() > 3 * d[30:100].mean()
X = baird_features()
assert X.shape == (7, 8) and np.linalg.matrix_rank(X) == 7, "the features can represent the true value (zero) exactly"
w = np.array([1, 1, 1, 1, 1, 1, 10, 1.0]); norms = []
for _ in range(1000):
    w = baird_expected_td(w, 0.01, 0.99); norms.append(np.linalg.norm(w))
assert norms[-1] > 10 * norms[0], "expected off-policy semi-gradient TD diverges on Baird's counterexample: the deadly triad"
assert np.allclose(baird_expected_td(np.zeros(8), 0.01, 0.99), 0)
n = 19; P = np.zeros((n + 2, n + 2))
for s in range(1, n + 1): P[s, s - 1] = P[s, s + 1] = 0.5
r = np.zeros(n + 2); r[n] = 0.5; r[1] = -0.5
Pn, rn = P[1:n + 1, 1:n + 1], r[1:n + 1]
dist = np.linalg.solve(np.eye(n) - Pn.T, np.eye(n)[9]); dist /= dist.sum()
Phi = np.zeros((n, 5))
for s in range(n): Phi[s, min(s * 5 // n, 4)] = 1
wf = td_fixed_point(Phi, Pn, rn, dist, 1.0)
wl = expected_linear_td(Phi, Pn, rn, dist, 1.0, 2.0, 4000)
assert np.allclose(wl, wf, atol=1e-4), "on-policy linear TD converges to the TD fixed point"
v_true = np.linalg.solve(np.eye(n) - Pn, rn)
assert np.allclose(v_true, np.linspace(-0.9, 0.9, 19))
w_ls = np.linalg.solve(Phi.T @ np.diag(dist) @ Phi, Phi.T @ np.diag(dist) @ v_true)
err = lambda w: np.sum(dist * (Phi @ w - v_true) ** 2)
assert err(wf) > err(w_ls) + 1e-6, "the TD fixed point is not the best approximation: bootstrapping costs accuracy"
print("all good")
`,
solution:md`import numpy as np

def eps_greedy(q, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(q)))
    return int(rng.choice(np.flatnonzero(q == q.max())))

def maximization_bias_run(episodes, rng, double, n_b=10, alpha=0.1, eps=0.1):
    QA = [np.zeros(2), np.zeros(2)]
    QB = [np.zeros(n_b), np.zeros(n_b)]
    left = np.zeros(episodes)
    for e in range(episodes):
        qa = QA[0] + QA[1] if double else QA[0]
        a = eps_greedy(qa, eps, rng)
        left[e] = a == 0
        i = int(rng.integers(2)) if double else 0
        j = 1 - i if double else 0
        if a == 1:
            QA[i][1] += alpha * (0 - QA[i][1])
            continue
        if double:
            target = QB[j][int(np.argmax(QB[i]))]
        else:
            target = QB[0].max()
        QA[i][0] += alpha * (target - QA[i][0])
        qb = QB[0] + QB[1] if double else QB[0]
        b = eps_greedy(qb, eps, rng)
        r = rng.normal(-0.1, 1.0)
        k = int(rng.integers(2)) if double else 0
        QB[k][b] += alpha * (r - QB[k][b])
    return left

def baird_features():
    X = np.zeros((7, 8))
    for s in range(6):
        X[s, s] = 2
        X[s, 7] = 1
    X[6, 6] = 1
    X[6, 7] = 2
    return X

def baird_expected_td(w, alpha, gamma):
    X = baird_features()
    v = X @ w
    delta = gamma * v[6] - v
    return w + alpha / 7 * X.T @ delta

def td_fixed_point(Phi, P, r, d, gamma):
    D = np.diag(d)
    A = Phi.T @ D @ (np.eye(len(r)) - gamma * P) @ Phi
    return np.linalg.solve(A, Phi.T @ D @ r)

def expected_linear_td(Phi, P, r, d, gamma, alpha, iters):
    w = np.zeros(Phi.shape[1])
    D = np.diag(d)
    for _ in range(iters):
        delta = r + gamma * P @ Phi @ w - Phi @ w
        w = w + alpha * Phi.T @ D @ delta
    return w
`}},
{id:"rl5",title:"Policy gradients and actor–critic methods",
brief:md`
## Optimise the policy directly

Value-based methods learn $Q$ and act greedily. That works well for discrete actions, but a greedy max over a continuous action space is itself an optimisation problem, small changes in $Q$ can flip the greedy action abruptly, and the optimal policy is sometimes stochastic (in games with hidden information, a deterministic policy can be exploited). **Policy gradient** methods parameterise the policy $\pi_\theta(a\mid s)$ directly, with a softmax for discrete actions or a Gaussian for continuous ones, and do gradient ascent on the expected return $J(\theta)$.

## The likelihood-ratio trick

The difficulty is that $J(\theta) = \mathbb E_{\tau\sim\pi_\theta}[G(\tau)]$ depends on $\theta$ through the distribution of trajectories, which also depends on unknown environment dynamics. The **log-derivative trick** solves this:
$$\nabla_\theta\mathbb E_{\tau\sim p_\theta}[G(\tau)] = \mathbb E_{\tau\sim p_\theta}[G(\tau)\nabla_\theta\log p_\theta(\tau)],$$
and since $\log p_\theta(\tau) = \log\mu_0(s_0) + \sum_t\log\pi_\theta(a_t\mid s_t) + \sum_t\log P(s_{t+1}\mid s_t, a_t)$, the dynamics terms do not depend on $\theta$ and vanish from the gradient. We need only the policy's own log-probabilities, which we can differentiate. This is the score-function estimator of DE 405, here called **REINFORCE** (Williams, 1992):
$$\nabla J\approx\sum_tG_t\nabla_\theta\log\pi_\theta(a_t\mid s_t).$$
Increase the log-probability of actions in proportion to the return that followed them.

## The policy gradient theorem

Sutton, McAllester, Singh and Mansour (2000) gave the exact form:
$$\nabla J(\theta) = \sum_sd_\pi(s)\sum_a\pi_\theta(a\mid s)\,q_\pi(s, a)\,\nabla_\theta\log\pi_\theta(a\mid s),$$
where $d_\pi$ is the discounted state-visitation distribution. The gradient does not involve the derivative of $d_\pi$, even though changing the policy changes which states are visited, which is what makes sampled estimates possible. For a tabular softmax policy the formula reduces to $\partial J/\partial\theta_{s,a} = d_\pi(s)\pi(a\mid s)A_\pi(s, a)$, and the lab checks this against finite differences of the exactly computed return.

:::check In the tabular softmax gradient, which actions have their logits increased?
Those with positive **advantage** $A_\pi(s, a) = q_\pi(s, a) - v_\pi(s)$, those better than the policy's average in that state, weighted by how often the state is visited.
:::

## Variance, baselines and critics

REINFORCE is unbiased but notoriously noisy: returns vary enormously between episodes, and every action in an episode is credited with the whole return. Three refinements tame it.

**Causality.** An action cannot affect rewards that came before it, so use the reward-to-go $G_t$ rather than the full episode return.

**Baselines.** Subtracting any $b(s)$ leaves the gradient unbiased, because $\mathbb E_{a\sim\pi}[\nabla\log\pi(a\mid s)] = 0$ (proved in the exercises). A good baseline, close to $v_\pi(s)$, removes the large shared component of the returns. The lab shows a tenfold or larger variance reduction when rewards carry a constant offset, which plain REINFORCE wastes most of its samples fighting.

**Critics.** Learn $\hat V_\phi(s)$ by TD and use it both as the baseline and to bootstrap the return. The policy is the **actor**, the value function the **critic**. The simplest advantage estimate is the TD error $\delta_t = r_t + \gamma\hat V(s_{t+1}) - \hat V(s_t)$: low variance, but biased if $\hat V$ is wrong.

## Generalised advantage estimation

**GAE** (Schulman et al., 2016) interpolates between the two extremes with a parameter $\lambda$:
$$\hat A_t = \sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k}.$$
With $\lambda = 0$ it is the one-step TD error; with $\lambda = 1$ it is the Monte Carlo return minus the baseline (by the telescoping identity of module 2). Values around 0.95 work well in practice. It is computed with one backward pass over a trajectory, as in the lab, and is the advantage estimator inside PPO and most modern policy-gradient code.

:::pitfall Policy gradients are on-policy
The gradient formula is an expectation over the *current* policy's trajectories. Data from an old policy gives a biased gradient unless reweighted by importance ratios $\pi_\theta(a\mid s)/\pi_{\text{old}}(a\mid s)$, and products of such ratios over long trajectories have exploding variance. This is why classic policy gradient methods discard data after each update, and it is the problem that the next module's trust-region methods manage.
:::

## Asynchronous and batched actor–critic

**A3C** (Mnih et al., 2016) ran many actor–learners in parallel on CPU threads, each with its own environment copy, decorrelating experience without a replay buffer. Its synchronous variant, **A2C**, batches the parallel environments and performs one update per step, which suits GPUs better and performs as well. Both use $n$-step advantages and an **entropy bonus**, $+\beta H(\pi(\cdot\mid s))$, that keeps the policy from becoming deterministic too early.

:::example Why language models use policy gradients
A language model is a policy over tokens, and a completed response receives one scalar reward from a reward model or a verifier. There is no meaningful Q-function to maximise over a vocabulary of 100,000 tokens and a horizon of thousands, but $\nabla\log\pi_\theta$ is exactly what the model's training code already computes. RLHF and reasoning-model training (DE 502) are policy-gradient methods: PPO in the original InstructGPT, and simpler REINFORCE-style variants with group baselines, such as GRPO, since.
:::

## What the lab builds

You compute the exact return of a tabular softmax policy and its exact gradient by the policy gradient theorem, verify it against finite differences, and run gradient ascent to near-optimality. Then you implement discounted returns and GAE, checking the $\lambda = 0$ and $\lambda = 1$ limits, and measure REINFORCE's variance with and without a baseline.
`,
read:[
{min:120,t:"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., chapter 13",u:"http://incompleteideas.net/book/the-book-2nd.html",req:true},
{min:40,t:"Sutton, McAllester, Singh and Mansour, Policy Gradient Methods for Reinforcement Learning with Function Approximation (2000)",u:"https://papers.nips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html",req:true},
{min:45,t:"Schulman, Moritz, Levine, Jordan and Abbeel, High-Dimensional Continuous Control Using Generalized Advantage Estimation (2016)",u:"https://arxiv.org/abs/1506.02438",req:true},
{min:45,t:"Williams, Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning (1992)",u:"https://doi.org/10.1007/BF00992696",req:false},
{min:40,t:"Mnih et al., Asynchronous Methods for Deep Reinforcement Learning (2016)",u:"https://arxiv.org/abs/1602.01783",req:false},
{min:60,t:"Achiam, Spinning Up in Deep RL: Part 3, Intro to Policy Optimization",u:"https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html",req:false}],
ex:[
{t:"num",q:md`What is the one-step TD error with reward 1, $\gamma = 0.99$, $V(s') = 2$ and $V(s) = 2.5$?`,a:0.48,tol:1e-9,why:md`$1 + 1.98 - 2.5 = 0.48$, which is GAE's advantage estimate when $\lambda = 0$.`},
{t:"num",q:md`What is the discounted return from the first step of the reward sequence $(0, 0, 1)$ with $\gamma = 0.9$?`,a:0.81,tol:1e-9,why:md`$0.9^2\times1$.`},
{t:"num",q:md`A softmax policy over two arms has $\pi = (0.5, 0.5)$ and rewards $(1, 3)$. What is $\partial J/\partial\theta_2$, where $J = \sum_a\pi_ar_a$?`,a:0.5,tol:1e-9,why:md`$\pi_2(r_2 - J) = 0.5(3 - 2)$. The gradient raises the logit of every action that beats the average.`},
{t:"mc",q:md`Why does subtracting a baseline $b(s)$ from the return leave the policy gradient unbiased?`,o:[md`$\mathbb E_{a\sim\pi}[\nabla\log\pi(a\mid s)] = 0$, so $\mathbb E[b(s)\nabla\log\pi(a\mid s)] = 0$ for any $b$ that does not depend on $a$`,"Because the baseline is learned","Because the return is unbiased","It does introduce bias, but a small one"],a:0,why:md`The proof below is one line. A baseline that depends on the action would bias the gradient, which is why advantage estimates use state values.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Policy gradient methods can handle continuous action spaces naturally","REINFORCE needs complete episode returns","Actor–critic methods use a learned value function to reduce the variance of the policy gradient","GAE with λ = 1 has the lowest variance","Policy gradients are on-policy: samples must come from the current policy, or be reweighted"],a:[0,1,2,4],why:md`$\lambda = 1$ gives Monte Carlo returns minus a baseline: unbiased but the highest variance. Lower $\lambda$ trades bias for variance.`},
{t:"proof",q:md`Prove that $\mathbb E_{a\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(a)] = 0$ for a distribution over a finite set, and use it to show that $\mathbb E[(G - b)\nabla\log\pi_\theta(a)] = \mathbb E[G\nabla\log\pi_\theta(a)]$ for any constant $b$.`,sol:md`$$\mathbb E_{a\sim\pi_\theta}[\nabla\log\pi_\theta(a)] = \sum_a\pi_\theta(a)\frac{\nabla\pi_\theta(a)}{\pi_\theta(a)} = \nabla\sum_a\pi_\theta(a) = \nabla1 = 0.$$
Then $\mathbb E[(G - b)\nabla\log\pi] = \mathbb E[G\nabla\log\pi] - b\,\mathbb E[\nabla\log\pi] = \mathbb E[G\nabla\log\pi]$. The same argument conditions on the state, so $b$ may depend on $s$. The variance, however, does depend on $b$: a baseline near $\mathbb E[G]$ removes the large common offset, as the lab shows. ∎`}
],
lab:{title:"Lab: the policy gradient theorem, GAE and baselines",pkgs:["numpy"],
prompt:md`1. \`softmax_policy(theta)\` row by row for an \`(S, A)\` table of logits.
2. \`exact_return(P, R, mu0, gamma, theta)\`: $J = \mu_0^\top v_\pi$ for the softmax policy.
3. \`policy_gradient(P, R, mu0, gamma, theta)\`: the exact gradient by the policy gradient theorem for a tabular softmax policy, $\partial J/\partial\theta_{s,a} = d_\pi(s)\,\pi(a\mid s)\,A_\pi(s, a)$, with the discounted state-visitation weights $d_\pi = (I - \gamma P_\pi^\top)^{-1}\mu_0$.
4. \`discounted_returns(rewards, gamma)\`.
5. \`gae(rewards, values, last_value, gamma, lam)\`: generalised advantage estimates for one trajectory, bootstrapping from \`last_value\` after the final step.
6. \`reinforce_bandit_grads(theta, means, n, rng, baseline=0.0)\`: draw \`n\` actions with \`rng.choice\` from the softmax policy, rewards \`means[a] + rng.standard_normal(n)\`, and return the \`(n, K)\` per-sample REINFORCE gradients $(r - b)\nabla_\theta\log\pi(a)$.`,
starter:md`import numpy as np

def softmax_policy(theta):
    pass

def exact_return(P, R, mu0, gamma, theta):
    pass

def policy_gradient(P, R, mu0, gamma, theta):
    pass

def discounted_returns(rewards, gamma):
    pass

def gae(rewards, values, last_value, gamma, lam):
    pass

def reinforce_bandit_grads(theta, means, n, rng, baseline=0.0):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
S, A, g = 5, 3, 0.9
P = rng.random((S, A, S)); P /= P.sum(2, keepdims=True); R = rng.normal(size=(S, A)); mu0 = np.full(S, 1 / S)
th = rng.normal(size=(S, A))
assert np.allclose(softmax_policy(th).sum(1), 1)
G = policy_gradient(P, R, mu0, g, th)
num = np.zeros_like(th)
for s in range(S):
    for a in range(A):
        tp = th.copy(); tp[s, a] += 1e-6; tm = th.copy(); tm[s, a] -= 1e-6
        num[s, a] = (exact_return(P, R, mu0, g, tp) - exact_return(P, R, mu0, g, tm)) / 2e-6
assert np.allclose(G, num, atol=1e-6), "the policy gradient theorem matches finite differences"
t2 = th.copy()
for _ in range(300): t2 = t2 + 2.0 * policy_gradient(P, R, mu0, g, t2)
v = np.zeros(S)
for _ in range(2000): v = (R + g * P @ v).max(1)
assert abs(exact_return(P, R, mu0, g, t2) - mu0 @ v) < 1e-2, "gradient ascent on a tabular softmax policy approaches the optimal return"
assert np.allclose(discounted_returns(np.array([1.0, 0.0, 2.0]), 0.5), [1.5, 1.0, 2.0])
rw = np.array([1.0, 0.0, 2.0, -1.0]); vals = np.array([0.5, 0.2, 1.0, 0.3]); lv = 0.7
d0 = rw + 0.9 * np.append(vals[1:], lv) - vals
assert np.allclose(gae(rw, vals, lv, 0.9, 0.0), d0), "lambda = 0 gives one-step TD errors"
mcr = discounted_returns(np.append(rw[:-1], rw[-1] + 0.9 * lv), 0.9)
assert np.allclose(gae(rw, vals, lv, 0.9, 1.0), mcr - vals), "lambda = 1 gives Monte Carlo returns minus the baseline"
means = np.array([1.0, 2.0, 3.0]) + 5.0; tb = np.array([0.2, -0.1, 0.0])
pi = softmax_policy(tb); true = pi * (means - pi @ means)
g0 = reinforce_bandit_grads(tb, means, 100000, np.random.default_rng(1), 0.0)
gb = reinforce_bandit_grads(tb, means, 100000, np.random.default_rng(2), pi @ means)
assert np.allclose(g0.mean(0), true, atol=0.06) and np.allclose(gb.mean(0), true, atol=0.03), "REINFORCE is unbiased with or without a baseline"
assert g0.var(0).sum() > 5 * gb.var(0).sum(), "and a baseline cuts its variance sharply when rewards have a large offset"
print("all good")
`,
solution:md`import numpy as np

def softmax_policy(theta):
    z = theta - theta.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def exact_return(P, R, mu0, gamma, theta):
    pi = softmax_policy(theta)
    P_pi = np.einsum('sa,sat->st', pi, P)
    r_pi = (pi * R).sum(1)
    v = np.linalg.solve(np.eye(len(r_pi)) - gamma * P_pi, r_pi)
    return float(mu0 @ v)

def policy_gradient(P, R, mu0, gamma, theta):
    pi = softmax_policy(theta)
    S = len(mu0)
    P_pi = np.einsum('sa,sat->st', pi, P)
    r_pi = (pi * R).sum(1)
    v = np.linalg.solve(np.eye(S) - gamma * P_pi, r_pi)
    Q = R + gamma * P @ v
    d = np.linalg.solve((np.eye(S) - gamma * P_pi).T, mu0)
    return d[:, None] * pi * (Q - v[:, None])

def discounted_returns(rewards, gamma):
    G = np.zeros(len(rewards))
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        G[t] = acc
    return G

def gae(rewards, values, last_value, gamma, lam):
    T = len(rewards)
    v_next = np.append(values[1:], last_value)
    delta = rewards + gamma * v_next - values
    adv = np.zeros(T)
    acc = 0.0
    for t in range(T - 1, -1, -1):
        acc = delta[t] + gamma * lam * acc
        adv[t] = acc
    return adv

def reinforce_bandit_grads(theta, means, n, rng, baseline=0.0):
    pi = softmax_policy(theta)
    a = rng.choice(len(pi), size=n, p=pi)
    r = means[a] + rng.standard_normal(n)
    score = np.eye(len(pi))[a] - pi
    return (r - baseline)[:, None] * score
`}},
{id:"rl6",title:"Trust regions, natural gradients and PPO",
brief:md`
## The step-size problem

In supervised learning, a learning rate that is too large wastes a few steps. In policy optimisation it can be catastrophic. The data for the next update is collected by the current policy, so a bad update produces a bad policy, which collects uninformative data, from which recovery may be impossible. Early deep policy-gradient agents often learned steadily and then collapsed in a single update.

The deeper issue is that the gradient is computed in parameter space, but what matters is how much the *policy*, a probability distribution, changes. A small change to one parameter can transform a policy's behaviour, while a large change to another does almost nothing. Step sizes should be measured in the space of distributions.

## The surrogate objective

The **performance difference lemma** (Kakade and Langford, 2002), proved in the exercises, states exactly how a new policy's return compares with the old one's:
$$J(\pi') - J(\pi) = \frac1{1 - \gamma}\mathbb E_{s\sim d_{\pi'}}\mathbb E_{a\sim\pi'}[A_\pi(s, a)].$$
We have samples from $d_\pi$, not $d_{\pi'}$. Replacing one with the other, and reweighting actions by importance ratios, gives the **surrogate objective**
$$L_\pi(\pi') = \mathbb E_{s\sim d_\pi,\,a\sim\pi}\Big[\frac{\pi'(a\mid s)}{\pi(a\mid s)}A_\pi(s, a)\Big],$$
which matches the true improvement to first order at $\pi' = \pi$. Schulman et al. (2015) bounded the error of this approximation by a term proportional to the maximum KL divergence between the policies: improve the surrogate while staying close in KL, and the true return is guaranteed to improve.

## Natural gradients

The KL divergence between nearby distributions is approximately a quadratic form, $\operatorname{KL}(\pi_\theta\,\|\,\pi_{\theta + \Delta})\approx\tfrac12\Delta^\top F\Delta$, where $F$ is the **Fisher information matrix**. Maximising the linearised objective subject to this quadratic constraint gives the **natural gradient** $F^{-1}\nabla J$ (Amari, 1998; Kakade, 2001). It is invariant to reparameterisation: whatever coordinates the policy is written in, the step changes the distribution in the same way.

For a single softmax distribution, the lab finds something striking. The vanilla gradient of expected reward with respect to the logits is $\pi\odot(r - \pi^\top r)$, which vanishes as the policy becomes confident (the softmax saturates). The natural gradient is $r - \bar r$, the centred rewards, independent of the current policy entirely: it never stalls. This is the information-geometric reason natural-gradient methods escape the plateaus that slow vanilla policy gradients.

:::check The softmax Fisher matrix is singular. Why, and why is this harmless?
Adding the same constant to every logit leaves the distribution unchanged, so the all-ones direction has zero Fisher information. Using the pseudo-inverse simply ignores that direction, which does not affect the policy.
:::

## TRPO

**Trust Region Policy Optimization** (Schulman et al., 2015) maximises the surrogate subject to an average KL constraint $\bar{\operatorname{KL}}(\pi_{\text{old}}\,\|\,\pi_\theta)\le\delta$. It computes the natural gradient direction with **conjugate gradients**, using Fisher-vector products so that $F$ is never formed, then runs a **backtracking line search** that halves the step until the KL constraint holds and the surrogate improves. TRPO was reliable on continuous control and Atari, but complex: second-order machinery, awkward with shared actor–critic networks or dropout.

## PPO

**Proximal Policy Optimization** (Schulman et al., 2017) gets most of TRPO's stability with first-order optimisation. With ratio $r_t(\theta) = \pi_\theta(a_t\mid s_t)/\pi_{\text{old}}(a_t\mid s_t)$, it maximises
$$L^{\text{CLIP}}(\theta) = \mathbb E_t\Big[\min\big(r_t\hat A_t,\ \operatorname{clip}(r_t, 1 - \varepsilon, 1 + \varepsilon)\hat A_t\big)\Big].$$
If an action had positive advantage, the objective stops rewarding increases of its probability once the ratio exceeds $1 + \varepsilon$; if negative, once it falls below $1 - \varepsilon$. The min makes it a pessimistic bound: moves in the harmful direction are never clipped away, so the gradient always pulls back from them. Because the objective stays sensible as the policy moves, PPO can safely take several epochs of minibatch SGD on each batch of data, which makes it far more sample-efficient than vanilla policy gradients.

PPO became the default deep RL algorithm, and the first RLHF systems (InstructGPT, the original ChatGPT) used it to fine-tune language models.

:::pitfall PPO is a family of implementation details
Engstrom et al. (2020) found that much of PPO's advantage over TRPO came from code-level choices, not the clipped objective: value-function clipping, reward and observation normalisation, orthogonal initialisation, learning-rate annealing, gradient clipping and advantage normalisation. Huang et al. (2022) catalogued 37 such details. When reproducing results, match the details, and report them.
:::

## Monitoring KL

Clipping does not bound the KL divergence; a policy can drift far through many small clipped updates. Practitioners monitor an estimate of KL between old and new policies and stop the epoch early if it exceeds a threshold. Given samples from $q$ and the ratio $r = p/q$, the obvious estimator $-\log r$ is unbiased but has high variance and is often negative. Schulman's $k_3 = (r - 1) - \log r$ is also unbiased (since $\mathbb E_q[r] = 1$), always non-negative, and lower in variance. It is now widely used, including as the KL penalty in language-model RL. The lab compares all three.

:::example Why clipping helps, in one number
Suppose an action has advantage $+2$ and PPO's update has already raised its probability by 50% (ratio 1.5). The unclipped objective would offer $3$ for pushing further; the clipped one offers $2.4$, a constant, so its gradient is zero. The update stops pushing that action and spends its effort elsewhere.
:::

## What the lab builds

You implement PPO's clipped objective and its gradient, checking it against finite differences and confirming that clipped samples give zero gradient only in the advantageous direction. You compare the three KL estimators on Gaussian samples, compute the softmax Fisher matrix and the natural gradient, and write a TRPO-style backtracking line search under a KL constraint.
`,
read:[
{min:40,t:"Schulman et al., Trust Region Policy Optimization (2015)",u:"https://arxiv.org/abs/1502.05477",req:true},
{min:30,t:"Schulman, Wolski, Dhariwal, Radford and Klimov, Proximal Policy Optimization Algorithms (2017)",u:"https://arxiv.org/abs/1707.06347",req:true},
{min:45,t:"Huang et al., The 37 Implementation Details of Proximal Policy Optimization (2022)",u:"https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/",req:true},
{min:30,t:"Kakade, A Natural Policy Gradient (2001)",u:"https://papers.nips.cc/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html",req:false},
{min:45,t:"Kakade and Langford, Approximately Optimal Approximate Reinforcement Learning (2002)",u:"https://dl.acm.org/doi/10.5555/645531.656005",req:false},
{min:15,t:"Schulman, Approximating KL Divergence (2020)",u:"http://joschu.net/blog/kl-approx.html",req:false},
{min:40,t:"Engstrom et al., Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO (2020)",u:"https://arxiv.org/abs/2005.12729",req:false}],
ex:[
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
lab:{title:"Lab: PPO's clipped objective, KL estimators and the natural gradient",pkgs:["numpy"],
prompt:md`1. \`ppo_clip_objective(logp_new, logp_old, adv, eps=0.2)\`: the mean clipped surrogate.
2. \`ppo_clip_grad(logp_new, logp_old, adv, eps=0.2)\`: its gradient with respect to each \`logp_new\` (an array). A sample contributes $r\hat A/N$ when the unclipped term is the minimum or the ratio lies inside the clip range, and 0 otherwise.
3. \`kl_estimators(logp, logq)\`: for samples $x\sim q$, return the arrays $(k_1, k_2, k_3) = (-\log r,\ \tfrac12(\log r)^2,\ (r - 1) - \log r)$ with $r = p(x)/q(x)$.
4. \`kl_categorical(p, q)\`, \`softmax(z)\`, \`fisher_softmax(pi)\` $= \operatorname{diag}(\pi) - \pi\pi^\top$, and \`natural_gradient(pi, grad)\` using the pseudo-inverse.
5. \`backtracking_step(f, kl, x, direction, max_kl, shrink=0.5, max_iter=20)\`: try steps $1, \tfrac12, \tfrac14, \ldots$ along \`direction\`, returning \`(new_x, step)\` for the first that improves \`f\` and keeps \`kl(x, new_x)\` within \`max_kl\`, or \`(x, 0.0)\` if none does.`,
starter:md`import numpy as np

def ppo_clip_objective(logp_new, logp_old, adv, eps=0.2):
    pass

def ppo_clip_grad(logp_new, logp_old, adv, eps=0.2):
    pass

def kl_estimators(logp, logq):
    pass

def kl_categorical(p, q):
    pass

def softmax(z):
    pass

def fisher_softmax(pi):
    pass

def natural_gradient(pi, grad):
    pass

def backtracking_step(f, kl, x, direction, max_kl, shrink=0.5, max_iter=20):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
lo = rng.normal(size=8); adv = np.array([1.0, -1.0, 2.0, -0.5, 1.0, -2.0, 0.3, -0.3])
ln = lo + np.array([0.0, 0.0, 0.5, -0.5, -0.5, 0.5, 0.1, -0.1])
r = np.exp(ln - lo)
assert np.isclose(ppo_clip_objective(lo, lo, adv), adv.mean()), "at the old policy the objective is the mean advantage"
ref = np.mean(np.minimum(r * adv, np.clip(r, 0.8, 1.2) * adv))
assert np.isclose(ppo_clip_objective(ln, lo, adv), ref)
gr = ppo_clip_grad(ln, lo, adv)
num = np.array([(ppo_clip_objective(ln + 1e-6 * np.eye(8)[i], lo, adv) - ppo_clip_objective(ln - 1e-6 * np.eye(8)[i], lo, adv)) / 2e-6 for i in range(8)])
assert np.allclose(gr, num, atol=1e-6), "the gradient matches finite differences away from the clip boundaries"
assert gr[2] == 0 and gr[3] == 0, "no incentive to move further once the ratio is clipped in the advantageous direction"
assert gr[4] != 0 and gr[5] != 0, "but the pessimistic branch still pulls the policy back when it moved the wrong way"
x = rng.normal(size=200000); logq = -0.5 * x ** 2; logp = -0.5 * (x - 0.3) ** 2
k1, k2, k3 = kl_estimators(logp, logq)
assert abs(k1.mean() - 0.045) < 0.003 and abs(k3.mean() - 0.045) < 0.003, "k1 and k3 are unbiased for KL(q || p) = 0.045"
assert np.all(k3 >= -1e-12) and k3.var() < k1.var(), "k3 is never negative and has lower variance"
assert abs(k2.mean() - 0.045) < 0.005
pi = softmax(np.array([0.5, -0.2, 0.1, 0.0])); rw = np.array([1.0, 3.0, 0.0, 2.0])
grad = pi * (rw - pi @ rw)
F = fisher_softmax(pi)
assert np.allclose(F @ np.ones(4), 0), "the softmax Fisher matrix is singular along the all-ones direction"
assert np.allclose(F @ rw, grad), "the vanilla gradient is F r"
assert np.allclose(natural_gradient(pi, grad), rw - rw.mean()), "so the natural gradient is the centred reward, independent of the current policy"
f = lambda z: softmax(z) @ rw
klf = lambda a, b: kl_categorical(softmax(a), softmax(b))
z0 = np.zeros(4)
z1, s = backtracking_step(f, klf, z0, 10 * (rw - rw.mean()), 0.01)
assert 0 < s < 1 and klf(z0, z1) <= 0.01 and f(z1) > f(z0)
assert klf(z0, z0 + 2 * s * 10 * (rw - rw.mean())) > 0.01, "twice the accepted step would leave the trust region"
print("all good")
`,
solution:md`import numpy as np

def ppo_clip_objective(logp_new, logp_old, adv, eps=0.2):
    r = np.exp(logp_new - logp_old)
    return float(np.mean(np.minimum(r * adv, np.clip(r, 1 - eps, 1 + eps) * adv)))

def ppo_clip_grad(logp_new, logp_old, adv, eps=0.2):
    r = np.exp(logp_new - logp_old)
    unclipped = r * adv <= np.clip(r, 1 - eps, 1 + eps) * adv
    active = unclipped | ((r >= 1 - eps) & (r <= 1 + eps))
    return np.where(active, r * adv, 0.0) / len(adv)

def kl_estimators(logp, logq):
    logr = logp - logq
    r = np.exp(logr)
    return -logr, 0.5 * logr ** 2, (r - 1) - logr

def kl_categorical(p, q):
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def fisher_softmax(pi):
    return np.diag(pi) - np.outer(pi, pi)

def natural_gradient(pi, grad):
    return np.linalg.pinv(fisher_softmax(pi)) @ grad

def backtracking_step(f, kl, x, direction, max_kl, shrink=0.5, max_iter=20):
    f0, step = f(x), 1.0
    for _ in range(max_iter):
        cand = x + step * direction
        if kl(x, cand) <= max_kl and f(cand) > f0:
            return cand, step
        step *= shrink
    return x, 0.0
`}},
{id:"rl7",title:"Planning and models: Dyna, Monte Carlo tree search and AlphaZero",
brief:md`
## Models again

Module 1 planned with a known model; modules 2 to 6 learned without one. Model-free deep RL is general but profligate: DQN needed hundreds of millions of frames. **Model-based** RL learns or is given a model of the environment and uses it to plan, trading computation for experience. The most spectacular results in the field's history, from TD-Gammon's successors to AlphaGo and MuZero, combine learning with search.

## Dyna: learning, planning and acting as one loop

Sutton's **Dyna** architecture (1991) unifies them. After each real step, the agent (1) updates its value function from the real transition, as in Q-learning, (2) updates a model with what it observed, and (3) performs $n$ extra Q-learning updates on transitions *simulated* from the model. Planning and learning are the same operation applied to different sources of experience.

With a deterministic model that simply memorises observed transitions, Dyna-Q on a maze propagates the goal's value backward through the whole explored state space between real steps, so the agent finds a short path in a few episodes rather than dozens. The lab measures this. The cost is computation per real step, and the dependency on the model being right: if the environment changes (a shortcut opens), a memorised model is confidently wrong, which **Dyna-Q+** addresses with a bonus for transitions not tried recently.

:::check Dyna-Q does 50 planning updates per real step. Why does that speed up learning in a maze, where each real step reveals only one transition?
At the start, only the transition into the goal has nonzero reward. Without planning, that value creeps back one state per episode. With planning, the model replays every known transition many times between real steps, so the value propagates back along the whole known path at once.
:::

## Monte Carlo tree search

For games with huge state spaces, planning must focus on the states reachable from the current one. **Monte Carlo tree search** builds a search tree incrementally from the root, by repeating four steps:

1. **Selection.** Descend from the root, at each node choosing a child by a bandit rule that balances exploiting good moves with exploring under-tried ones.
2. **Expansion.** Add a new node when the descent leaves the tree.
3. **Evaluation.** Estimate the new node's value, originally by a random **rollout** to the end of the game.
4. **Backup.** Propagate the result up the path, updating visit counts and value estimates, from each player's perspective in turn.

**UCT** (Kocsis and Szepesvári, 2006) uses UCB1 (module 3) for selection, treating each node as a bandit, and proved convergence to the minimax value. After the simulation budget is spent, the most visited child is played. MCTS needs no evaluation function and no domain knowledge beyond the rules, and it transformed computer Go in 2006–2008 from beginner to strong amateur. The lab runs it on Nim, where it discovers, without being told, the winning strategy that the exercises prove.

## AlphaGo Zero and AlphaZero

**AlphaGo** (2016) beat Lee Sedol with MCTS guided by networks trained partly on human games. **AlphaGo Zero** (Silver et al., 2017) learned from self-play alone and beat it 100–0. Its loop is policy iteration with search:

* A single network outputs a **policy prior** $p(a\mid s)$ and a **value** $v(s)$.
* MCTS replaces rollouts with the value network, and selects moves by **PUCT**:
$$a^* = \arg\max_a\ Q(s, a) + c\,P(s, a)\frac{\sqrt{N(s)}}{1 + N(s, a)},$$
which explores moves the prior favours until visit counts accumulate.
* The search's visit-count distribution is a better policy than the raw prior (**policy improvement**). The network is trained to predict these visit distributions and the eventual game result (**policy evaluation**).

**AlphaZero** (2017) applied the same algorithm, unchanged, to chess and shogi, beating the strongest existing programs after hours of self-play. The conceptual lesson extends well beyond games: search turns a decent policy into a better one, and learning distils the better one back into the network. "Search plus learning" reappears in reasoning models (DE 502), where sampling many solutions and training on the verified ones is the same loop.

:::pitfall Perfect models are rare
AlphaZero's model is the game's rules: exact and free. In robotics, dialogue or markets, a learned model's errors compound over a planning horizon, and a planner will actively seek out states where the model is wrong in its favour, exploiting the model the way a policy exploits a reward. Short horizons, ensembles of models to measure uncertainty, and penalties for leaving the data's support are the usual defences.
:::

## Learned models: MuZero

**MuZero** (Schrittwieser et al., 2020) removed the rules. It learns a model in an abstract latent space that predicts only what planning needs, rewards, values and policies, not observations. Its MCTS runs entirely inside the learned model. It matched AlphaZero in Go, chess and shogi and set a new state of the art on Atari. **Dreamer** (Hafner et al.) instead learns a world model that does predict observations and trains an actor–critic on imagined trajectories, and its third version mastered a wide range of domains with fixed hyperparameters, including collecting diamonds in Minecraft from scratch.

## Offline reinforcement learning

Sometimes no interaction is possible at all: medical treatment records, logged recommendations, driving data. **Offline RL** learns a policy from a fixed dataset. The core difficulty is **distributional shift**: a Q-function trained on the data will extrapolate, often optimistically, for actions the data never tried, and maximisation finds exactly those errors. Methods such as conservative Q-learning penalise values of unseen actions; others constrain the policy to stay near the data's behaviour (Levine et al., 2020, survey the field). The same tension, between improving on the data and trusting estimates only where data exists, is central to RL from human feedback, where the "dataset" is human preference comparisons.

:::example Evaluating RL honestly
Agarwal et al. (2021) showed that many published deep RL improvements disappear under proper statistics: results reported over 3–5 seeds with point estimates are noisy enough that rankings flip. They recommend interquartile means, bootstrap confidence intervals, and performance profiles across tasks. Henderson et al. (2018) showed that even random seeds and codebases can change conclusions. The course project asks you to report this way.
:::

## What the lab builds

You implement Dyna-Q with a memorised model and measure how much planning speeds up learning in a maze, write the PUCT selection rule, and implement UCT with random rollouts for Nim, checking that from every winnable position it finds the move leaving a multiple of four.
`,
read:[
{min:120,t:"Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., chapter 8",u:"http://incompleteideas.net/book/the-book-2nd.html",req:true},
{min:40,t:"Silver et al., Mastering the game of Go without human knowledge (AlphaGo Zero, 2017)",u:"https://doi.org/10.1038/nature24270",req:true},
{min:40,t:"Schrittwieser et al., Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model (MuZero, 2020)",u:"https://arxiv.org/abs/1911.08265",req:true},
{min:30,t:"Kocsis and Szepesvári, Bandit Based Monte-Carlo Planning (2006)",u:"https://doi.org/10.1007/11871842_29",req:false},
{min:30,t:"Silver et al., Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm (AlphaZero, 2017)",u:"https://arxiv.org/abs/1712.01815",req:false},
{min:60,t:"Levine, Kumar, Tucker and Fu, Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems (2020)",u:"https://arxiv.org/abs/2005.01643",req:false},
{min:40,t:"Agarwal et al., Deep Reinforcement Learning at the Edge of the Statistical Precipice (2021)",u:"https://arxiv.org/abs/2108.13264",req:false}],
ex:[
{t:"num",q:md`A PUCT node has $Q = 0.5$, prior $P = 0.2$, visit count $N = 3$, and its parent has 16 visits. With $c = 1.5$, what is its score $Q + cP\sqrt{N_{\text{parent}}}/(1 + N)$?`,a:0.8,tol:1e-9,why:md`$0.5 + 1.5\times0.2\times4/4 = 0.8$.`},
{t:"num",q:md`In Nim where each player removes 1 to 3 stones and taking the last stone wins, how many stones should you take from a pile of 10?`,a:2,tol:0,why:md`Leave a multiple of 4. The exercise proof shows why those positions lose for the player to move.`},
{t:"num",q:md`Dyna-Q performs 50 planning updates per real step. How many Q-value updates does it make over 1,000 real steps?`,a:51000,tol:0,why:md`$1000\times(1 + 50)$. Planning converts computation into sample efficiency.`},
{t:"mc",q:md`What replaced random rollouts in AlphaGo Zero's tree search?`,o:["A learned value network evaluating leaf positions, together with a policy network providing priors for selection","Hand-crafted evaluation functions","Deeper rollouts","Alpha–beta pruning"],a:0,why:md`Search improves the policy (the visit counts are a better policy than the network's prior), and the network is trained toward the search's output and the game result: a policy iteration loop.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["MuZero plans with a learned model that predicts rewards, values and policies, not observations","Errors in a learned model compound over long planning horizons","Offline RL is hard because a learned Q-function can overestimate actions the dataset never tried","UCT applies a bandit algorithm at each node of the search tree","Model-based methods always outperform model-free methods asymptotically"],a:[0,1,2,3],why:md`Model errors can cap asymptotic performance; model-based methods typically win on sample efficiency, not necessarily on final performance.`},
{t:"proof",q:md`In Nim with one pile where a move removes 1, 2 or 3 stones and taking the last stone wins, prove that the player to move loses (against perfect play) exactly when the pile is a multiple of 4.`,sol:md`Induction on the pile size $n$. For $n = 0$ the player to move has already lost (the opponent took the last stone), and 0 is a multiple of 4.

Suppose the claim holds for all piles smaller than $n$. If $n$ is a multiple of 4, every move leaves $n - k$ with $k\in\{1, 2, 3\}$, which is not a multiple of 4, so by induction the opponent wins from there. If $n$ is not a multiple of 4, taking $k = n\bmod4\in\{1, 2, 3\}$ leaves a multiple of 4, a losing position for the opponent. ∎

This is backward induction, dynamic programming on a game tree. MCTS discovers the same answer by sampling, without being told the structure, which is what the lab checks.`}
],
lab:{title:"Lab: Dyna-Q and Monte Carlo tree search",pkgs:["numpy"],
prompt:md`1. \`eps_greedy(q, eps, rng)\` as before.
2. \`dyna_q(step, start, nS, nA, episodes, n_plan, alpha, gamma, eps, rng, max_steps=5000)\`: after each real Q-learning update, record the transition in a deterministic model (a dictionary from \`(s, a)\` to \`(s_next, r, done)\`), then perform \`n_plan\` Q-learning updates on previously seen pairs chosen uniformly with \`rng.integers\`. Return \`(Q, episode_lengths)\`.
3. \`puct_score(Q, N, P, N_parent, c=1.5)\`.
4. \`nim_moves(pile)\` and \`mcts_nim(pile, n_sims, rng, c=1.4)\`: UCT for one-pile Nim (take 1–3, taking the last stone wins). Store visit counts and win totals per pile size from the mover's perspective; try untried moves first, then select by UCB1; expand one new node per simulation and evaluate it with a uniformly random rollout. Return the most-visited move at the root.`,
starter:md`import numpy as np

def eps_greedy(q, eps, rng):
    pass

def dyna_q(step, start, nS, nA, episodes, n_plan, alpha, gamma, eps, rng, max_steps=5000):
    pass

def puct_score(Q, N, P, N_parent, c=1.5):
    pass

def nim_moves(pile):
    pass

def mcts_nim(pile, n_sims, rng, c=1.4):
    pass
`,
tests:md`import numpy as np
ROWS, COLS = 6, 9
WALLS = {(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)}
START, GOAL = 2 * COLS + 0, 0 * COLS + 8
def maze(s, a):
    r, c = divmod(s, COLS); dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][a]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS) or (nr, nc) in WALLS: nr, nc = r, c
    s2 = nr * COLS + nc
    return s2, (1.0 if s2 == GOAL else 0.0), s2 == GOAL
L0 = np.mean([dyna_q(maze, START, 54, 4, 30, 0, 0.1, 0.95, 0.1, np.random.default_rng(i))[1] for i in range(5)], axis=0)
L20 = np.mean([dyna_q(maze, START, 54, 4, 30, 20, 0.1, 0.95, 0.1, np.random.default_rng(i))[1] for i in range(5)], axis=0)
assert L20[1:10].sum() < 0.5 * L0[1:10].sum(), "planning with a learned model makes each real step count for far more"
assert L20[-5:].mean() < 20, "Dyna-Q finds a near-shortest path (14 steps) within a few episodes"
assert np.isclose(puct_score(np.array([0.5]), np.array([3]), np.array([0.2]), 16, 1.5)[0], 0.5 + 1.5 * 0.2 * 4 / 4)
s = puct_score(np.zeros(3), np.zeros(3), np.array([0.6, 0.3, 0.1]), 1)
assert s.argmax() == 0, "with no visits, PUCT follows the prior"
assert nim_moves(2) == [1, 2] and nim_moves(7) == [1, 2, 3]
for pile in (5, 6, 7, 9, 10, 11):
    mv = mcts_nim(pile, 1500, np.random.default_rng(pile))
    assert (pile - mv) % 4 == 0, "MCTS finds the winning move: leave the opponent a multiple of 4"
print("all good")
`,
solution:md`import numpy as np

def eps_greedy(q, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(q)))
    return int(rng.choice(np.flatnonzero(q == q.max())))

def dyna_q(step, start, nS, nA, episodes, n_plan, alpha, gamma, eps, rng, max_steps=5000):
    Q = np.zeros((nS, nA))
    model = {}
    lengths = []
    for _ in range(episodes):
        s = start
        for t in range(1, max_steps + 1):
            a = eps_greedy(Q[s], eps, rng)
            s2, r, done = step(s, a)
            Q[s, a] += alpha * (r + (0 if done else gamma * Q[s2].max()) - Q[s, a])
            model[(s, a)] = (s2, r, done)
            keys = list(model.keys())
            for _ in range(n_plan):
                ps, pa = keys[int(rng.integers(len(keys)))]
                ps2, pr, pd = model[(ps, pa)]
                Q[ps, pa] += alpha * (pr + (0 if pd else gamma * Q[ps2].max()) - Q[ps, pa])
            s = s2
            if done:
                break
        lengths.append(t)
    return Q, np.array(lengths)

def puct_score(Q, N, P, N_parent, c=1.5):
    return Q + c * P * np.sqrt(N_parent) / (1 + N)

def nim_moves(pile):
    return [k for k in (1, 2, 3) if k <= pile]

def mcts_nim(pile, n_sims, rng, c=1.4):
    N, W = {}, {}

    def rollout(p):
        player = 0
        while True:
            p -= int(rng.choice(nim_moves(p)))
            if p == 0:
                return 1.0 if player == 0 else 0.0
            player = 1 - player

    def simulate(p):
        if p == 0:
            return 0.0
        if p not in N:
            N[p] = np.zeros(3)
            W[p] = np.zeros(3)
            m = nim_moves(p)
            k = int(rng.choice(m))
            v = 1.0 if p - k == 0 else 1.0 - rollout(p - k)
            N[p][k - 1] += 1
            W[p][k - 1] += v
            return v
        m = nim_moves(p)
        n = N[p][:len(m)]
        if np.any(n == 0):
            k = int(np.flatnonzero(n == 0)[0]) + 1
        else:
            ucb = W[p][:len(m)] / n + c * np.sqrt(np.log(n.sum()) / n)
            k = int(np.argmax(ucb)) + 1
        v = 1.0 if p - k == 0 else 1.0 - simulate(p - k)
        N[p][k - 1] += 1
        W[p][k - 1] += v
        return v

    for _ in range(n_sims):
        simulate(pile)
    m = nim_moves(pile)
    return int(np.argmax(N[pile][:len(m)])) + 1
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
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
]},
project:{hours:26,title:"From tabular agents to deep RL, reported honestly",
brief:md`Implement, train and evaluate reinforcement learning agents of increasing power, using Gymnasium environments.

**Requirements**

1. **Tabular baseline.** Q-learning and SARSA on FrozenLake (slippery), with value iteration on the known model as ground truth; compare learned and optimal values.
2. **DQN.** Your own implementation with experience replay, a target network and double Q-learning, on CartPole and then LunarLander. Ablate the target network and double Q.
3. **PPO.** Your own implementation with GAE, clipping, value loss, entropy bonus and advantage normalisation, on LunarLander and one continuous-control task (for example HalfCheetah or a Pendulum variant). Follow the "37 implementation details" checklist and say which ones mattered.
4. **Search.** AlphaZero-style MCTS with a small policy–value network for Connect Four (or another small board game), trained by self-play; measure its win rate against your plain MCTS and against random play.
5. **Reporting.** At least five seeds per configuration; report interquartile means with bootstrap confidence intervals and performance profiles (Agarwal et al., 2021), not single best runs.

**Write-up (five pages):** the algorithms, learning curves with uncertainty, the ablations, the self-play results, and what failed along the way.`,
rubric:["Tabular methods validated against dynamic programming","Working DQN with replay, target network and double Q, with ablations","Working PPO with GAE on discrete and continuous tasks","Self-play MCTS agent beating plain MCTS","Multi-seed results with proper uncertainty reporting","Honest write-up, including failures"]}
});
