import sys; sys.path.insert(0,'/tmp/gen')
from common import *
LABDIR[0]='/tmp/pgmlab'
KF="https://mitpress.mit.edu/9780262013192/probabilistic-graphical-models/"
AIMA="https://aima.cs.berkeley.edu/"
PRML="https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/"
CS228="https://ermongroup.github.io/cs228-notes/"
mods=[]
mods.append(r'''{id:"pgm1",title:"Bayesian networks and conditional independence",
brief:md`x`,
'''+reads(
rd(240,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 12 and sections 13.1–13.2 (quantifying uncertainty; Bayesian networks)",AIMA,True),
rd(300,"Koller and Friedman, Probabilistic Graphical Models, ch. 3 (the Bayesian network representation), sections 3.1–3.3",KF,True,"The definitive treatment of d-separation, including the reachability algorithm (algorithm 3.1)."),
rd(90,"Stanford CS228 course notes: introduction and Bayesian networks",CS228,True),
rd(120,"Bishop, Pattern Recognition and Machine Learning, sections 8.1–8.2",PRML,False))+r'''ex:[
{t:"num",q:md`Four binary variables: $A$, $B$ and $C$ have no parents, and $D$ has parents $A$, $B$ and $C$. How many independent parameters does the Bayesian network need?`,a:11,tol:0,why:md`One each for $A$, $B$ and $C$, and $2^3 = 8$ for $D$'s CPT: 11, against $2^4 - 1 = 15$ for the full joint.`},
{t:"mc",q:md`In the collider $X\to Z\leftarrow Y$, with no other edges, what happens to the dependence between $X$ and $Y$ when $Z$ is observed?`,o:["They become dependent, though they were independent","They become independent, though they were dependent","They stay independent","They stay dependent"],a:0,why:md`Explaining away: learning the common effect couples its causes. The same happens if a descendant of $Z$ is observed.`},
{t:"multi",q:md`A network has edges $A\to C$, $B\to C$, $C\to D$ and $A\to E$. Which independence statements hold in every distribution on this graph? Select all that apply.`,o:[md`$A\perp B$`,md`$A\perp B\mid D$`,md`$E\perp B$`,md`$E\perp D\mid A$`,md`$E\perp B\mid C$`],a:[0,2,3],why:md`Observing $D$, a descendant of the collider $C$, opens $A\to C\leftarrow B$. $E\perp B\mid C$ fails because the path $E\leftarrow A\to C\leftarrow B$ has an unobserved fork at $A$ and an observed collider at $C$, so it is open.`},
{t:"num",q:md`In the alarm network, compute $P(b, \neg e, a, j, \neg m)$, using $P(b) = 0.001$, $P(e) = 0.002$, $P(a\mid b, \neg e) = 0.94$, $P(j\mid a) = 0.90$ and $P(m\mid a) = 0.70$. Give it to 3 significant figures.`,a:0.000253292,tol:1e-3,why:md`$0.001\times0.998\times0.94\times0.90\times0.30\approx0.000253$.`},
{t:"mc",q:md`What is the Markov blanket of a node in a Bayesian network?`,o:["Its parents, its children, and its children's other parents","Its parents and its children","All of its ancestors","All the nodes it is d-connected to"],a:0,why:md`Given these, the node is independent of everything else. Children's other parents are included because of explaining away.`},
{t:"proof",q:md`For the chain $X\to Z\to Y$, with $P(x, z, y) = P(x)P(z\mid x)P(y\mid z)$, prove that $X\perp Y\mid Z$.`,sol:md`For any $z$ with $P(z) > 0$,
$$P(x, y\mid z) = \frac{P(x)P(z\mid x)P(y\mid z)}{P(z)} = \frac{P(x, z)}{P(z)}P(y\mid z) = P(x\mid z)P(y\mid z).$$
The conditional joint factorises into the product of the conditional marginals, which is the definition of $X\perp Y\mid Z$. ∎`}
],
'''+lab("Lab: Bayesian networks and d-separation",r'''A network is a dict mapping each variable name to \`(parents, cpt)\`, where \`parents\` is a tuple of names and \`cpt\` maps each tuple of parent values (booleans, in the order of \`parents\`) to $P(\text{variable} = \text{True}\mid\text{parents})$. Root nodes have \`parents = ()\` and \`cpt = {(): p}\`.

1. \`joint_prob(bn, assignment)\`: the probability of a full assignment.
2. \`topo_order(bn)\`: a list of variables with every parent before its children.
3. \`marginal(bn, query, evidence)\`: $P(\text{query} = \text{True}\mid\text{evidence})$ by enumeration.
4. \`d_separated(bn, x, y, given)\`: True if $x$ and $y$ are d-separated by the set \`given\`, using the reachability search from the briefing.''',"pgm1_sol.py","pgm1_test.py",pkgs=())+r'''},''')
mods.append(r'''{id:"pgm2",title:"Exact inference: variable elimination and message passing",
brief:md`x`,
'''+reads(
rd(120,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., section 13.3 (exact inference)",AIMA,True),
rd(360,"Koller and Friedman, Probabilistic Graphical Models, ch. 9 (variable elimination) and sections 10.1–10.2 (clique trees)",KF,True),
rd(90,"Stanford CS228 course notes: variable elimination, belief propagation, junction trees",CS228,True),
rd(150,"Bishop, Pattern Recognition and Machine Learning, section 8.4 (inference in graphical models, the sum-product and max-sum algorithms)",PRML,False))+r'''ex:[
{t:"num",q:md`What is the treewidth of a chain $X_1\to X_2\to\cdots\to X_n$?`,a:1,tol:0,why:md`Eliminating from one end, each step creates a factor over at most two variables, so the largest factor has size 2 and the treewidth is $2 - 1 = 1$.`},
{t:"mc",q:md`With a good elimination order, how does the cost of variable elimination scale?`,o:["Exponentially in the treewidth and linearly in the number of variables","Exponentially in the number of variables regardless of structure","Polynomially in every network","Linearly in the number of edges, regardless of structure"],a:0,why:md`The largest intermediate factor dominates, and its size is exponential in the induced width of the order. Exact inference is #P-hard in general, so no polynomial algorithm is expected.`},
{t:"num",q:md`A Boolean hub variable has 8 Boolean children and no other edges. If you eliminate the hub first, how many entries does the factor you create have before summing out?`,a:512,tol:0,why:md`Every CPT mentions the hub, so the product is over all 9 variables: $2^9 = 512$ entries.`},
{t:"num",q:md`In the alarm network, compute $P(j\mid b)$, the probability that John calls given a burglary. (4 decimal places)`,a:0.849017,tol:2e-4,why:md`$P(a\mid b) = 0.95\times0.002 + 0.94\times0.998 = 0.94002$. Then $P(j\mid b) = 0.94002\times0.90 + 0.05998\times0.05\approx0.8490$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Belief propagation computes exact marginals on tree-structured graphs","Loopy belief propagation always converges to the exact marginals","Finding an optimal elimination order is NP-hard","Hidden variables that are not ancestors of the query or the evidence can be removed before inference","Variable elimination's cost does not depend on the elimination order"],a:[0,2,3],why:md`Loopy BP may fail to converge and is approximate in general. The order changes the size of intermediate factors, which can be the difference between a few operations and an exponential blow-up.`},
{t:"proof",q:md`Let $L$ be a leaf of a Bayesian network (it has no children) that is neither the query nor an evidence variable. Prove that deleting $L$ and its CPT does not change $P(X\mid\mathbf e)$.`,sol:md`$L$ appears in exactly one factor of the joint, its own CPT $P(L\mid\text{pa}_L)$, because it is nobody's parent. Summing it out first,
$$\sum_lP(x, \mathbf e, \mathbf h, l) = \Big(\prod_{i\ne L}P(x_i\mid\text{pa}_i)\Big)\sum_lP(l\mid\text{pa}_L) = \prod_{i\ne L}P(x_i\mid\text{pa}_i),$$
since a conditional distribution sums to 1 for every parent configuration. The result is the joint of the network with $L$ deleted, so every subsequent sum, and hence $P(X\mid\mathbf e)$, is unchanged. Applying this repeatedly removes every hidden variable that has no query or evidence descendant. ∎`}
],
'''+lab("Lab: factors and variable elimination",r'''A factor is a pair \`(scope, table)\`: \`scope\` is a tuple of variable names, and \`table\` maps each tuple of booleans (in scope order) to a number. Networks use the format of module 1.

1. \`cpt_factor(bn, var)\`: the CPT as a factor with scope \`parents + (var,)\`.
2. \`restrict(f, evidence)\`: drop evidence variables from the scope, keeping only consistent rows.
3. \`multiply(f, g)\`: scope is \`f\`'s scope followed by \`g\`'s variables not already in it.
4. \`sum_out(var, f)\`.
5. \`variable_elimination(bn, query, evidence, order=None)\`: $P(\text{query} = \text{True}\mid\text{evidence})$, eliminating hidden variables in \`order\` (default: sorted).
6. \`elim_width(bn, order)\`: the number of variables in the largest product factor created when eliminating \`order\` from the network's CPT scopes (ignore evidence).''',"pgm2_sol.py","pgm2_test.py",pkgs=())+r'''},''')
mods.append(r'''{id:"pgm3",title:"Approximate inference: sampling and MCMC",
brief:md`x`,
'''+reads(
rd(120,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., section 13.4 (approximate inference for Bayesian networks)",AIMA,True),
rd(180,"Bishop, Pattern Recognition and Machine Learning, ch. 11 (sampling methods)",PRML,True),
rd(240,"Koller and Friedman, Probabilistic Graphical Models, ch. 12 (particle-based approximate inference)",KF,False),
rd(90,"Betancourt, A Conceptual Introduction to Hamiltonian Monte Carlo (2017)","https://arxiv.org/abs/1701.02434",False))+r'''ex:[
{t:"num",q:md`Evidence has probability $0.002$. On average, how many prior samples must rejection sampling draw to keep 1,000?`,a:500000,tol:0,why:md`Each sample is kept with probability $P(\mathbf e) = 0.002$, so $1000/0.002 = 500{,}000$.`},
{t:"num",q:md`In the sprinkler network, with evidence Sprinkler = true and WetGrass = true, a likelihood-weighting sample draws Cloudy = false and Rain = false. What is its weight, given $P(s\mid\neg c) = 0.5$ and $P(w\mid s, \neg r) = 0.9$?`,a:0.45,tol:1e-9,why:md`The weight is the product of the evidence probabilities given their sampled parents: $0.5\times0.9 = 0.45$.`},
{t:"mc",q:md`A Markov chain's transition kernel $T$ satisfies detailed balance with respect to $\pi$. What follows?`,o:[md`$\pi$ is a stationary distribution of the chain`,md`The chain converges to $\pi$ from every start, whatever else is true`,md`Successive samples are independent`,md`$\pi$ is uniform`],a:0,why:md`Summing $\pi(x)T(x\to x') = \pi(x')T(x'\to x)$ over $x$ gives $\pi T = \pi$. Convergence additionally needs irreducibility and aperiodicity, and MCMC samples are correlated.`},
{t:"num",q:md`Random-walk Metropolis with a symmetric proposal is at a state of (unnormalised) density 0.2 and proposes one of density 0.05. What is the acceptance probability?`,a:0.25,tol:1e-9,why:md`$\min(1, 0.05/0.2) = 0.25$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Gibbs sampling in a Bayesian network needs only each variable's Markov blanket","Metropolis–Hastings needs the target's normalising constant","Likelihood weighting is a form of importance sampling","A high acceptance rate always indicates a well-tuned random-walk sampler","Running several chains from dispersed starting points helps diagnose non-convergence"],a:[0,2,4],why:md`The normaliser cancels in the acceptance ratio. Very high acceptance usually means tiny steps and slow mixing.`},
{t:"proof",q:md`Metropolis–Hastings proposes $x'\sim q(x'\mid x)$ and accepts with probability $A(x\to x') = \min\big(1, \frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)}\big)$. Prove that its transition kernel satisfies detailed balance with respect to $\pi$ for $x\ne x'$.`,sol:md`For $x\ne x'$ the kernel is $T(x\to x') = q(x'\mid x)A(x\to x')$. Then
$$\pi(x)T(x\to x') = \pi(x)q(x'\mid x)\min\Big(1, \frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)}\Big) = \min\big(\pi(x)q(x'\mid x),\ \pi(x')q(x\mid x')\big).$$
This expression is symmetric in $x$ and $x'$, so it also equals $\pi(x')T(x'\to x)$. (The case $x = x'$ is trivial.) Hence detailed balance holds, and $\pi$ is stationary. ∎`}
],
'''+lab("Lab: rejection sampling, likelihood weighting, Gibbs and Metropolis–Hastings",r'''Networks use the format of module 1. Use \`random.Random(seed)\` for all randomness.

1. \`topo_order(bn)\`, \`p_true(bn, var, assignment)\` and \`prior_sample(bn, rng)\`.
2. \`rejection_sampling(bn, q, ev, n, seed)\`: return \`(estimate, kept)\`.
3. \`likelihood_weighting(bn, q, ev, n, seed)\`: return the estimate of $P(q = \text{True}\mid ev)$.
4. \`gibbs(bn, q, ev, n, seed, burn=1000)\`: start from a prior sample with the evidence imposed, sweep over the non-evidence variables in sorted order, resampling each from its Markov-blanket conditional, and average $[q]$ over the \`n\` sweeps after burn-in.
5. \`metropolis_hastings(logp, x0, step, n, seed)\`: Gaussian random-walk proposals with standard deviation \`step\`. Return \`(samples, acceptance_rate)\`.''',"pgm3_sol.py","pgm3_test.py",pkgs=())+r'''},''')
mods.append(r'''{id:"pgm4",title:"Temporal models: HMMs, Kalman filters and particle filters",
brief:md`x`,
'''+reads(
rd(240,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 14 (probabilistic reasoning over time)",AIMA,True),
rd(150,"Bishop, Pattern Recognition and Machine Learning, ch. 13 (sequential data)",PRML,True),
rd(60,"Kalman, A New Approach to Linear Filtering and Prediction Problems (1960)","https://doi.org/10.1115/1.3662552",False),
rd(180,"Thrun, Burgard and Fox, Probabilistic Robotics, ch. 2–4 (recursive state estimation, Gaussian and nonparametric filters)","http://www.probabilistic-robotics.org/",False))+r'''ex:[
{t:"num",q:md`AIMA's umbrella world: two states (rain, no rain), transitions $P(\text{rain}_t\mid\text{rain}_{t-1}) = 0.7$ and $P(\text{rain}_t\mid\neg\text{rain}_{t-1}) = 0.3$, sensor $P(\text{umbrella}\mid\text{rain}) = 0.9$ and $P(\text{umbrella}\mid\neg\text{rain}) = 0.2$, prior $(0.5, 0.5)$. The umbrella appears on day 1. What is $P(\text{rain}_1\mid u_1)$? (3 decimal places)`,a:0.818182,tol:1e-3,why:md`The prediction is $(0.5, 0.5)$. Updating gives $(0.45, 0.10)$, which normalises to $0.45/0.55\approx0.818$.`},
{t:"num",q:md`A one-dimensional Kalman filter has predicted variance $P^- = 3$ and measurement noise variance $r = 1$. What is the Kalman gain?`,a:0.75,tol:1e-9,why:md`$K = P^-/(P^- + r) = 3/4$.`},
{t:"num",q:md`With the same numbers, what is the posterior variance after the update?`,a:0.75,tol:1e-9,why:md`$(1 - K)P^- = 0.25\times3 = 0.75$, which equals $P^-r/(P^- + r)$, the harmonic combination of the two variances.`},
{t:"mc",q:md`Why does a particle filter resample at every step?`,o:["To stop a few particles from carrying all the weight after many multiplicative updates","To make the particles independent of the observations","To reduce the number of particles","Because the transition model is nonlinear"],a:0,why:md`Without resampling, the weights become degenerate within a few dozen steps and the effective sample size collapses to about 1.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Filtering in an HMM costs O(S²) per time step, independent of t","The forward–backward algorithm is belief propagation on a chain","The Kalman filter's variance recursion depends on the observed data","For linear-Gaussian models, the filtering distribution stays Gaussian","Smoothing can use evidence that arrives after the time being estimated"],a:[0,1,3,4],why:md`The variance update uses only $q$, $r$ and the previous variance, not the measurements, so it can be precomputed.`},
{t:"proof",q:md`Prior $x\sim\mathcal N(\mu^-, P^-)$ and measurement $z\mid x\sim\mathcal N(x, r)$. Show that the posterior is $\mathcal N(\mu, P)$ with $K = P^-/(P^- + r)$, $\mu = \mu^- + K(z - \mu^-)$ and $P = (1 - K)P^-$.`,sol:md`The log-posterior is, up to a constant,
$$-\frac{(x - \mu^-)^2}{2P^-} - \frac{(z - x)^2}{2r},$$
a quadratic in $x$, so the posterior is Gaussian. Its precision is the coefficient of $-x^2/2$:
$$\frac1P = \frac1{P^-} + \frac1r = \frac{P^- + r}{P^-r},\qquad\text{so } P = \frac{P^-r}{P^- + r} = \Big(1 - \frac{P^-}{P^- + r}\Big)P^- = (1 - K)P^-.$$
The mean is the precision-weighted average, from the coefficient of $x$:
$$\mu = P\Big(\frac{\mu^-}{P^-} + \frac zr\Big) = \frac{r\mu^- + P^-z}{P^- + r} = \mu^- + \frac{P^-}{P^- + r}(z - \mu^-) = \mu^- + K(z - \mu^-).$$ ∎`}
],
'''+lab("Lab: forward–backward, Kalman and particle filters",r'''1. \`forward_backward(pi, A, B, obs)\`: \`A[i, j]\` $= P(X_t = j\mid X_{t-1} = i)$ and \`B[j, k]\` $= P(E_t = k\mid X_t = j)$. Return \`(posteriors, loglik)\`: a $T\times S$ array of smoothed marginals and $\log P(e_{1:T})$ in nats. Normalise at every step.
2. \`kalman_1d(zs, q, r, x0, p0)\`: the random-walk model from the briefing. Return arrays of posterior means and variances, one per measurement.
3. \`particle_filter(zs, n, q, r, x0, p0, seed)\`: initialise \`n\` particles from $\mathcal N(x_0, p_0)$ using \`np.random.default_rng(seed)\`; at each step propagate, weight (in log space, subtracting the maximum), record the weighted mean, and resample. Return the array of means.''',"pgm4_sol.py","pgm4_test.py")+r'''},''')
mods.append(r'''{id:"pgm5",title:"Learning: parameters, EM and model selection",
brief:md`x`,
'''+reads(
rd(180,"Bishop, Pattern Recognition and Machine Learning, ch. 9 (mixture models and EM)",PRML,True),
rd(120,"Russell and Norvig, Artificial Intelligence: A Modern Approach, 4th ed., ch. 20 (learning probabilistic models)",AIMA,True),
rd(90,"Dempster, Laird and Rubin, Maximum Likelihood from Incomplete Data via the EM Algorithm (1977)","https://doi.org/10.1111/j.2517-6161.1977.tb01600.x",False),
rd(240,"Koller and Friedman, Probabilistic Graphical Models, ch. 17–19 (parameter estimation, structure learning, partially observed data)",KF,False))+r'''ex:[
{t:"num",q:md`A coin lands heads 3 times in 3 flips. What is the posterior mean of $P(\text{heads})$ under a uniform Beta(1, 1) prior?`,a:0.8,tol:1e-9,why:md`The posterior is Beta(4, 1), with mean $4/5$.`},
{t:"num",q:md`How many free parameters does a one-dimensional Gaussian mixture with 4 components have?`,a:11,tol:0,why:md`4 means, 4 variances and 3 free weights (they sum to 1): $3K - 1 = 11$.`},
{t:"num",q:md`A two-component mixture has equal weights, unit variances and means 0 and 2. What is the responsibility of the first component for the point $x = 0.5$? (4 decimal places)`,a:0.731059,tol:2e-4,why:md`$r_1 = \frac{e^{-0.125}}{e^{-0.125} + e^{-1.125}} = \frac1{1 + e^{-1}}\approx0.7311$.`},
{t:"mc",q:md`What does each iteration of EM guarantee?`,o:["The observed-data log-likelihood does not decrease","The global maximum of the likelihood is reached","The parameters converge in one step","The complete-data likelihood is computed exactly"],a:0,why:md`EM maximises a lower bound that touches the log-likelihood at the current parameters, so the likelihood can only go up. It can still get stuck in local maxima.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["With complete data, a Bayesian network's log-likelihood decomposes into one term per CPT","Laplace smoothing is the posterior mean under a uniform Dirichlet prior","The likelihood of a Gaussian mixture is bounded above","BIC's penalty grows with both the number of parameters and the number of examples","Data alone can always determine the direction of every edge in a Bayesian network"],a:[0,1,3],why:md`Shrinking a component onto one data point drives the mixture likelihood to infinity. Markov-equivalent graphs encode the same independences, so some edge directions cannot be identified from data alone.`},
{t:"proof",q:md`For any distribution $q(z)$, define $\mathcal L(q, \theta) = \sum_zq(z)\log\frac{p(x, z\mid\theta)}{q(z)}$. Prove that $\log p(x\mid\theta) - \mathcal L(q, \theta) = D_{\mathrm{KL}}\big(q(z)\,\|\,p(z\mid x, \theta)\big)$, and conclude that EM never decreases the log-likelihood.`,sol:md`Write $p(x, z\mid\theta) = p(z\mid x, \theta)p(x\mid\theta)$. Then
$$\mathcal L(q, \theta) = \sum_zq(z)\log p(x\mid\theta) + \sum_zq(z)\log\frac{p(z\mid x, \theta)}{q(z)} = \log p(x\mid\theta) - D_{\mathrm{KL}}\big(q\,\|\,p(z\mid x, \theta)\big).$$
Rearranging gives the identity.

EM: the E-step sets $q = p(z\mid x, \theta^{\text{old}})$, making the divergence zero, so $\mathcal L(q, \theta^{\text{old}}) = \log p(x\mid\theta^{\text{old}})$. The M-step chooses $\theta^{\text{new}}$ with $\mathcal L(q, \theta^{\text{new}})\ge\mathcal L(q, \theta^{\text{old}})$. Since the divergence is non-negative (Gibbs' inequality),
$$\log p(x\mid\theta^{\text{new}})\ge\mathcal L(q, \theta^{\text{new}})\ge\mathcal L(q, \theta^{\text{old}}) = \log p(x\mid\theta^{\text{old}}).$$ ∎`}
],
'''+lab("Lab: Dirichlet smoothing, EM for Gaussian mixtures and BIC",r'''1. \`dirichlet_posterior_mean(counts, alpha)\`: the posterior mean under a symmetric Dirichlet prior with parameter \`alpha\`.
2. \`gmm_loglik(x, w, mu, var)\`: the log-likelihood of 1-D data under a mixture, computed with log-sum-exp.
3. \`em_gmm(x, k, iters=200, seed=0)\`: initialise means with \`np.random.default_rng(seed).choice(x, k, replace=False)\`, variances at the data variance and uniform weights. Run \`iters\` EM iterations (floor variances at \`1e-6\`). Return \`(w, mu, var, history)\` where \`history\` holds the log-likelihood before the first iteration and after each one.
4. \`bic(loglik, n_params, n)\`.''',"pgm5_sol.py","pgm5_test.py")+r'''},''')
mods.append(r'''{id:"pgm6",title:"Markov networks and variational inference",
brief:md`x`,
'''+reads(
rd(180,"Koller and Friedman, Probabilistic Graphical Models, ch. 4 (undirected graphical models)",KF,True),
rd(90,"Blei, Kucukelbir and McAuliffe, Variational Inference: A Review for Statisticians (2017)","https://arxiv.org/abs/1601.00670",True),
rd(120,"Bishop, Pattern Recognition and Machine Learning, section 8.3 and ch. 10 (Markov random fields; approximate inference)",PRML,True),
rd(180,"Wainwright and Jordan, Graphical Models, Exponential Families, and Variational Inference, ch. 4–5","https://people.eecs.berkeley.edu/~wainwrig/Papers/WaiJor08_FTML.pdf",False,"Belief propagation as the Bethe approximation, and mean field as a nonconvex inner approximation."))+r'''ex:[
{t:"num",q:md`An Ising model has 9 spins, $J = 0$ and $h = 0$. What is $\log Z$ in nats? (3 decimal places)`,a:6.238325,tol:1e-3,why:md`Every configuration has weight 1, so $Z = 2^9$ and $\log Z = 9\ln2\approx6.238$.`},
{t:"num",q:md`With $J = 0$ and field $h = 0.5$, what is the mean-field (and exact) magnetisation of each spin? (4 decimal places)`,a:0.462117,tol:2e-4,why:md`$\tanh(0.5)\approx0.4621$. Without couplings the model factorises, so mean field is exact.`},
{t:"mc",q:md`What does the Hammersley–Clifford theorem say?`,o:["A strictly positive distribution factorises over the cliques of an undirected graph if and only if it satisfies that graph's separation independences","Every directed graph can be converted to an undirected graph with the same independences","Loopy belief propagation converges on graphs with one cycle","The partition function of a Markov network is always tractable"],a:0,why:md`It links the factorisation and independence views of Markov networks, for positive distributions.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Mean-field variational inference gives a lower bound on log Z","Mean field tends to underestimate posterior variances","A collider X → Z ← Y can be represented exactly by an undirected graph on X, Y, Z","The ELBO equals log Z minus the KL divergence from q to p","Computing the partition function of a general Markov network is easy"],a:[0,1,3],why:md`Any undirected graph that makes $X$ and $Y$ marginally independent cannot also make them dependent given $Z$. Computing $Z$ is #P-hard in general.`},
{t:"num",q:md`How many terms does the brute-force sum for $Z$ have on a $4\times4$ Ising grid?`,a:65536,tol:0,why:md`$2^{16} = 65{,}536$. On a $30\times30$ grid it would be $2^{900}$.`},
{t:"proof",q:md`Let $p(x) = \exp(\theta(x))/Z$. Prove that for every distribution $q$ on the same space, $\log Z\ge\mathbb E_q[\theta(X)] + H(q)$, with equality if and only if $q = p$.`,sol:md`Using $\log p(x) = \theta(x) - \log Z$,
$$D_{\mathrm{KL}}(q\,\|\,p) = \mathbb E_q[\log q(X) - \log p(X)] = -H(q) - \mathbb E_q[\theta(X)] + \log Z.$$
By Gibbs' inequality the left side is non-negative, with equality if and only if $q = p$. Rearranging gives $\log Z\ge\mathbb E_q[\theta(X)] + H(q)$, with equality exactly when $q = p$. ∎`}
],
'''+lab("Lab: the Ising model, exactly and by mean field",r'''Spins live on an $n\times n$ grid, indexed row by row, with values $\pm1$, and $p(s)\propto\exp\big(J\sum_{(i,j)\in E}s_is_j + h\sum_is_i\big)$.

1. \`grid_edges(n)\`: the list of horizontal and vertical neighbour pairs \`(i, j)\`.
2. \`ising_exact(J, h, n)\`: return \`(logZ, marginals)\` by enumerating all $2^{n^2}$ configurations, where \`marginals[i]\` $= \mathbb E[s_i]$.
3. \`mean_field(J, h, n, iters=500, init=None)\`: sequential updates $m_i\leftarrow\tanh(h + J\sum_{j\in N(i)}m_j)$, starting from 0.1 everywhere unless \`init\` is given.
4. \`mf_elbo(J, h, n, m)\`: the mean-field lower bound on $\log Z$ from the briefing, in nats.''',"pgm6_sol.py","pgm6_test.py")+r'''},''')
mods.append(r'''{id:"pgm7",title:"Causal inference: interventions and confounding",
brief:md`x`,
'''+reads(
rd(300,"Hernán and Robins, Causal Inference: What If, ch. 1–7 (free)","https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/",True,"Potential outcomes, randomisation, standardisation and inverse probability weighting, and causal diagrams."),
rd(180,"Pearl, Glymour and Jewell, Causal Inference in Statistics: A Primer, ch. 1–3","https://bayes.cs.ucla.edu/PRIMER/",True,"The do-operator, the backdoor criterion and the adjustment formula, briefly and clearly."),
rd(240,"Pearl, Causality, 2nd ed., ch. 3 (causal diagrams and the identification of causal effects)","https://bayes.cs.ucla.edu/BOOK-2K/",False),
rd(45,"Caruana et al., Intelligible Models for HealthCare: Predicting Pneumonia Risk and Hospital 30-day Readmission (2015)","https://doi.org/10.1145/2783258.2788613",False,"The asthma example: a correlation a model learned that would have been dangerous to act on."))+r'''ex:[
{t:"num",q:md`On the kidney stone data in the briefing, what is the backdoor-adjusted causal effect of treatment A over B on the success rate? (3 decimal places, as a proportion)`,a:0.053671,tol:1e-3,why:md`Weight each stratum by its share of all 700 patients: $\frac{357}{700}(0.931 - 0.867) + \frac{343}{700}(0.730 - 0.688)\approx0.054$, although the naive comparison favours B by about 0.046.`},
{t:"mc",q:md`In the graph $T\to M\to Y$, $T\leftarrow Z\to Y$, which set should you adjust for to estimate the effect of $T$ on $Y$?`,o:[md`$\{Z\}$`,md`$\{M\}$`,md`$\{Z, M\}$`,"No adjustment is needed"],a:0,why:md`$Z$ blocks the only backdoor path. $M$ is a mediator, a descendant of $T$, and adjusting for it would remove part of the effect.`},
{t:"num",q:md`In inverse propensity weighting, a treated unit has propensity score $e(z) = 0.8$. What weight does it receive?`,a:1.25,tol:1e-9,why:md`$1/e(z) = 1.25$. Units that were unlikely to be treated but were get large weights, because each stands in for many similar untreated units.`},
{t:"mc",q:md`$T$ has no effect on $Y$, and $C$ is caused by both. What happens if you estimate the effect of $T$ on $Y$ by stratifying on $C$?`,o:["You can find a spurious effect, because conditioning on a collider opens a path between T and Y","You get the correct answer, zero","You remove confounding","The estimate becomes undefined"],a:0,why:md`Conditioning on a common effect creates dependence between its causes, Berkson's paradox.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`$P(y\mid do(t))$ equals $P(y\mid t)$ when there is no confounding path between $T$ and $Y$`,"Randomised assignment of treatment removes every backdoor path into T","Adjusting for more covariates always reduces bias","Instrumental variables can identify effects when confounders are unobserved","Activation patching in interpretability is a do-intervention on a model's internal variables"],a:[0,1,3,4],why:md`Adjusting for mediators or colliders can introduce bias.`},
{t:"proof",q:md`In the causal graph $Z\to T$, $Z\to Y$, $T\to Y$, the joint factorises as $P(z)P(t\mid z)P(y\mid t, z)$, and $do(T = t)$ replaces $P(t\mid z)$ with a point mass at $t$. Prove the adjustment formula $P(y\mid do(t)) = \sum_zP(y\mid t, z)P(z)$, and show that it differs from $P(y\mid t) = \sum_zP(y\mid t, z)P(z\mid t)$ unless $P(z\mid t) = P(z)$.`,sol:md`Under the intervention the joint over $(Z, Y)$ with $T$ fixed at $t$ is the truncated factorisation $P(z)P(y\mid t, z)$. Marginalising over $z$,
$$P(y\mid do(t)) = \sum_zP(z)P(y\mid t, z).$$
For ordinary conditioning, the law of total probability gives
$$P(y\mid t) = \sum_zP(y\mid t, z)P(z\mid t).$$
The two sums use different weights on the strata: $P(z)$ for the intervention, $P(z\mid t)$ for observation. They agree for every $y$ when $P(z\mid t) = P(z)$, that is, when $T$ is independent of $Z$, as under randomisation. When the treatment choice depends on $Z$ and the stratum-specific outcomes differ, they generally disagree, which is confounding. ∎`}
],
'''+lab("Lab: Simpson's paradox, backdoor adjustment and colliders",r'''All inputs are 1-D arrays of equal length: binary treatment \`t\`, binary outcome \`y\`, and a discrete variable \`z\` taking any number of values.

1. \`naive_effect(t, y)\`: $\mathbb E[Y\mid T = 1] - \mathbb E[Y\mid T = 0]$.
2. \`backdoor_effect(t, y, z)\`: $\sum_zP(z)\big(\mathbb E[Y\mid T = 1, z] - \mathbb E[Y\mid T = 0, z]\big)$.
3. \`ipw_effect(t, y, z)\`: inverse propensity weighting, with $e(z)$ estimated as the fraction treated within each stratum of $z$.''',"pgm7_sol.py","pgm7_test.py")+r'''},''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`How many independent parameters does the CPT of a Boolean variable with three Boolean parents have?`,a:8,tol:0,why:md`One probability for each of the $2^3$ parent configurations.`},
{t:"num",q:md`In the alarm network, $P(e\mid j, m)$ is about what? (3 decimal places)`,a:0.176067,tol:1e-3,why:md`Variable elimination, or enumeration, gives about 0.176: an earthquake is a less likely explanation than a burglary because the alarm is less sensitive to earthquakes.`},
{t:"mc",q:md`$X\to Z\leftarrow Y$ and $Z\to W$. Which statement is true?`,o:[md`$X$ and $Y$ are independent, but dependent given $W$`,md`$X$ and $Y$ are dependent, but independent given $W$`,md`$X$ and $Y$ are independent given $W$`,md`$W$ blocks the path between $X$ and $Y$`],a:0,why:md`Observing a descendant of a collider opens the path through it.`},
{t:"num",q:md`Continue the umbrella world: after $P(\text{rain}_1\mid u_1)\approx0.818$, the umbrella appears again on day 2. What is $P(\text{rain}_2\mid u_1, u_2)$? (3 decimal places)`,a:0.883,tol:2e-3,why:md`Predict: $0.818\times0.7 + 0.182\times0.3\approx0.627$. Update: $0.627\times0.9 = 0.564$ against $0.373\times0.2 = 0.075$, giving about $0.883$.`},
{t:"num",q:md`What is BIC's penalty term for a model with 5 parameters fitted to 1,000 examples? (2 decimal places)`,a:34.538776,tol:0.01,why:md`$d\ln N = 5\ln1000\approx34.54$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Exact inference in general Bayesian networks is #P-hard","Likelihood weighting samples the evidence variables from their CPTs","Gibbs sampling resamples each variable from its conditional given its Markov blanket","The Kalman filter is exact for linear-Gaussian models","Mean-field variational inference minimises the forward KL divergence from p to q"],a:[0,2,3],why:md`Likelihood weighting clamps the evidence and weights by its probability. Mean field minimises the reverse divergence from $q$ to $p$.`},
{t:"num",q:md`$P(z = 1) = 0.3$. Within $z = 0$, outcomes average 0.6 treated and 0.5 untreated; within $z = 1$, 0.9 treated and 0.6 untreated. If $z$ is the only confounder, what is the average treatment effect?`,a:0.16,tol:1e-9,why:md`$0.7\times0.1 + 0.3\times0.3 = 0.16$.`},
{t:"proof",q:md`$X$ and $Y$ are independent fair bits, and $Z = X\oplus Y$ (exclusive or). Show that $X$ and $Z$ are independent, but $X$ and $Y$ are dependent given $Z$. Which pattern of module 1 does this illustrate?`,sol:md`$P(Z = 1\mid X = x) = P(Y = 1 - x) = \tfrac12$ for both values of $x$, so $Z$ is a fair bit independent of $X$.

Given $Z = z$, $Y = X\oplus z$ is determined by $X$. So $P(Y = 1\mid X = 1, Z = 0) = 1$, while $P(Y = 1\mid Z = 0) = \tfrac12$. Hence $X$ and $Y$ are dependent given $Z$, although they are marginally independent.

This is a collider, $X\to Z\leftarrow Y$, in its most extreme form: observing the common effect couples the causes completely. (It also shows that pairwise independence does not imply mutual independence: $X$, $Y$ and $Z$ are pairwise independent but not jointly independent.) ∎`}
]},'''
project=r'''project:{hours:14,title:"A part-of-speech tagger from hidden Markov models",
brief:md`Build, train and evaluate a hidden Markov model tagger, then see how far unsupervised learning gets without labels.

**Data.** The English Web Treebank from Universal Dependencies (free), using its standard train, development and test splits and the universal part-of-speech tags.

**Requirements**

1. **Supervised HMM.** Estimate transition and emission probabilities by counting, with Dirichlet smoothing whose strength you choose on the development set. Handle unknown words with suffix and capitalisation features, or a special unknown-word class.
2. **Decoding.** Implement Viterbi (DE 203) and posterior decoding with forward–backward (module 4), in log space or with scaling. Report token accuracy and accuracy on unknown words for both, with bootstrap confidence intervals (DE 201).
3. **Baselines.** Compare with the most-frequent-tag baseline and with a logistic-regression or CRF tagger using context features (you may use a library for this one).
4. **Unsupervised learning.** Train an HMM with Baum–Welch (EM, module 5) on the training text **without tags**, from several random initialisations. Map induced states to tags by many-to-one matching, and report accuracy and the log-likelihood curve for each run. Discuss why maximum likelihood does not recover the linguists' tags.
5. **Analysis.** Show a confusion matrix, and five sentences where the model fails, with an explanation of each failure in terms of the model's independence assumptions.

**Write-up (three pages):** the model, smoothing choices, a results table with uncertainty, the unsupervised experiments, and the error analysis.`,
rubric:["Supervised HMM with tuned Dirichlet smoothing and unknown-word handling","Viterbi and posterior decoding, numerically stable, both evaluated","Baselines and confidence intervals reported","Baum–Welch from several starts, with log-likelihood curves","Error analysis linked to the HMM's independence assumptions","Clear, honest write-up"]}
});'''
head=r'''DE.course({
id:"pgm",code:"DE 302",zone:3,order:2,title:"Probabilistic Reasoning",
tagline:"Bayesian networks and Markov networks, exact and approximate inference, temporal models, learning with hidden variables, and causal inference.",
modeled:[["Stanford CS228 Probabilistic Graphical Models","https://ermongroup.github.io/cs228-notes/"],["CMU 10-708 Probabilistic Graphical Models","https://www.cs.cmu.edu/~epxing/Class/10708/"]],
texts:[["Koller and Friedman, Probabilistic Graphical Models (MIT Press)","https://mitpress.mit.edu/9780262013192/probabilistic-graphical-models/"],["Bishop, Pattern Recognition and Machine Learning (free PDF)","https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/"],["Hernán and Robins, Causal Inference: What If (free)","https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/"]],
prereq:["prob","info"],
intro:md`An intelligent system must act on incomplete, noisy information. This course teaches the mathematics of doing that well: representing uncertainty compactly with graphs, computing posteriors exactly when the structure allows and approximately when it doesn't, tracking hidden states through time, learning models with hidden variables, and telling correlation from causation.

It follows Stanford's CS228 and Koller and Friedman's *Probabilistic Graphical Models*, with AIMA and Bishop as companions and Hernán and Robins for causality. These ideas are the foundations of the variational autoencoders and diffusion models of the Abyssal zone, of Bayesian deep learning, of robot localisation, and of the causal interventions used in interpretability research.

**Format.** Seven modules, each with a lab tested against exact answers: d-separation, variable elimination, four Monte Carlo methods, three filters, EM, mean-field inference on the Ising model, and causal adjustment.`,
modules:[
'''
assemble(head,mods,exam,project,'/home/user/deepend/content/3-2-pgm.js')
