DE.course({
id:"theory",code:"DE 507",zone:5,order:7,title:"Theory of Deep Learning",
tagline:"Why over-parameterised networks generalise, train and initialise the way they do: Rademacher and PAC-Bayes bounds, the neural tangent kernel, implicit bias and double descent, optimisation beyond convexity, and signal propagation.",
modeled:[["Stanford STATS 214 / CS 229M, Machine Learning Theory","https://web.stanford.edu/class/stats214/"],["Telgarsky, Deep Learning Theory lecture notes","https://mjt.cs.illinois.edu/dlt/"]],
texts:[["Bach, Learning Theory from First Principles (2024, free)","https://www.di.ens.fr/~fbach/ltfp_book.pdf"],["Roberts, Yaida and Hanin, The Principles of Deep Learning Theory (2021, free)","https://arxiv.org/abs/2106.10165"]],
prereq:["ml","dl"],
intro:md`Classical learning theory predicts that a model with far more parameters than training examples should overfit, yet deep networks with millions of parameters generalise. Classical optimisation theory predicts that gradient descent on a non-convex loss should get stuck, and that a learning rate above $2/L$ should diverge, yet networks train reliably at exactly such rates. This course takes those contradictions seriously and works through the theories that have been built to resolve them, each with its own successes and failures.

It starts where DE 303 stopped: concentration inequalities and Rademacher complexity, and why uniform bounds become vacuous for networks that can fit random labels. It then computes a non-vacuous PAC-Bayes bound, derives the neural tangent kernel and tests lazy training against a real network, shows how gradient descent's implicit bias selects minimum-norm and maximum-margin solutions and produces double descent, proves convergence without convexity under the Polyak–Łojasiewicz condition, and finishes with the mean-field theory of signal propagation that explains why initialisation schemes work.

It follows Stanford's STATS 214 and Telgarsky's deep learning theory notes, with Bach's and Roberts, Yaida and Hanin's books as texts. It assumes DE 303 and DE 401.

**Format.** Six modules. Each lab checks a theorem numerically: Rademacher bounds against Monte Carlo, a PAC-Bayes bound below 30% for a 50-parameter classifier, the analytic NTK against a width-20,000 network, logistic gradient descent's slow drift to the max-margin direction, momentum's square-root speed-up, and the edge of chaos found by bisection.`,
modules:[
{id:"lt1",title:"Concentration, Rademacher complexity and the generalisation puzzle",
brief:md`
## The puzzle

Statistical learning theory answers one question: when does low error on the training set imply low error on new data? The classical answer bounds the **generalisation gap**, the difference between true risk $L(h)$ and empirical risk $\hat L(h)$, uniformly over a hypothesis class $\mathcal H$: if the bound holds for every $h$ at once, it holds for whatever the learner picks. DE 303 derived such bounds from VC dimension. This module rebuilds them from two sharper tools, concentration of measure and Rademacher complexity, and then confronts them with the fact that deep networks break them.

## Concentration

A sample mean of bounded independent variables concentrates around its expectation exponentially fast. **Hoeffding's inequality** says that for variables in $[a, b]$,
$$P(\bar X - \mu\ge t)\le\exp\Big(-\frac{2nt^2}{(b - a)^2}\Big).$$
**McDiarmid's inequality** generalises it to any function $g(X_1, \ldots, X_n)$ of independent variables whose value changes by at most $c_i$ when the $i$-th argument changes: $P(g - Eg\ge t)\le\exp(-2t^2/\sum_ic_i^2)$. The sample mean has $c_i = 1/n$, recovering Hoeffding. The power of McDiarmid is that the function can be complicated, for instance the worst-case gap $\sup_h(L(h) - \hat L(h))$, which changes by at most $1/n$ when one example is replaced. So the supremum concentrates around its expectation, and the whole problem reduces to bounding that expectation.

The phenomenon has a geometric face that Vershynin's book develops: in high dimensions, Lipschitz functions of many independent variables are nearly constant. Physicists know it as the reason thermodynamics works; a gas of $10^{23}$ molecules has a sharply defined pressure.

## Rademacher complexity

**Symmetrisation** replaces the unknown true risk with a second, "ghost" sample and then introduces random signs $\sigma_i\in\{\pm1\}$, giving
$$E\Big[\sup_h\big(L(h) - \hat L(h)\big)\Big]\le2\,\mathfrak R_n(\mathcal H),\qquad\hat{\mathfrak R}(\mathcal H) = E_\sigma\Big[\sup_h\frac1n\sum_i\sigma_ih(x_i)\Big].$$
The **empirical Rademacher complexity** measures how well the class can correlate with pure noise on the actual sample. It is data-dependent, which is its advantage over VC dimension, and it has clean structural rules: it is unchanged by taking convex hulls, and Talagrand's contraction lemma lets a Lipschitz loss be peeled off. Combining symmetrisation with McDiarmid gives, with probability at least $1 - \delta$, for every $h$:
$$L(h)\le\hat L(h) + 2\mathfrak R_n(\mathcal H) + \sqrt{\frac{\ln(1/\delta)}{2n}}.$$

Two cases have closed forms that the lab verifies. For linear predictors with $\lVert w\rVert\le B$ the supremum is $B\lVert\sum_i\sigma_ix_i\rVert/n$, and Jensen's inequality bounds its expectation by $B\sqrt{\sum_i\lVert x_i\rVert^2}/n$, the proof in this module. The bound depends on the weight norm and not on the dimension, which is the founding idea of **norm-based capacity**. For a finite class, **Massart's lemma** gives $\max_a\lVert a\rVert\sqrt{2\ln|A|}/n$; combined with Sauer's lemma, it recovers VC bounds.

:::example Margins
For a classifier with margin $\gamma$ on normalised data, the ramp loss is $1/\gamma$-Lipschitz, so contraction turns a Rademacher bound on linear functions into $\hat L_\gamma + 2BR/(\gamma\sqrt n) + \ldots$ for the 0-1 error. Large margins buy generalisation regardless of dimension, which is the theory behind support vector machines. Bartlett, Foster and Telgarsky extended the argument to networks, with capacity measured by products of spectral norms across layers divided by the margin.
:::

## Rethinking generalisation

Zhang et al. (2017) ran a simple experiment. Standard convolutional networks, trained on CIFAR-10 with every label replaced by a random one, reached zero training error, barely more slowly than on the true labels. On the true labels the same networks generalise well. The consequence is stark: the empirical Rademacher complexity of the class these networks realise, on this very data, is close to its maximum. Any bound of the form training error plus a capacity term that depends only on the class must be vacuous. Whatever explains generalisation must involve the data and the algorithm, not just the architecture.

Margin bounds escape this in principle, because the networks fitted to random labels have much smaller normalised margins. In practice their numerical values are still far above 1 for real networks, and Jiang et al. found that many such measures correlate poorly, even negatively, with actual generalisation across hyperparameter changes. Nagarajan and Kolter went further and constructed settings in which any two-sided uniform convergence bound is provably vacuous even though the learner generalises.

:::pitfall Vacuous is not wrong
A bound of 340% error is a true statement. The problem is not correctness but explanatory power: a vacuous bound cannot distinguish a network that generalises from one that memorises. The rest of the course looks for statements that can.
:::

## The lab

You will implement Hoeffding's and McDiarmid's bounds and compare them with simulation, estimate Rademacher complexities by Monte Carlo for linear and finite classes, check them against the closed-form and Massart bounds, and assemble the full generalisation bound.
`,
read:[
{min:90,t:"Shalev-Shwartz and Ben-David, Understanding Machine Learning, chapters 26 and 28 (2014, free)",u:"https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/",req:true},
{min:60,t:"Bartlett and Mendelson, Rademacher and Gaussian Complexities: Risk Bounds and Structural Results (JMLR 2002)",u:"https://www.jmlr.org/papers/v3/bartlett02a.html",req:true},
{min:30,t:"Zhang, Bengio, Hardt, Recht and Vinyals, Understanding Deep Learning Requires Rethinking Generalization (2017)",u:"https://arxiv.org/abs/1611.03530",req:true},
{min:45,t:"Bartlett, Foster and Telgarsky, Spectrally-Normalized Margin Bounds for Neural Networks (2017)",u:"https://arxiv.org/abs/1706.08498",req:false},
{min:40,t:"Neyshabur, Bhojanapalli, McAllester and Srebro, Exploring Generalization in Deep Learning (2017)",u:"https://arxiv.org/abs/1706.08947",req:false},
{min:90,t:"Vershynin, High-Dimensional Probability, chapter 2 (2018, free)",u:"https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html",req:false}],
ex:[
{t:"num",q:md`Samples lie in $[0, 1]$. Using the two-sided Hoeffding bound $2e^{-2nt^2}$, how many samples guarantee that the sample mean is within 0.05 of the true mean with probability at least 0.99?`,a:1060,tol:0,why:md`Solve $2e^{-2n(0.05)^2}\le0.01$: $n\ge\ln(200)/0.005 = 1059.7$, so 1060. The rate $1/\sqrt n$ is the price of every guarantee in this course.`},
{t:"num",q:md`A class realises 1024 distinct sign patterns on a sample of size 100. What is Massart's bound $\sqrt{2\ln|A|/n}$ on its empirical Rademacher complexity? (4 decimal places)`,a:0.372330,tol:2e-4,why:md`$\sqrt{2\ln1024/100}$. Only the logarithm of the number of behaviours matters, which is how VC dimension enters through Sauer's lemma.`},
{t:"num",q:md`Linear predictors with $\lVert w\rVert\le2$ act on inputs with $\lVert x\rVert\le1$. What is the bound $BR/\sqrt n$ on the Rademacher complexity for $n = 400$?`,a:0.1,tol:1e-9,why:md`$2\times1/20$. The bound depends on the norm of the weights, not on the dimension: a norm-based capacity measure.`},
{t:"mc",q:md`Zhang et al. trained standard image networks on CIFAR-10 with the labels replaced by random ones. What did they find, and why does it matter for theory?`,o:["The networks fitted the random labels perfectly, so the hypothesis class has near-maximal Rademacher complexity on that data and any uniform bound over it must be vacuous; the explanation of generalisation must depend on the data and the algorithm","The networks could not fit random labels, confirming that their capacity is small","Training on random labels was as fast as on true labels and gave good test accuracy","Random labels improved generalisation through implicit regularisation"],a:0,why:md`A class that can fit noise has Rademacher complexity near its maximum, so a bound of the form training error plus complexity says nothing. Later modules look at bounds that depend on the trained weights (PAC-Bayes) and on the optimiser (implicit bias).`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["McDiarmid's inequality applies to any function of independent variables whose value changes by at most c_i when the i-th variable changes","Symmetrisation bounds the expected worst-case generalisation gap by twice the Rademacher complexity","The Rademacher complexity of a class equals that of its convex hull","Spectrally normalised margin bounds grow with the number of parameters, like VC bounds","Uniform convergence bounds can be vacuous even when the trained model generalises well"],a:[0,1,2,4],why:md`Margin bounds depend on products of spectral norms and margins, not on parameter count, though they remain loose in practice. Nagarajan and Kolter (2019) argued that some uniform-convergence bounds cannot explain deep learning in principle.`},
{t:"proof",q:md`Let $\mathcal F = \{x\mapsto w^\top x : \lVert w\rVert_2\le B\}$ and fix points $x_1, \ldots, x_n$. Prove that the empirical Rademacher complexity satisfies
$$\hat{\mathfrak R}(\mathcal F) = E_\sigma\Big[\sup_{f\in\mathcal F}\frac1n\sum_i\sigma_if(x_i)\Big]\le\frac Bn\sqrt{\sum_i\lVert x_i\rVert^2}.$$`,sol:md`For a fixed $\sigma$, $\sup_{\lVert w\rVert\le B}w^\top\big(\sum_i\sigma_ix_i\big) = B\big\lVert\sum_i\sigma_ix_i\big\rVert$ by Cauchy–Schwarz, with equality at $w$ along the sum. By Jensen's inequality for the concave square root,
$$E_\sigma\Big\lVert\sum_i\sigma_ix_i\Big\rVert\le\Big(E_\sigma\Big\lVert\sum_i\sigma_ix_i\Big\rVert^2\Big)^{1/2} = \Big(\sum_{i,j}E[\sigma_i\sigma_j]\,x_i^\top x_j\Big)^{1/2} = \Big(\sum_i\lVert x_i\rVert^2\Big)^{1/2},$$
because $E[\sigma_i\sigma_j] = \mathbb 1[i = j]$. Dividing by $n$ gives the claim. ∎

With $\lVert x_i\rVert\le R$ the bound becomes $BR/\sqrt n$. The lab checks that the Jensen step loses little: the bound is nearly tight.`}
],
lab:{title:"Lab: concentration inequalities and Rademacher complexity",pkgs:["numpy"],
prompt:md`1. \`hoeffding_bound(n, t, a=0.0, b=1.0)\`: the one-sided bound $\exp(-2nt^2/(b - a)^2)$; and \`mcdiarmid_bound(c, t)\` $= \exp(-2t^2/\sum_ic_i^2)$ for a vector of bounded differences.
2. \`empirical_rademacher_linear(X, B, sigmas)\`: Monte Carlo estimate over the rows of \`sigmas\` of $E_\sigma\sup_{\lVert w\rVert\le B}\frac1n\sum_i\sigma_iw^\top x_i$, using the closed-form supremum; and \`rademacher_bound_linear(X, B)\` $= B\sqrt{\sum_i\lVert x_i\rVert^2}/n$.
3. \`empirical_rademacher_finite(A, sigmas)\` for a finite class given as a matrix whose rows are the vectors $(f(x_1), \ldots, f(x_n))$; and \`massart_bound(A)\` $= \max_a\lVert a\rVert\sqrt{2\ln|A|}/n$.
4. \`generalization_bound(train_err, rad, n, delta)\` $= \hat L + 2\mathfrak R + \sqrt{\ln(1/\delta)/(2n)}$.`,
starter:md`import numpy as np

def hoeffding_bound(n, t, a=0.0, b=1.0):
    pass

def mcdiarmid_bound(c, t):
    pass

def empirical_rademacher_linear(X, B, sigmas):
    pass

def rademacher_bound_linear(X, B):
    pass

def empirical_rademacher_finite(A, sigmas):
    pass

def massart_bound(A):
    pass

def generalization_bound(emp_risk, rad, n, delta):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
n, t = 100, 0.1
assert np.isclose(hoeffding_bound(n, t), np.exp(-2))
means = rng.binomial(n, 0.5, 200000) / n
emp = np.mean(means - 0.5 >= t)
assert emp <= hoeffding_bound(n, t) and emp > hoeffding_bound(n, t) / 10, "Hoeffding is valid, and not absurdly loose here"
assert np.isclose(hoeffding_bound(n, t, -1, 1), np.exp(-0.5)), "a wider range weakens the bound"
assert np.isclose(mcdiarmid_bound(np.full(n, 1 / n), t), hoeffding_bound(n, t)), "the sample mean has bounded differences 1/n: McDiarmid recovers Hoeffding"
X = rng.normal(size=(50, 5))
sig = rng.choice([-1.0, 1.0], size=(20000, 50))
er = empirical_rademacher_linear(X, 2.0, sig)
assert er <= rademacher_bound_linear(X, 2.0) + 1e-12, "Jensen's inequality gives the bound"
assert er > 0.8 * rademacher_bound_linear(X, 2.0), "and it is nearly tight"
s1 = sig[0]
w = s1 @ X; w = 2.0 * w / np.linalg.norm(w)
assert np.isclose((s1 @ X @ w) / 50, 2.0 * np.linalg.norm(s1 @ X) / 50), "the supremum over the ball is attained along the signed sum"
A = rng.choice([-1.0, 1.0], size=(64, 30))
assert empirical_rademacher_finite(A, sig[:, :30]) <= massart_bound(A) + 1e-12, "Massart's finite-class lemma"
assert np.isclose(massart_bound(A), np.sqrt(30) * np.sqrt(2 * np.log(64)) / 30)
assert np.isclose(empirical_rademacher_finite(np.ones((1, 30)), sig[:, :30]), 0, atol=0.01), "a single function cannot fit noise"
assert np.isclose(generalization_bound(0.1, 0.05, 1000, 0.05), 0.2 + np.sqrt(np.log(20) / 2000))
print("all good")
`,
solution:md`import numpy as np


def hoeffding_bound(n, t, a=0.0, b=1.0):
    return float(np.exp(-2 * n * t ** 2 / (b - a) ** 2))


def mcdiarmid_bound(c, t):
    return float(np.exp(-2 * t ** 2 / np.sum(np.asarray(c, float) ** 2)))


def empirical_rademacher_linear(X, B, sigmas):
    S = sigmas @ X
    return float(B * np.mean(np.linalg.norm(S, axis=1)) / len(X))


def rademacher_bound_linear(X, B):
    return float(B * np.sqrt(np.sum(X ** 2)) / len(X))


def empirical_rademacher_finite(A, sigmas):
    return float(np.mean(np.max(sigmas @ np.asarray(A, float).T, axis=1)) / sigmas.shape[1])


def massart_bound(A):
    A = np.asarray(A, float)
    return float(np.max(np.linalg.norm(A, axis=1)) * np.sqrt(2 * np.log(len(A))) / A.shape[1])


def generalization_bound(emp_risk, rad, n, delta):
    return float(emp_risk + 2 * rad + np.sqrt(np.log(1 / delta) / (2 * n)))
`}},
{id:"lt2",title:"PAC-Bayes and non-vacuous bounds for neural networks",
brief:md`
## Bounding a distribution over networks

PAC-Bayes changes the object being bounded. Instead of a single hypothesis, it bounds the expected error of a **randomised predictor**: draw $h$ from a posterior distribution $Q$, then predict with it. The price of a data-dependent $Q$ is measured against a **prior** $P$, fixed before the training data are seen. The basic theorem (McAllester, 1999; the version here is due to Maurer and Seeger) states that with probability at least $1 - \delta$, simultaneously for every $Q$,
$$\mathrm{kl}\big(\hat L(Q)\,\Vert\,L(Q)\big)\le\frac{\mathrm{KL}(Q\Vert P) + \ln(2\sqrt n/\delta)}{n},$$
where $\mathrm{kl}(q\Vert p)$ is the KL divergence between Bernoulli distributions with means $q$ and $p$. Inverting the kl gives an upper bound on $L(Q)$. Pinsker's inequality, $\mathrm{kl}(q\Vert p)\ge2(q - p)^2$, gives the weaker but more readable form $L(Q)\le\hat L(Q) + \sqrt{(\mathrm{KL} + \ln(2\sqrt n/\delta))/(2n)}$.

The KL term replaces a capacity measure. It is small when the posterior stays close to the prior, so the bound rewards networks that end up near where they started, measured in units of the noise the posterior adds. For Gaussians with equal variance $s^2$, $\mathrm{KL} = \lVert w - w_0\rVert^2/(2s^2)$: the number of parameters does not appear, only how far training moved the weights relative to how much they can be perturbed. **Flat minima**, where large perturbations leave the loss unchanged, allow a large $s$ and hence a small KL. Hochreiter and Schmidhuber argued in 1997 that flat minima generalise; PAC-Bayes turns the intuition into a theorem.

## Where the bound comes from

The proof is short. The Donsker–Varadhan inequality, proved in this module, says $E_Q[f]\le\mathrm{KL}(Q\Vert P) + \ln E_P[e^f]$ for any $f$. Take $f(h) = n\,\mathrm{kl}(\hat L(h)\Vert L(h))$. Because $P$ does not depend on the sample, one can bound $E_S E_P[e^f]\le2\sqrt n$ by a direct computation, and Markov's inequality makes $E_P[e^f]\le2\sqrt n/\delta$ with probability $1 - \delta$. Joint convexity of kl moves the expectation inside. The inequality holds for all $Q$ at once, so $Q$ may be chosen after looking at the data, for example by optimising the bound itself.

The same structure appears in statistical physics as the **Gibbs variational principle**: the free energy $-\ln E_P[e^f]$ is the minimum over distributions $Q$ of $\mathrm{KL}(Q\Vert P) - E_Q[f]$, attained by the Gibbs distribution $Q\propto Pe^f$. PAC-Bayes posteriors that minimise the linearised bound are exactly such Gibbs distributions, and the inverse temperature plays the role of the sample size.

## Making it non-vacuous

Dziugaite and Roy (2017) applied this to a multilayer perceptron trained on binary MNIST with hundreds of thousands of parameters. They centred the prior at the random initialisation, used a diagonal Gaussian posterior around the trained weights, and minimised the bound directly by stochastic gradient descent over the posterior means and variances, with a union bound over a grid of prior variances. The result was bounds of 16 to 22% on the error of the stochastic network, depending on the architecture, where every previous bound for such networks exceeded 100%. Repeated on random labels, the bound became vacuous, as it should.

Later work tightened this. Lotfi et al. (2022) combined PAC-Bayes with compression: a network that can be quantised and encoded in few bits has a small description length, and the **Occam bound** $(\ln|H| + \ln(1/\delta))/n$ with $\ln|H|$ measured in nats of code length gives non-vacuous bounds on ImageNet. In 2023 the same group produced the first non-vacuous bounds for large language models.

:::check A colleague says that a PAC-Bayes bound of 12% proves their trained network has at most 12% error. What is missing?
The bound is on the stochastic network: each prediction uses freshly perturbed weights. To conclude anything about the deterministic network at the posterior mean needs a further argument, such as a margin condition showing that small perturbations rarely change its predictions. Also, the prior must not have used the training data, and any grid of priors or hyperparameters searched must be paid for in a union bound.
:::

## Data-dependent priors and the limits of the approach

The prior can depend on the data distribution, just not on the sample. A common trick is to split the data: learn the prior from one part and evaluate the bound on the other. This can tighten bounds enormously, though the bound then applies only to the remaining data. Jiang et al.'s large study found PAC-Bayes and sharpness-based measures among the few that predict generalisation across hyperparameter changes, which is evidence that they capture something real.

:::pitfall Union bounds are not optional
Every quantity chosen by looking at the data, such as the prior scale, must be covered by a union bound, paying $\ln k$ for $k$ candidates. Searching many priors and reporting the best without the correction gives a bound that does not hold.
:::

## The lab

You will implement the binary kl and its inverse by bisection, the kl and McAllester bounds, the Gaussian KL and the Occam bound, and then compute a bound for a 50-parameter logistic regression classifier by searching over posterior scales with a proper union bound. It will come out below 30%.
`,
read:[
{min:90,t:"Alquier, User-Friendly Introduction to PAC-Bayes Bounds (2021)",u:"https://arxiv.org/abs/2110.11216",req:true},
{min:45,t:"Dziugaite and Roy, Computing Nonvacuous Generalization Bounds for Deep (Stochastic) Neural Networks with Many More Parameters than Training Data (2017)",u:"https://arxiv.org/abs/1703.11008",req:true},
{min:40,t:"Lotfi, Finzi, Kapoor, Potapczynski, Goldblum and Wilson, PAC-Bayes Compression Bounds So Tight That They Can Explain Generalization (2022)",u:"https://arxiv.org/abs/2211.13609",req:true},
{min:45,t:"Jiang, Neyshabur, Mobahi, Krishnan and Bengio, Fantastic Generalization Measures and Where to Find Them (2019)",u:"https://arxiv.org/abs/1912.02178",req:false},
{min:35,t:"Lotfi et al., Non-Vacuous Generalization Bounds for Large Language Models (2023)",u:"https://arxiv.org/abs/2312.17173",req:false},
{min:30,t:"Nagarajan and Kolter, Uniform Convergence May Be Unable to Explain Generalization in Deep Learning (2019)",u:"https://arxiv.org/abs/1902.04742",req:false}],
ex:[
{t:"num",q:md`Every hypothesis can be written in 30 bits. A learner finds one with zero training error on 10,000 examples. What is the Occam bound $(\ln|H| + \ln(1/\delta))/n$ on its true error at $\delta = 0.05$? (6 decimal places)`,a:0.002379,tol:2e-6,why:md`$(30\ln2 + \ln20)/10^4$. Description length is a prior: shorter programs get more of the confidence budget. Lotfi et al. bound real networks by compressing them.`},
{t:"num",q:md`A posterior $\mathcal N(w, s^2I)$ and a prior $\mathcal N(0, s^2I)$ have the same variance, and $\lVert w\rVert^2/s^2 = 2000$. What is $\mathrm{KL}(Q\Vert P)$ in nats?`,a:1000,tol:1e-9,why:md`With equal variances only the mean term survives: $\lVert w\rVert^2/(2s^2)$. The number of parameters does not appear, only how far the weights travelled, measured in units of noise.`},
{t:"num",q:md`What is McAllester's bound $\hat L + \sqrt{(\mathrm{KL} + \ln(2\sqrt n/\delta))/(2n)}$ with $\hat L = 0.05$, $\mathrm{KL} = 1000$, $n = 50{,}000$ and $\delta = 0.05$? (4 decimal places)`,a:0.150454,tol:2e-4,why:md`$\ln(2\sqrt{50000}/0.05) = 9.10$, so the square root is $\sqrt{1009.1/10^5} = 0.1005$. The kl form of the bound would be tighter, since the empirical error is small.`},
{t:"mc",q:md`What made Dziugaite and Roy's 2017 bound on an MNIST network non-vacuous when earlier bounds were not?`,o:["They optimised the PAC-Bayes bound itself over a Gaussian posterior centred near the trained weights, choosing the noise level per parameter to be as large as the training error allows, with the prior centred at the random initialisation","They used a VC bound with a tighter constant","They trained on the test set","They counted only the parameters in the last layer"],a:0,why:md`Bounding a stochastic network lets flat directions, where weights can be perturbed without hurting the loss, contribute little to the KL term. That turns the folklore that flat minima generalise into numbers: bounds of 16 to 22% error on binary MNIST.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The prior in a PAC-Bayes bound must be chosen before seeing the training data, though it can depend on the data distribution","The posterior may depend on the training data in any way","By Pinsker's inequality, the kl form of the bound is never looser than McAllester's square-root form","At zero empirical error the kl bound decays like 1/n rather than 1/√n","A PAC-Bayes bound applies to the deterministic network at the posterior mean without further argument"],a:[0,1,2,3],why:md`The bound is on the randomised predictor. Turning it into a statement about one network needs a derandomisation step, such as a margin argument.`},
{t:"proof",q:md`Prove the Donsker–Varadhan change of measure inequality: for distributions $Q\ll P$ and any measurable $f$ with $E_P[e^f]<\infty$,
$$E_Q[f]\le\mathrm{KL}(Q\Vert P) + \ln E_P[e^f].$$`,sol:md`Write $q = dQ/dP$. Then
$$E_Q[f] - \mathrm{KL}(Q\Vert P) = E_Q\Big[\ln\frac{e^f}{q}\Big]\le\ln E_Q\Big[\frac{e^f}{q}\Big] = \ln E_P\big[e^f\mathbb 1[q > 0]\big]\le\ln E_P[e^f],$$
using Jensen's inequality for the concave logarithm. ∎

Apply it with $f(h) = \lambda\,\Delta(h)$, where $\Delta$ is the generalisation gap of hypothesis $h$. Markov's inequality controls $E_P[e^{\lambda\Delta}]$ with high probability because $P$ does not depend on the sample, and the inequality then holds simultaneously for every posterior $Q$. That is the whole PAC-Bayes theorem.`}
],
lab:{title:"Lab: a non-vacuous PAC-Bayes bound",pkgs:["numpy"],
prompt:md`1. \`kl_bernoulli(q, p)\`, clipping both to $[10^{-12}, 1 - 10^{-12}]$; and \`kl_inverse_upper(q, c)\`: the largest $p\ge q$ with $\mathrm{kl}(q\Vert p)\le c$, by bisection.
2. \`pac_bayes_kl_bound(emp, kl_qp, n, delta)\` $= \mathrm{kl}^{-1}\big(\hat L, (\mathrm{KL} + \ln(2\sqrt n/\delta))/n\big)$ and \`mcallester_bound(emp, kl_qp, n, delta)\`.
3. \`kl_gauss_iso(mu_q, s_q, mu_p, s_p)\` for isotropic Gaussians, and \`occam_bound(log_h, n, delta)\`.
4. \`stochastic_error(w, s, X, y, n_samples, rng)\`: the average 0-1 error of the linear classifier $\mathbb 1[x^\top\tilde w > 0]$ with $\tilde w = w + s\,\epsilon$, \`rng.standard_normal\` noise, against labels in $\{0, 1\}$.
5. \`best_bound(w, X, y, s_grid, prior_s, delta, n_samples, rng)\`: for each posterior scale in \`s_grid\`, compute the kl bound against the prior $\mathcal N(0, \texttt{prior\_s}^2I)$ at confidence \`delta / len(s_grid)\` (a union bound over the grid), and return \`(best bound, its s)\`.`,
starter:md`import numpy as np

def kl_bernoulli(q, p):
    pass

def kl_inverse_upper(q, c):
    pass

def pac_bayes_kl_bound(emp, kl_qp, n, delta):
    pass

def mcallester_bound(emp, kl_qp, n, delta):
    pass

def kl_gauss_iso(mu_q, s_q, mu_p, s_p):
    pass

def occam_bound(log_h, n, delta):
    pass

def stochastic_error(w, s, X, y, n_samples, rng):
    pass

def best_bound(w, X, y, s_grid, prior_s, delta, n_samples, rng):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
assert np.isclose(kl_bernoulli(0.5, 0.5), 0) and kl_bernoulli(0.1, 0.3) > 0
assert np.isclose(kl_bernoulli(0.2, 0.5), 0.2 * np.log(0.4) + 0.8 * np.log(1.6))
p = kl_inverse_upper(0.05, 0.02)
assert p > 0.05 and np.isclose(kl_bernoulli(0.05, p), 0.02, atol=1e-6), "the inverse lands exactly on the KL level set"
assert kl_inverse_upper(0.05, 0.0) - 0.05 < 1e-6
for emp, kl in [(0.0, 5.0), (0.02, 50.0), (0.1, 200.0), (0.3, 10.0)]:
    a, b = pac_bayes_kl_bound(emp, kl, 2000, 0.05), mcallester_bound(emp, kl, 2000, 0.05)
    assert emp <= a <= b + 1e-9, "Pinsker: the kl form is never looser than McAllester"
assert pac_bayes_kl_bound(0.0, 5.0, 2000, 0.05) < 0.5 * (mcallester_bound(0.0, 5.0, 2000, 0.05)), "at zero empirical error the kl form is far tighter (fast rate)"
mq, mp = rng.normal(size=7), rng.normal(size=7)
sq, sp = 0.3, 1.2
mc = []
for _ in range(1):
    z = mq + sq * rng.standard_normal((200000, 7))
    lq = -np.sum((z - mq) ** 2, 1) / (2 * sq ** 2) - 7 * np.log(sq)
    lp = -np.sum((z - mp) ** 2, 1) / (2 * sp ** 2) - 7 * np.log(sp)
    mc.append(np.mean(lq - lp))
assert np.isclose(kl_gauss_iso(mq, sq, mp, sp), mc[0], rtol=0.02), "matches a Monte Carlo estimate"
assert np.isclose(kl_gauss_iso(mq, 1.0, mq, 1.0), 0)
assert np.isclose(occam_bound(np.log(1000), 500, 0.05), (np.log(1000) + np.log(20)) / 500)
d, n = 50, 2000
wt = rng.normal(size=d)
X = rng.normal(size=(n, d)); y = (X @ wt + 0.5 * rng.normal(size=n) > 0).astype(float)
w = np.zeros(d)
for _ in range(300):
    pr = 1 / (1 + np.exp(-(X @ w)))
    w -= 0.5 * (X.T @ (pr - y) / n + 1e-3 * w)
b, s = best_bound(w, X, y, [0.05, 0.1, 0.2, 0.4], 1.5 * np.linalg.norm(w) / np.sqrt(d), 0.05, 20, rng)
assert b < 0.3 and s is not None, f"a non-vacuous bound on a 50-parameter classifier ({b:.3f})"
assert b > stochastic_error(w, s, X, y, 20, rng), "and the bound sits above the training error"
print("all good")
`,
solution:md`import numpy as np


def kl_bernoulli(q, p):
    eps = 1e-12
    q = np.clip(q, eps, 1 - eps)
    p = np.clip(p, eps, 1 - eps)
    return float(q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p)))


def kl_inverse_upper(q, c):
    lo, hi = q, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if kl_bernoulli(q, mid) <= c:
            lo = mid
        else:
            hi = mid
    return lo


def pac_bayes_kl_bound(emp, kl_qp, n, delta):
    return kl_inverse_upper(emp, (kl_qp + np.log(2 * np.sqrt(n) / delta)) / n)


def mcallester_bound(emp, kl_qp, n, delta):
    return float(emp + np.sqrt((kl_qp + np.log(2 * np.sqrt(n) / delta)) / (2 * n)))


def kl_gauss_iso(mu_q, s_q, mu_p, s_p):
    mu_q, mu_p = np.asarray(mu_q, float), np.asarray(mu_p, float)
    d = mu_q.size
    return float(0.5 * (d * s_q ** 2 / s_p ** 2 + np.sum((mu_q - mu_p) ** 2) / s_p ** 2 - d + 2 * d * np.log(s_p / s_q)))


def occam_bound(log_h, n, delta):
    return float((log_h + np.log(1 / delta)) / n)


def stochastic_error(w, s, X, y, n_samples, rng):
    errs = []
    for _ in range(n_samples):
        wn = w + s * rng.standard_normal(w.shape)
        errs.append(np.mean(((X @ wn) > 0) != (y > 0.5)))
    return float(np.mean(errs))


def best_bound(w, X, y, s_grid, prior_s, delta, n_samples, rng):
    n = len(X)
    best = (1.0, None)
    for s in s_grid:
        emp = stochastic_error(w, s, X, y, n_samples, rng)
        kl = kl_gauss_iso(w, s, np.zeros_like(w), prior_s)
        b = pac_bayes_kl_bound(emp, kl, n, delta / len(s_grid))
        if b < best[0]:
            best = (b, s)
    return best
`}},
{id:"lt3",title:"Infinite width: Gaussian processes, the neural tangent kernel and lazy training",
brief:md`
## Taking width to infinity

A sum of many independent random terms is approximately Gaussian. Neal observed in 1994 that this makes an infinitely wide one-hidden-layer network with random weights a **Gaussian process**: the output $f(x) = \frac1{\sqrt m}\sum_ja_j\phi(w_j^\top x)$ is a sum of $m$ independent terms, so as $m\to\infty$ the vector of outputs at any finite set of inputs is jointly Gaussian with covariance
$$K(x, y) = E_w\big[\phi(w^\top x)\phi(w^\top y)\big].$$
This is the **NNGP kernel**. Lee et al. (2018) extended it to any depth by a recursion layer by layer. For ReLU and standard-normal weights the expectation has a closed form, the arc-cosine kernel of Cho and Saul: with $\theta$ the angle between $x$ and $y$,
$$k_1(x, y) = \frac{\lVert x\rVert\lVert y\rVert}{2\pi}\big(\sin\theta + (\pi - \theta)\cos\theta\big),\qquad k_0(x, y) = \frac{\pi - \theta}{2\pi}.$$
$k_0$ is the probability that a random half-space contains both points, the kernel of the ReLU's derivative.

## The neural tangent kernel

A Gaussian process at initialisation says nothing about training. Jacot, Gabriel and Hongler (2018) asked what gradient descent does. For any model, gradient flow on squared loss moves the outputs by
$$\frac{d f(x)}{dt} = -\sum_i\Theta_t(x, x_i)\,(f(x_i) - y_i),\qquad\Theta_t(x, y) = \nabla_\theta f(x)^\top\nabla_\theta f(y).$$
$\Theta_t$ is the **neural tangent kernel**. In general it changes during training. Their discovery was that in the infinite-width limit, under the scaling $1/\sqrt m$ above, it converges at initialisation to a deterministic kernel and stays constant throughout training. The network then trains exactly like kernel regression with $\Theta$, and the dynamics can be solved: the proof in this module shows the training residual evolves as $e^{-\Theta t}r(0)$. For the two-layer ReLU network, differentiating with respect to the output weights gives $k_1$, and with respect to the hidden weights gives $(x^\top y)k_0$, so $\Theta = k_1 + (x^\top y)k_0$.

Lee et al. (2019) showed that wide networks of any depth evolve as their **linearisation** around initialisation, $f(\theta)\approx f(\theta_0) + J(\theta - \theta_0)$, with the error vanishing as width grows. This gave the first proofs that gradient descent finds global minima of over-parameterised networks (Du et al., 2018; Allen-Zhu et al., 2019): the kernel is positive definite, so the residual decays exponentially.

:::example Why the weights barely move
Fitting the data requires the outputs to move by $O(1)$. Each output depends on $m$ hidden units, each contributing $O(1/\sqrt m)$, so each weight need only move by $O(1/\sqrt m)$. The total relative change of the weight matrix is $O(1/\sqrt m)$, and so is the change of the kernel, which depends on the weights smoothly. The lab measures both shrinking with width.
:::

## Lazy training and what it misses

Chizat, Oyallon and Bach (2019) showed that this behaviour is not tied to width. Multiply any model's output by a large factor $\alpha$ and divide the learning rate by $\alpha^2$: the outputs move at the same speed while the parameters move $\alpha$ times less, and the model is pinned to its linearisation. They called it **lazy training**. It is a regime of the scaling, not of the architecture.

Lazy models do not learn features. The kernel, and hence the representation, is fixed at initialisation; all that training does is find coefficients in that fixed feature space. Real networks do learn features, and that is a large part of why they beat kernels. Exact infinite-width NTK and NNGP kernels reach about 77% on CIFAR-10 (Arora et al., 2019), respectable for a kernel and far below a trained ResNet. Yang and Hu (2021) showed that the choice of parameterisation determines which infinite-width limit you get, and identified the **maximal update parameterisation** (μP), under which every layer's features change by $\Theta(1)$ even at infinite width. μP also makes the optimal learning rate approximately independent of width, which is how hyperparameters tuned on small models transfer to large ones (μTransfer).

:::pitfall The NTK is a theory of a regime
NTK results are theorems about networks trained in the lazy regime, not about networks in general. Standard practice, with finite width, large learning rates, and adaptive optimisers, typically lies outside it. Use the NTK to understand convergence, spectral bias and wide-network limits, not as a description of what a trained transformer does.
:::

## Spectral bias

Constant-kernel dynamics fit the components of the target along the kernel's top eigenvectors first. For networks on the sphere the NTK's eigenfunctions are spherical harmonics, with eigenvalues that decay with frequency, so networks learn low-frequency functions first and high-frequency details later. This **spectral bias** (Rahaman et al., 2019) is a form of implicit regularisation, and it is the reason Fourier-feature input encodings help networks fit sharp detail in images and scenes. The idea parallels **Tikhonov regularisation** in inverse problems, where early stopping of iterative solvers suppresses the small-eigenvalue components that amplify noise.

## The lab

You will implement the arc-cosine kernels and the analytic NTK, check them against random features and the empirical tangent kernel of a width-20,000 network, train narrow and wide networks by gradient descent, and compare them with the predictions of their linearisations. The wide network's weights move about ten times less, and it tracks its linear model.
`,
read:[
{min:45,t:"Jacot, Gabriel and Hongler, Neural Tangent Kernel: Convergence and Generalization in Neural Networks (2018)",u:"https://arxiv.org/abs/1806.07572",req:true},
{min:45,t:"Lee et al., Wide Neural Networks of Any Depth Evolve as Linear Models Under Gradient Descent (2019)",u:"https://arxiv.org/abs/1902.06720",req:true},
{min:40,t:"Chizat, Oyallon and Bach, On Lazy Training in Differentiable Programming (2019)",u:"https://arxiv.org/abs/1812.07956",req:true},
{min:40,t:"Lee et al., Deep Neural Networks as Gaussian Processes (2018)",u:"https://arxiv.org/abs/1711.00165",req:false},
{min:60,t:"Yang and Hu, Feature Learning in Infinite-Width Neural Networks (2021)",u:"https://arxiv.org/abs/2011.14522",req:false},
{min:40,t:"Arora et al., On Exact Computation with an Infinitely Wide Neural Net (2019)",u:"https://arxiv.org/abs/1904.11955",req:false}],
ex:[
{t:"num",q:md`For orthogonal inputs, what is the ReLU step kernel $k_0 = P(w^\top x > 0, w^\top y > 0) = (\pi - \theta)/(2\pi)$?`,a:0.25,tol:1e-9,why:md`$\theta = \pi/2$ gives $1/4$: for orthogonal directions the two half-spaces are independent, each with probability one half.`},
{t:"num",q:md`What is the two-layer ReLU NTK $\Theta = k_1 + (x^\top y)k_0$ for orthogonal unit vectors, where $k_1 = (\sin\theta + (\pi - \theta)\cos\theta)/(2\pi)$? (4 decimal places)`,a:0.159155,tol:2e-4,why:md`$k_1 = 1/(2\pi)$ and the second term vanishes. The NNGP part $k_1$ comes from training the output layer, the second from training the hidden layer.`},
{t:"num",q:md`What is the same NTK for unit vectors at an angle of $\pi/3$? (4 decimal places)`,a:0.471166,tol:2e-4,why:md`$k_1 = (\sin(\pi/3) + \tfrac{2\pi}3\cdot\tfrac12)/(2\pi) = 0.3045$ and $(x^\top y)k_0 = 0.5\times\tfrac13$.`},
{t:"mc",q:md`Chizat, Oyallon and Bach showed that lazy training is not special to wide networks. What causes it?`,o:["Scaling the model's output by a large factor while shrinking the learning rate, so that the outputs change appreciably while the parameters, and hence the features, barely move; the model then behaves like its linearisation","Using ReLU activations","Training with small batches","Using weight decay"],a:0,why:md`Under the NTK parameterisation, width plays the role of that scale. Lazy models do not learn features, which is why the maximal update parameterisation of Yang and Hu, which keeps feature learning alive at infinite width, matters for real networks.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["At initialisation, a wide randomly initialised network's output converges to a Gaussian process (the NNGP)","In the NTK limit, the empirical tangent kernel stays constant during training","Kernel regression with the NTK matches the best finite networks on ImageNet","Under gradient flow on squared loss in the NTK limit, training outputs converge at rates set by the eigenvalues of the kernel matrix","The relative change of the first-layer weights during training shrinks as width grows, under NTK scaling"],a:[0,1,3,4],why:md`Exact infinite-width kernels are competitive on small datasets such as CIFAR-10 but fall well short of feature-learning networks at scale.`},
{t:"proof",q:md`Let $f_{\mathrm{lin}}(\theta) = f(\theta_0) + J(\theta - \theta_0)$ be the linearisation of a model's outputs on $n$ training points, with Jacobian $J\in\mathbb R^{n\times p}$, trained by gradient flow $\dot\theta = -J^\top(f_{\mathrm{lin}} - y)$ on $\tfrac12\lVert f - y\rVert^2$. Prove that the residual $r(t) = f_{\mathrm{lin}}(\theta(t)) - y$ satisfies $r(t) = e^{-\Theta t}r(0)$ with $\Theta = JJ^\top$, and that it converges to zero when $\Theta$ is positive definite.`,sol:md`Differentiate: $\dot r = J\dot\theta = -JJ^\top r = -\Theta r$. This is a linear ODE with constant coefficients, whose unique solution is $r(t) = e^{-\Theta t}r(0)$. Diagonalise $\Theta = U\Lambda U^\top$ with $\Lambda\succ0$; then $\lVert r(t)\rVert\le e^{-\lambda_{\min}t}\lVert r(0)\rVert\to0$. ∎

Components along large-eigenvalue directions are fitted first, which is spectral bias: NTK eigenfunctions for ReLU networks are spherical harmonics whose eigenvalues fall with frequency, so smooth components are learned before rough ones. The lab compares this prediction with a trained network.`}
],
lab:{title:"Lab: the neural tangent kernel and lazy training",pkgs:["numpy"],
prompt:md`The network is $f(x) = \frac1{\sqrt m}\sum_ja_j\,\mathrm{relu}(w_j^\top x)$ with standard-normal \`W\` (shape \`(m, d)\`) and \`a\`.

1. \`relu_nngp(X, Y)\`, \`relu_step_kernel(X, Y)\` and \`ntk_two_layer(X, Y)\`: the arc-cosine kernels and the analytic NTK, as matrices.
2. \`init_net(m, d, rng)\` returning \`(W, a)\` (draw \`W\` first), and \`forward(W, a, X)\`.
3. \`jacobian(W, a, X)\`: shape \`(n, m + m*d)\`, the derivatives with respect to \`a\` first, then \`W\` flattened row by row; \`empirical_ntk(W, a, X, Y)\`; and \`random_features_kernel(W, X, Y)\` $= \frac1m\,\mathrm{relu}(XW^\top)\,\mathrm{relu}(YW^\top)^\top$.
4. \`train_gd(W, a, X, y, lr, steps)\`: full-batch gradient descent on $\frac12\sum_i(f(x_i) - y_i)^2$, updating both layers, without modifying the inputs.
5. \`linearized_predict(K, Kx, f0, f0x, y, lr, steps)\`: the prediction at test points of the linearised model after \`steps\` discrete steps, $f_0(x) + K_{x}K^{-1}\big(I - (I - \eta K)^t\big)(y - f_0)$, computed through an eigendecomposition; and \`relative_change(W0, W1)\`.`,
starter:md`import numpy as np

def _angles(X, Y):
    pass

def relu_nngp(X, Y):
    pass

def relu_step_kernel(X, Y):
    pass

def ntk_two_layer(X, Y):
    pass

def init_net(m, d, rng):
    pass

def forward(W, a, X):
    pass

def jacobian(W, a, X):
    pass

def empirical_ntk(W, a, X, Y):
    pass

def random_features_kernel(W, X, Y):
    pass

def train_gd(W, a, X, y, lr, steps):
    pass

def linearized_predict(K, Kx, f0, f0x, y, lr, steps):
    pass

def relative_change(W0, W1):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
d, n = 3, 8
X = rng.normal(size=(n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
Xt = rng.normal(size=(5, d)); Xt /= np.linalg.norm(Xt, axis=1, keepdims=True)
y = np.sin(3 * X[:, 0]) + X[:, 1]
x = np.array([[1.0, 0, 0]])
assert np.isclose(relu_nngp(x, x)[0, 0], 0.5) and np.isclose(relu_step_kernel(x, x)[0, 0], 0.5), "E[relu(z)^2] = 1/2 and P(z > 0) = 1/2"
assert np.isclose(relu_nngp(x, -x)[0, 0], 0, atol=1e-9) and np.isclose(ntk_two_layer(x, x)[0, 0], 1.0)
Wb = rng.standard_normal((400000, d))
assert np.allclose(random_features_kernel(Wb, X, X), relu_nngp(X, X), atol=0.01), "random features converge to the NNGP kernel"
W, a = init_net(20000, d, rng)
K = empirical_ntk(W, a, X, X)
assert np.allclose(K, ntk_two_layer(X, X), atol=0.04), "a wide network's tangent kernel is the analytic NTK"
J = jacobian(W[:50], a[:50], X)
eps = 1e-6; Wp = W[:50].copy(); Wp[3, 1] += eps
num = (forward(Wp, a[:50], X) - forward(W[:50], a[:50], X)) / eps
assert np.allclose(J[:, 50 + 3 * d + 1], num, atol=1e-4), "the Jacobian matches a finite difference"
lr, steps = 0.5, 400
gaps, moves = [], []
for m in [50, 5000]:
    W0, a0 = init_net(m, d, rng)
    W1, a1 = train_gd(W0, a0, X, y, lr, steps)
    K0 = empirical_ntk(W0, a0, X, X); K0x = empirical_ntk(W0, a0, Xt, X)
    lin = linearized_predict(K0, K0x, forward(W0, a0, X), forward(W0, a0, Xt), y, lr, steps)
    assert np.mean((forward(W1, a1, X) - y) ** 2) < 1e-2, "the network fits the data"
    gaps.append(np.max(np.abs(forward(W1, a1, Xt) - lin)))
    moves.append(relative_change(W0, W1))
assert gaps[1] < gaps[0] / 3 and gaps[1] < 0.1, f"wider nets track their linearisation ({gaps})"
assert moves[1] < moves[0] / 3, f"and their weights barely move: lazy training ({moves})"
print("all good")
`,
solution:md`import numpy as np


def _angles(X, Y):
    nx = np.linalg.norm(X, axis=1)[:, None]
    ny = np.linalg.norm(Y, axis=1)[None, :]
    c = np.clip((X @ Y.T) / (nx * ny), -1.0, 1.0)
    return nx, ny, np.arccos(c)


def relu_nngp(X, Y):
    nx, ny, th = _angles(X, Y)
    return nx * ny * (np.sin(th) + (np.pi - th) * np.cos(th)) / (2 * np.pi)


def relu_step_kernel(X, Y):
    _, _, th = _angles(X, Y)
    return (np.pi - th) / (2 * np.pi)


def ntk_two_layer(X, Y):
    return relu_nngp(X, Y) + (X @ Y.T) * relu_step_kernel(X, Y)


def init_net(m, d, rng):
    return rng.standard_normal((m, d)), rng.standard_normal(m)


def forward(W, a, X):
    return np.maximum(X @ W.T, 0) @ a / np.sqrt(len(a))


def jacobian(W, a, X):
    m = len(a)
    H = X @ W.T
    Ja = np.maximum(H, 0) / np.sqrt(m)
    JW = ((H > 0) * a[None, :])[:, :, None] * X[:, None, :] / np.sqrt(m)
    return np.concatenate([Ja, JW.reshape(len(X), -1)], axis=1)


def empirical_ntk(W, a, X, Y):
    return jacobian(W, a, X) @ jacobian(W, a, Y).T


def random_features_kernel(W, X, Y):
    return np.maximum(X @ W.T, 0) @ np.maximum(Y @ W.T, 0).T / len(W)


def train_gd(W, a, X, y, lr, steps):
    W, a = W.copy(), a.copy()
    m = len(a)
    for _ in range(steps):
        H = X @ W.T
        r = np.maximum(H, 0) @ a / np.sqrt(m) - y
        ga = np.maximum(H, 0).T @ r / np.sqrt(m)
        gW = ((r[:, None] * (H > 0)) * a[None, :] / np.sqrt(m)).T @ X
        a -= lr * ga
        W -= lr * gW
    return W, a


def linearized_predict(K, Kx, f0, f0x, y, lr, steps):
    lam, U = np.linalg.eigh(K)
    r0 = U.T @ (y - f0)
    coef = (1 - (1 - lr * lam) ** steps) / lam
    return f0x + Kx @ (U @ (coef * r0))


def relative_change(W0, W1):
    return float(np.linalg.norm(W1 - W0) / np.linalg.norm(W0))
`}},
{id:"lt4",title:"Implicit bias, benign overfitting and double descent",
brief:md`
## The algorithm chooses

An over-parameterised model has infinitely many parameter settings that fit the training data exactly. Which one training finds is decided not by the loss, which is zero on all of them, but by the optimiser, the initialisation and the parameterisation. This selection is **implicit bias**, and it is the leading candidate explanation for why interpolating models can generalise. The theme connects to an old idea in numerical analysis: iterative solvers for ill-posed linear systems act as regularisers, and stopping them early is a form of regularisation (Landweber iteration).

## Least squares: minimum norm

For an underdetermined linear system, gradient descent from zero only ever adds multiples of rows of $X$, so it stays in the row space and converges to the unique interpolant there: the **minimum-norm solution** $X^\top(XX^\top)^{-1}y$, which is the proof in this module. From a non-zero start it converges to the interpolant closest to the start. The same reasoning applies to the linearised networks of the previous module: in the lazy regime, gradient descent returns the minimum-RKHS-norm interpolant of the NTK.

Other geometries give other biases. Coordinate descent and boosting are tied to the $\ell_1$ norm; steepest descent with respect to a norm is biased towards that norm's minimiser; and Gunasekar et al. conjectured that gradient descent on a factorised matrix $UV^\top$ from small initialisation finds the minimum nuclear norm solution, a low-rank bias that holds in many but not all settings.

## Classification: maximum margin

On linearly separable data the logistic loss has no minimiser: it keeps decreasing as $\lVert w\rVert\to\infty$. Soudry et al. (2018) proved that the direction nonetheless converges:
$$\frac{w_t}{\lVert w_t\rVert}\to\frac{\hat w}{\lVert\hat w\rVert},\qquad\hat w = \arg\min\lVert w\rVert\ \text{subject to}\ y_ix_i^\top w\ge1,$$
the **hard-margin support vector machine**. The intuition: as $\lVert w\rVert$ grows, the exponential tail of the loss means that the gradient is dominated by the points with the smallest margin, the support vectors, so the update is a positive combination of them, exactly as in the SVM's optimality conditions. The convergence is extremely slow, with angle error of order $1/\ln t$. Training long after the training error reaches zero keeps improving the margin, which is consistent with the empirical observation that test loss can keep falling. Lyu and Li extended the result to homogeneous networks, which converge in direction to a KKT point of a margin-maximisation problem.

:::check Why does the logistic loss produce max-margin directions while the squared loss on the same separable data does not?
The squared loss has a finite minimiser, the least-squares solution, which weighs every point. The logistic loss has an exponential tail, so once points are classified correctly their gradients decay exponentially in their margin; only the points with the smallest margin continue to matter, and in the limit the direction is determined by them alone.
:::

## Double descent

The classical picture of the bias–variance trade-off is a U-shaped test error curve in model size. Belkin et al. (2019) documented a second descent: as the number of parameters passes the number of training examples, test error peaks and then falls again, often below the classical minimum. Nakkiran et al. found the same in deep networks, in model size, training time and even sample size.

Linear regression explains the mechanism exactly. Hastie, Montanari, Rosset and Tibshirani computed the asymptotic risk of the minimum-norm least-squares estimator with $n$ samples, $d$ isotropic features, signal norm $r^2$ and noise $\sigma^2$, as $n, d\to\infty$ with $\gamma = d/n$:
$$R(\gamma) = \begin{cases}\sigma^2\frac{\gamma}{1 - \gamma} & \gamma < 1,\\ r^2\big(1 - \frac1\gamma\big) + \frac{\sigma^2}{\gamma - 1} & \gamma > 1.\end{cases}$$
At $\gamma = 1$ the design matrix is square and nearly singular, its smallest singular values approach zero, and fitting the noise through them makes the variance explode. Past the threshold the extra dimensions give the noise somewhere harmless to go, so the variance falls, while the bias rises because the minimum-norm solution cannot see the part of the signal outside the row space. Optimally tuned ridge regression removes the peak entirely, which shows that double descent is a symptom of interpolating without regularisation, not an inevitable law.

## Benign overfitting

Bartlett, Long, Lugosi and Tsigler characterised when interpolation is **benign**, meaning the minimum-norm interpolant of noisy data is still consistent. The condition is on the eigenvalues of the feature covariance: there must be a few large directions carrying the signal and a long tail of many small directions, numerous enough that the noise, spread thinly across them, contributes vanishing error. Isotropic features in the proportional regime do not qualify, which is why $R(\gamma)$ above never reaches zero; heavily over-parameterised models with decaying spectra can. This is a precise sense in which an interpolating model can memorise noise without harm.

:::pitfall The peak is not always visible
Model-wise double descent is sharpest with label noise and no regularisation. With clean data, weight decay, or data augmentation, the peak is small or absent. Absence of a peak in your experiment says little about the theory.
:::

## The lab

You will show that gradient descent finds the minimum-norm interpolant and keeps the null-space part of its starting point, watch logistic regression's direction creep towards the max-margin separator on a small dataset, and confirm the ridgeless risk formula by simulation on both sides of the interpolation threshold.
`,
read:[
{min:45,t:"Soudry, Hoffer, Nacson, Gunasekar and Srebro, The Implicit Bias of Gradient Descent on Separable Data (2018)",u:"https://arxiv.org/abs/1710.10345",req:true},
{min:60,t:"Hastie, Montanari, Rosset and Tibshirani, Surprises in High-Dimensional Ridgeless Least Squares Interpolation (2019)",u:"https://arxiv.org/abs/1903.08560",req:true},
{min:30,t:"Belkin, Hsu, Ma and Mandal, Reconciling Modern Machine Learning Practice and the Bias–Variance Trade-off (2019)",u:"https://arxiv.org/abs/1812.11118",req:true},
{min:45,t:"Bartlett, Long, Lugosi and Tsigler, Benign Overfitting in Linear Regression (2020)",u:"https://arxiv.org/abs/1906.11300",req:false},
{min:35,t:"Nakkiran et al., Deep Double Descent: Where Bigger Models and More Data Hurt (2019)",u:"https://arxiv.org/abs/1912.02292",req:false},
{min:35,t:"Gunasekar et al., Implicit Regularization in Matrix Factorization (2017)",u:"https://arxiv.org/abs/1705.09280",req:false}],
ex:[
{t:"num",q:md`Ridgeless least squares with isotropic features has asymptotic excess risk $\sigma^2\gamma/(1 - \gamma)$ for $\gamma = d/n < 1$. What is it at $\gamma = 0.5$ with $\sigma^2 = 1$?`,a:1,tol:1e-9,why:md`$0.5/0.5$. The risk blows up as $\gamma\to1$: with as many parameters as data points the interpolant must fit the noise through a nearly singular matrix.`},
{t:"num",q:md`Above the interpolation threshold the risk is $r^2(1 - 1/\gamma) + \sigma^2/(\gamma - 1)$. What is it at $\gamma = 2$ with $r^2 = \sigma^2 = 1$?`,a:1.5,tol:1e-9,why:md`$0.5 + 1$. The first term is bias, since the minimum-norm solution cannot see the part of the signal outside the row space; the second is variance, which falls as more parameters spread the noise thinly.`},
{t:"num",q:md`Gradient descent from zero is run on the single equation $w_1 + 2w_2 = 5$. What is the norm of the solution it converges to? (4 decimal places)`,a:2.236068,tol:2e-4,why:md`The iterates stay in the row space, so the limit is $5(1, 2)/5 = (1, 2)$, with norm $\sqrt5$.`},
{t:"mc",q:md`Soudry et al. showed that on linearly separable data, gradient descent on the logistic loss diverges in norm but converges in direction to the hard-margin SVM solution. How fast does the direction converge?`,o:["Only like 1/log t, so the margin keeps improving long after the training loss looks converged","Exponentially fast","Like 1/t","It reaches the max-margin direction in finitely many steps"],a:0,why:md`This is one reason to keep training after zero training error. The lab shows the cosine with the max-margin direction creeping up from 0.88 to 0.985 over four hundred times more steps.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Gradient descent from zero on underdetermined least squares converges to the minimum-ℓ2-norm interpolant","Benign overfitting in linear regression needs many low-variance directions to absorb the noise harmlessly","Double descent appears only in neural networks","Optimal ridge regularisation removes the peak at the interpolation threshold","Adam and gradient descent always have the same implicit bias"],a:[0,1,3],why:md`Double descent appears in linear models, random features and kernels as well. Adaptive methods are biased towards different solutions; sign descent, for instance, is tied to the ℓ∞ geometry.`},
{t:"proof",q:md`Let $X\in\mathbb R^{n\times d}$ with $n < d$ have full row rank, and run gradient descent $w_{t+1} = w_t - \eta X^\top(Xw_t - y)$ from $w_0 = 0$ with a step size small enough to converge to an interpolant. Prove that the limit is the minimum-norm interpolant $X^\top(XX^\top)^{-1}y$.`,sol:md`Every update adds a vector of the form $X^\top v$, so by induction each $w_t$ lies in the row space $\mathrm{range}(X^\top)$, which is closed. The limit $w_\infty$ therefore also lies there, say $w_\infty = X^\top\alpha$, and interpolates: $XX^\top\alpha = y$. Since $XX^\top$ is invertible, $\alpha = (XX^\top)^{-1}y$.

Any other interpolant has the form $w_\infty + u$ with $Xu = 0$, so $u$ is orthogonal to the row space and $\lVert w_\infty + u\rVert^2 = \lVert w_\infty\rVert^2 + \lVert u\rVert^2$. So $w_\infty$ has the least norm. ∎

From a starting point $w_0\ne0$ the same argument shows that gradient descent preserves the null-space component of $w_0$: the implicit bias is towards the interpolant closest to the initialisation.`}
],
lab:{title:"Lab: implicit bias and double descent",pkgs:["numpy"],
prompt:md`1. \`gd_least_squares(X, y, lr, steps, w0=None)\` on $\frac1{2n}\lVert Xw - y\rVert^2$, starting from zero by default; and \`min_norm_solution(X, y)\` via the pseudo-inverse.
2. \`logistic_gd(X, y, lr, steps)\` on the mean logistic loss with labels in $\{-1, 1\}$, from zero, computing the gradient stably (for instance with \`np.logaddexp\`); \`margin(w, X, y)\` $= \min_iy_ix_i^\top w/\lVert w\rVert$; and \`max_margin_2d(X, y, grid=200000)\`: the unit vector maximising the margin, by a search over \`grid\` equally spaced angles starting at 0.
3. \`ridgeless_risk(gamma, r2, sigma2)\`: Hastie et al.'s asymptotic excess risk.
4. \`simulate_ridgeless(n, d, r2, sigma2, trials, rng)\`: for each trial draw a true \`w\` with \`rng.standard_normal(d)\` scaled to squared norm \`r2\`, then \`X\` of standard normals, then noise of variance \`sigma2\`; fit the minimum-norm least-squares solution and return the mean of $\lVert\hat w - w\rVert^2$.`,
starter:md`import numpy as np

def gd_least_squares(X, y, lr, steps, w0=None):
    pass

def min_norm_solution(X, y):
    pass

def logistic_gd(X, y, lr, steps):
    pass

def margin(w, X, y):
    pass

def max_margin_2d(X, y, grid=200000):
    pass

def ridgeless_risk(gamma, r2, sigma2):
    pass

def simulate_ridgeless(n, d, r2, sigma2, trials, rng):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(20, 50)); y = rng.normal(size=20)
w = gd_least_squares(X, y, 0.05, 5000)
assert np.allclose(X @ w, y, atol=1e-6), "GD interpolates"
assert np.allclose(w, min_norm_solution(X, y), atol=1e-6), "from zero, GD finds the minimum-norm interpolant"
w0 = rng.normal(size=50)
w1 = gd_least_squares(X, y, 0.05, 5000, w0)
P = np.eye(50) - np.linalg.pinv(X) @ X
assert np.allclose(w1, min_norm_solution(X, y) + P @ w0, atol=1e-6), "GD never touches the null-space component of its start"
X2 = np.array([[2.0, 0.2], [3, 1], [2.5, -0.5], [4, 0], [0.5, 1.5], [-2, -0.2], [-3, -1], [-2.5, 0.5], [-4, 0], [-0.5, -1.5]])
y2 = np.array([1.0] * 5 + [-1.0] * 5)
u = max_margin_2d(X2, y2)
assert np.allclose(u, [np.sqrt(0.5), np.sqrt(0.5)], atol=1e-4) and np.isclose(margin(u, X2, y2), np.sqrt(2), atol=1e-4)
cos = [logistic_gd(X2, y2, 5.0, t) for t in [100, 1000, 10000, 40000]]
cos = [v @ u / np.linalg.norm(v) for v in cos]
assert all(a < b for a, b in zip(cos, cos[1:])) and cos[0] < 0.9 and cos[-1] > 0.98, f"logistic GD drifts, slowly, to the max-margin direction {cos}"
assert np.isclose(ridgeless_risk(0.5, 1.0, 0.25), 0.25) and np.isclose(ridgeless_risk(2.0, 1.0, 0.25), 0.75)
for g in [0.5, 2.0, 4.0]:
    sim = simulate_ridgeless(150, int(150 * g), 1.0, 0.25, 15, rng)
    assert np.isclose(sim, ridgeless_risk(g, 1.0, 0.25), rtol=0.15), f"simulation agrees with the asymptotic formula at gamma={g}: {sim}"
gs = [0.5, 0.8, 0.95, 1.05, 1.5, 3.0, 10.0]
r = [ridgeless_risk(g, 1.0, 0.25) for g in gs]
assert r[2] > 3 * r[1] and r[3] > 3 * r[4] and max(r[4:]) < 1.0, "the double-descent peak sits at gamma = 1, and past it the risk stays below the null risk r^2"
print("all good")
`,
solution:md`import numpy as np


def gd_least_squares(X, y, lr, steps, w0=None):
    w = np.zeros(X.shape[1]) if w0 is None else np.array(w0, float)
    n = len(X)
    for _ in range(steps):
        w -= lr * X.T @ (X @ w - y) / n
    return w


def min_norm_solution(X, y):
    return np.linalg.pinv(X) @ y


def logistic_gd(X, y, lr, steps):
    w = np.zeros(X.shape[1])
    n = len(X)
    for _ in range(steps):
        z = y * (X @ w)
        g = -(X * (y * np.exp(-np.logaddexp(0, z)))[:, None]).sum(0) / n
        w -= lr * g
    return w


def margin(w, X, y):
    return float(np.min(y * (X @ w)) / np.linalg.norm(w))


def max_margin_2d(X, y, grid=200000):
    th = np.linspace(0, 2 * np.pi, grid, endpoint=False)
    U = np.stack([np.cos(th), np.sin(th)], 1)
    m = np.min((y[:, None] * X) @ U.T, axis=0)
    return U[np.argmax(m)]


def ridgeless_risk(gamma, r2, sigma2):
    if gamma < 1:
        return sigma2 * gamma / (1 - gamma)
    return r2 * (1 - 1 / gamma) + sigma2 / (gamma - 1)


def simulate_ridgeless(n, d, r2, sigma2, trials, rng):
    out = []
    for _ in range(trials):
        w = rng.standard_normal(d)
        w *= np.sqrt(r2) / np.linalg.norm(w)
        X = rng.standard_normal((n, d))
        y = X @ w + np.sqrt(sigma2) * rng.standard_normal(n)
        out.append(np.sum((np.linalg.pinv(X) @ y - w) ** 2))
    return float(np.mean(out))
`}},
{id:"lt5",title:"Optimisation theory: smoothness, PL, momentum and the edge of stability",
brief:md`
## What classical theory promises

Optimisation theory for machine learning rests on two assumptions. **Smoothness**: the gradient is $L$-Lipschitz, equivalently the Hessian's eigenvalues are at most $L$. **Convexity**, or the stronger $\mu$-strong convexity. Under both, gradient descent with step $1/L$ contracts the error by a factor $1 - \mu/L$ per step, so reaching accuracy $\epsilon$ takes about $\kappa\ln(1/\epsilon)$ steps with condition number $\kappa = L/\mu$. On a quadratic everything is explicit: along the Hessian eigenvector with eigenvalue $\lambda$ the error is multiplied by $1 - \eta\lambda$, so gradient descent converges if and only if $\eta < 2/\lambda_{\max}$.

Neural network losses are not convex. Yet gradient descent reliably drives over-parameterised networks to zero training loss. This module looks at weaker conditions that suffice, at how momentum changes the picture, and at an empirical phenomenon that the classical theory does not predict at all.

## Polyak–Łojasiewicz

The **Polyak–Łojasiewicz (PL) condition** requires the gradient to be large wherever the loss is far from optimal:
$$\tfrac12\lVert\nabla f(x)\rVert^2\ge\mu\big(f(x) - f^*\big).$$
It implies that every stationary point is a global minimum, but it does not imply convexity: $x^2 + 3\sin^2x$ has regions of negative curvature and still satisfies it with $\mu = 1/32$. The proof in this module shows that PL and smoothness alone give the same linear rate, $1 - \mu/L$, as strong convexity. Karimi, Nutini and Schmidt showed that PL is weaker than most of the conditions previously used to prove linear convergence.

Liu, Zhu and Belkin connected this to networks. A wide network's loss satisfies a PL-type condition, which they call PL$^*$, in a ball around initialisation, with $\mu$ set by the smallest eigenvalue of the tangent kernel of the previous modules. Gradient descent never leaves the ball, so it converges linearly. The theory explains why over-parameterisation makes optimisation easy, not just possible: more parameters make the tangent kernel better conditioned.

## Momentum

Heavy-ball momentum adds a fraction of the previous step: $x_{t+1} = x_t - \eta\nabla f(x_t) + \beta(x_t - x_{t-1})$. On a quadratic, Polyak's choice of $\eta$ and $\beta$ makes the contraction factor $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$, so the iteration count drops from $O(\kappa)$ to $O(\sqrt\kappa)$. Nesterov's accelerated gradient achieves the same for all smooth strongly convex functions, and Nemirovski and Yudin's lower bounds show this is optimal for first-order methods. The mechanism is that of a damped oscillator, as Goh's interactive article shows: momentum lets the iterate build speed along shallow directions while damping oscillation along steep ones, and the optimal $\beta$ corresponds to **critical damping**.

:::example Why stochastic gradients limit acceleration
With noisy gradients, momentum also accumulates noise. For stochastic gradient descent the benefit of momentum mostly disappears at small learning rates, where it is equivalent to a rescaled learning rate, and acceleration matters only in the large-batch regime where noise is small. Adam's first moment is momentum in this sense.
:::

## The Hessian, cheaply

The Hessian of a network with a billion parameters cannot be formed, but its product with a vector can: $Hv$ is the directional derivative of the gradient, computable by central differences of two gradients or exactly by automatic differentiation in the cost of about two backward passes. Power iteration on Hessian–vector products finds the top eigenvalue, the **sharpness**; Lanczos iteration gives the whole spectral density. Ghorbani et al. found that network Hessians have a bulk near zero and a few large outliers, whose number roughly matches the number of classes.

## The edge of stability

Classical theory says that a learning rate above $2/\lambda_{\max}$ diverges. Cohen et al. (2021) measured sharpness during full-batch gradient descent on standard architectures and found a two-phase pattern. During **progressive sharpening**, sharpness grows steadily. Once it reaches $2/\eta$, it stops and hovers there: the **edge of stability**. In this regime the loss oscillates from step to step but continues to decrease over longer horizons, behaviour impossible for a quadratic. Gradient descent seems to regulate its own curvature, moving towards regions sharp enough to be on the threshold of instability but no sharper. Damian, Nichani and Lee (2022) gave a mechanism, self-stabilisation: when the iterate oscillates along the top eigenvector, the third-order term of the loss pushes it towards lower sharpness.

:::pitfall Learning rate theory from quadratics
Rules such as "the learning rate must be below 2/L" assume $L$ is fixed. In networks, the learning rate influences which regions training visits and hence the curvature it encounters. Warm-up schedules, for instance, may work partly by letting sharpness adapt before the learning rate gets large.
:::

## The lab

You will verify the $2/\lambda_{\max}$ threshold and the $1 - \mu/L$ rate on quadratics, implement heavy-ball momentum with Polyak's parameters and measure its speed-up, compute the PL constant of a non-convex function and confirm the linear rate, and build Hessian–vector products and power iteration, checking them against an explicitly computed Hessian.
`,
read:[
{min:40,t:"Karimi, Nutini and Schmidt, Linear Convergence of Gradient and Proximal-Gradient Methods Under the Polyak–Łojasiewicz Condition (2016)",u:"https://arxiv.org/abs/1608.04636",req:true},
{min:50,t:"Cohen, Kaur, Li, Kolter and Talwalkar, Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability (2021)",u:"https://arxiv.org/abs/2103.00065",req:true},
{min:45,t:"Liu, Zhu and Belkin, Loss Landscapes and Optimization in Over-Parameterized Non-Linear Systems and Neural Networks (2020)",u:"https://arxiv.org/abs/2003.00307",req:true},
{min:30,t:"Goh, Why Momentum Really Works (Distill, 2017)",u:"https://distill.pub/2017/momentum/",req:false},
{min:35,t:"Ghorbani, Krishnan and Xiao, An Investigation into Neural Net Optimization via Hessian Eigenvalue Density (2019)",u:"https://arxiv.org/abs/1901.10159",req:false},
{min:40,t:"Du, Zhai, Póczos and Singh, Gradient Descent Provably Optimizes Over-parameterized Neural Networks (2018)",u:"https://arxiv.org/abs/1810.02054",req:false}],
ex:[
{t:"num",q:md`A quadratic loss has Hessian eigenvalues 0.5, 4 and 25. Above what learning rate does gradient descent diverge?`,a:0.08,tol:1e-9,why:md`Along eigenvector $i$ the error is multiplied by $1 - \eta\lambda_i$ each step, which exceeds 1 in magnitude once $\eta > 2/\lambda_{\max}$.`},
{t:"num",q:md`On a quadratic with condition number 1000, gradient descent with $\eta = 1/L$ shrinks the error by a factor $1 - 1/\kappa$ per step. How many steps does it take to shrink it by $10^6$?`,a:13809,tol:1,why:md`$\lceil\ln10^{-6}/\ln0.999\rceil$, about $\kappa\ln10^6$.`},
{t:"num",q:md`What is the per-step contraction factor $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ of optimally tuned heavy-ball momentum on a quadratic with $\kappa = 100$? (4 decimal places)`,a:0.818182,tol:2e-4,why:md`$9/11$, against $0.98$ for gradient descent. Momentum replaces $\kappa$ by $\sqrt\kappa$ in the iteration count, which is optimal among first-order methods for this class.`},
{t:"mc",q:md`Cohen et al. tracked the sharpness, the largest Hessian eigenvalue, during full-batch gradient descent on neural networks. What did they observe?`,o:["Sharpness rises until it reaches about 2/η and then hovers there, while the loss keeps decreasing over long horizons despite short-term oscillation, contradicting the quadratic-model prediction of divergence","Sharpness decreases monotonically during training","Sharpness is constant and equal to its value at initialisation","Training always diverges once sharpness exceeds 2/η"],a:0,why:md`Progressive sharpening followed by the edge of stability shows that the classical analysis, which assumes $\eta < 2/L$ everywhere, does not describe how networks are actually trained. Self-stabilisation, studied by Damian et al. (2022), explains the mechanism.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Under the Polyak–Łojasiewicz condition every stationary point is a global minimum","The PL condition implies convexity","f(x) = x² + 3 sin² x satisfies the PL condition","A Hessian–vector product can be computed without forming the Hessian, at the cost of a few gradient evaluations","Wide over-parameterised networks satisfy a PL-type condition in a neighbourhood of initialisation, which Liu, Zhu and Belkin use to prove convergence"],a:[0,2,3,4],why:md`PL is weaker than strong convexity: $x^2 + 3\sin^2x$ has negative curvature in places but no spurious stationary points.`},
{t:"proof",q:md`Let $f$ be $L$-smooth with minimum value $f^*$ and satisfy the PL condition $\tfrac12\lVert\nabla f(x)\rVert^2\ge\mu(f(x) - f^*)$. Prove that gradient descent with step $1/L$ satisfies $f(x_{t+1}) - f^*\le(1 - \mu/L)(f(x_t) - f^*)$.`,sol:md`$L$-smoothness gives the quadratic upper bound $f(y)\le f(x) + \nabla f(x)^\top(y - x) + \tfrac L2\lVert y - x\rVert^2$. With $y = x - \nabla f(x)/L$,
$$f(x_{t+1})\le f(x_t) - \frac1{2L}\lVert\nabla f(x_t)\rVert^2\le f(x_t) - \frac\mu L(f(x_t) - f^*),$$
using PL in the second step. Subtract $f^*$ from both sides. ∎

Convexity is never used. That is the point of Karimi et al.'s paper, and why the PL condition, rather than convexity, is the natural assumption for over-parameterised models.`}
],
lab:{title:"Lab: step sizes, momentum, PL and the Hessian",pkgs:["numpy"],
prompt:md`1. \`gd_quadratic(A, x0, lr, steps)\` for $f(x) = \frac12x^\top Ax$, and \`critical_lr(A)\` $= 2/\lambda_{\max}$.
2. \`heavy_ball(A, x0, lr, beta, steps)\`: $x_{t+1} = x_t - \eta Ax_t + \beta(x_t - x_{t-1})$ with $x_{-1} = x_0$; and \`heavy_ball_params(L, mu)\` returning Polyak's optimal \`(lr, beta)\`: $\eta = 4/(\sqrt L + \sqrt\mu)^2$ and $\beta = ((\sqrt\kappa - 1)/(\sqrt\kappa + 1))^2$.
3. \`f_pl(x)\` $= x^2 + 3\sin^2x$ and its derivative \`g_pl(x)\`; \`pl_constant(f, g, xs, fstar=0.0)\`: the smallest value of $\frac12g^2/(f - f^*)$ over the grid points where $f - f^* > 10^{-12}$; and \`gd_1d(g, x0, lr, steps)\`.
4. \`hvp(grad, w, v, eps=1e-5)\` by central differences of the gradient, and \`top_eigenvalue(grad, w, iters, rng)\`: power iteration from a \`rng.standard_normal\` start, returning the Rayleigh quotient $v^\top Hv$ of the last normalised iterate.`,
starter:md`import numpy as np

def gd_quadratic(A, x0, lr, steps):
    pass

def critical_lr(A):
    pass

def heavy_ball(A, x0, lr, beta, steps):
    pass

def heavy_ball_params(L, mu):
    pass

def f_pl(x):
    pass

def g_pl(x):
    pass

def pl_constant(f, g, xs, fstar=0.0):
    pass

def gd_1d(g, x0, lr, steps):
    pass

def hvp(grad, w, v, eps=1e-5):
    pass

def top_eigenvalue(grad, w, iters, rng):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
A = np.diag([1.0, 10.0, 100.0]); x0 = np.ones(3)
assert np.isclose(critical_lr(A), 0.02)
assert np.linalg.norm(gd_quadratic(A, x0, 0.0199, 3000)) < 1e-3, "just under 2/L converges"
assert np.linalg.norm(gd_quadratic(A, x0, 0.0201, 3000)) > 1e3, "just over 2/L diverges, along the sharpest direction"
for t in [10, 100, 300]:
    assert np.linalg.norm(gd_quadratic(A, x0, 0.01, t)) <= (1 - 1 / 100) ** t * np.linalg.norm(x0) + 1e-12, "lr = 1/L contracts at rate 1 - mu/L"
lr, beta = heavy_ball_params(100.0, 1.0)
assert np.isclose(beta, (9 / 11) ** 2)
hb = np.linalg.norm(heavy_ball(A, x0, lr, beta, 200)); gd = np.linalg.norm(gd_quadratic(A, x0, 0.01, 200))
assert hb < 1e-8 and gd > 1e-2, f"momentum turns kappa into sqrt(kappa) ({hb:.1e} vs {gd:.1e})"
xs = np.linspace(-20, 20, 40001)
mu = pl_constant(f_pl, g_pl, xs)
assert mu >= 1 / 32 and mu < 1, f"x^2 + 3 sin^2 x satisfies PL ({mu:.3f})"
assert np.min(2 + 6 * np.cos(2 * xs)) < 0, "while being non-convex"
x = 3.0
for t in [5, 20, 60]:
    assert f_pl(gd_1d(g_pl, x, 1 / 8, t)) <= (1 - mu / 8) ** t * f_pl(x) + 1e-12, "PL alone gives a linear rate"
grad_q = lambda w: A @ w
v = rng.normal(size=3)
assert np.allclose(hvp(grad_q, x0, v), A @ v, atol=1e-6)
assert np.isclose(top_eigenvalue(grad_q, x0, 50, rng), 100, rtol=1e-4)
X = rng.normal(size=(200, 5)); y = (X[:, 0] > 0).astype(float)
def grad_l(w):
    p = 1 / (1 + np.exp(-X @ w)); return X.T @ (p - y) / len(X)
w = rng.normal(size=5)
p = 1 / (1 + np.exp(-X @ w)); H = (X * (p * (1 - p))[:, None]).T @ X / len(X)
assert np.allclose(hvp(grad_l, w, v[:2].sum() * np.ones(5)), H @ (v[:2].sum() * np.ones(5)), atol=1e-6), "finite-difference HVP equals the exact Hessian product"
assert np.isclose(top_eigenvalue(grad_l, w, 100, rng), np.linalg.eigvalsh(H).max(), rtol=1e-3), "power iteration finds the sharpness without forming H"
print("all good")
`,
solution:md`import numpy as np


def gd_quadratic(A, x0, lr, steps):
    x = np.array(x0, float)
    for _ in range(steps):
        x = x - lr * A @ x
    return x


def critical_lr(A):
    return float(2 / np.max(np.linalg.eigvalsh(A)))


def heavy_ball(A, x0, lr, beta, steps):
    x = np.array(x0, float)
    prev = x.copy()
    for _ in range(steps):
        x, prev = x - lr * A @ x + beta * (x - prev), x
    return x


def heavy_ball_params(L, mu):
    lr = 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2
    k = np.sqrt(L / mu)
    return float(lr), float(((k - 1) / (k + 1)) ** 2)


def f_pl(x):
    return x ** 2 + 3 * np.sin(x) ** 2


def g_pl(x):
    return 2 * x + 3 * np.sin(2 * x)


def pl_constant(f, g, xs, fstar=0.0):
    xs = np.asarray(xs, float)
    gap = f(xs) - fstar
    keep = gap > 1e-12
    return float(np.min(0.5 * g(xs[keep]) ** 2 / gap[keep]))


def gd_1d(g, x0, lr, steps):
    x = float(x0)
    for _ in range(steps):
        x -= lr * g(x)
    return x


def hvp(grad, w, v, eps=1e-5):
    return (grad(w + eps * v) - grad(w - eps * v)) / (2 * eps)


def top_eigenvalue(grad, w, iters, rng):
    v = rng.standard_normal(len(w))
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        hv = hvp(grad, w, v)
        lam = float(v @ hv)
        v = hv / np.linalg.norm(hv)
    return lam
`}},
{id:"lt6",title:"Signal propagation: mean-field theory, criticality and initialisation",
brief:md`
## A random network as a dynamical system

Before any training, a deep network is a composition of random maps, and how it transforms its inputs decides whether it can be trained at all. Poole et al. (2016) and Schoenholz et al. (2017) analysed this with **mean-field theory**, the method statistical physicists use to replace many interacting variables with their average effect. At infinite width each pre-activation in layer $\ell$ is Gaussian, with a variance $q^\ell$ that evolves by a deterministic recursion:
$$q^{\ell+1} = \sigma_w^2\,E_z\big[\phi(\sqrt{q^\ell}z)^2\big] + \sigma_b^2,\qquad z\sim\mathcal N(0, 1),$$
where weights have variance $\sigma_w^2/\text{fan-in}$ and biases variance $\sigma_b^2$. Iterating this **variance map** converges to a fixed point $q^*$, usually within a few layers. For ReLU without biases, $E[\mathrm{relu}(\sqrt qz)^2] = q/2$, so $q$ is preserved exactly when $\sigma_w^2 = 2$: **He initialisation**. Any other choice multiplies the variance by $\sigma_w^2/2$ per layer, which compounds geometrically.

## Correlations, order and chaos

What matters more than one input's scale is how the network treats two inputs. Their correlation $c^\ell$ evolves by its own map, $c^{\ell+1} = \big(\sigma_w^2E[\phi(u_1)\phi(u_2)] + \sigma_b^2\big)/q^*$, with $(u_1, u_2)$ jointly Gaussian with variance $q^*$ and correlation $c^\ell$. $c = 1$ is always a fixed point, and its stability is set by the slope there, which the proof in this module shows is
$$\chi_1 = \sigma_w^2\,E\big[\phi'(\sqrt{q^*}z)^2\big].$$
If $\chi_1 < 1$, the **ordered phase**, nearby inputs are pulled together: all inputs converge to the same representation deep in the network, and the output forgets the input. If $\chi_1 > 1$, the **chaotic phase**, nearby inputs are pushed apart until they reach a fixed correlation $c^* < 1$: small changes in the input are amplified into unrelated outputs. The boundary $\chi_1 = 1$ is the **edge of chaos**. For tanh without biases it is at $\sigma_w^2 = 1$; adding bias variance moves it to larger $\sigma_w^2$.

The same number controls gradients. Backpropagation multiplies by the transposed Jacobian of each layer, whose mean squared singular value is $\chi_1$, so gradient norms grow or shrink like $\chi_1^\ell$. Expressivity going forward and trainability going backward are governed by one quantity.

:::example Depth scales
Near a stable fixed point, deviations decay like $e^{-\ell/\xi}$. For correlations, $\xi_c = -1/\ln\chi_1$, which diverges as $\chi_1\to1$. Schoenholz et al. trained networks of many depths across the $(\sigma_w^2, \sigma_b^2)$ plane and found that networks train only when their depth is at most a few multiples of $\xi_c$. The trainable region is a band around the edge of chaos that narrows as depth grows. This is the same **critical slowing down** that physicists see near a phase transition, where correlation lengths diverge.
:::

## Dynamical isometry

$\chi_1 = 1$ fixes the average squared singular value of the input–output Jacobian, not its spread. Pennington, Schoenholz and Ganguli (2017) used free probability, the theory of spectra of large random matrices, to compute the whole distribution. With Gaussian weights the spread grows with depth even at criticality, so some directions still explode and others vanish. With orthogonal weights and tanh at criticality, the singular values concentrate near 1, which they called **dynamical isometry**, and such networks trained orders of magnitude faster. ReLU networks cannot achieve it with any initialisation, because the derivative is either 0 or 1. Xiao et al. used the same theory to train vanilla convolutional networks with 10,000 layers and no residual connections or normalisation.

## Beyond infinite width

Residual connections and normalisation layers change the picture. A residual network with branches scaled down by depth stays close to the identity at initialisation, avoiding ordered collapse by construction, which is one way to see why ResNets and transformers can be so deep. Mean-field theory is exact at infinite width and fixed depth. At finite width, corrections grow with the ratio of depth to width. Roberts, Yaida and Hanin's book develops this as an effective theory, an expansion in depth over width borrowed from quantum field theory, and shows that representation learning appears only at that next order.

:::pitfall Initialisation is not just variance
Getting $\sigma_w^2$ right keeps the forward variance stable but does not guarantee that the network trains well. Correlation collapse, gradient spread, and the interaction with normalisation all matter. Modern recipes such as small or zero initialisation of residual branches (Fixup, ReZero, and scaled initialisations in transformers) are designed with these effects in mind.
:::

## The lab

You will compute Gaussian expectations by Gauss–Hermite quadrature, iterate the variance and correlation maps, verify that $\chi_1$ is the slope of the correlation map, find ordered and chaotic behaviour in tanh networks, confirm the mean-field predictions with a simulated random network of width 1000, locate the edge of chaos by bisection, and see ReLU signals survive 50 layers only at $\sigma_w^2 = 2$.
`,
read:[
{min:45,t:"Poole, Lahiri, Raghu, Sohl-Dickstein and Ganguli, Exponential Expressivity in Deep Neural Networks through Transient Chaos (2016)",u:"https://arxiv.org/abs/1606.05340",req:true},
{min:45,t:"Schoenholz, Gilmer, Ganguli and Sohl-Dickstein, Deep Information Propagation (2017)",u:"https://arxiv.org/abs/1611.01232",req:true},
{min:30,t:"He, Zhang, Ren and Sun, Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification (2015)",u:"https://arxiv.org/abs/1502.01852",req:true},
{min:40,t:"Pennington, Schoenholz and Ganguli, Resurrecting the Sigmoid in Deep Learning through Dynamical Isometry (2017)",u:"https://arxiv.org/abs/1711.04735",req:false},
{min:120,t:"Roberts, Yaida and Hanin, The Principles of Deep Learning Theory, chapters 1–5 (2021, free)",u:"https://arxiv.org/abs/2106.10165",req:false},
{min:35,t:"Xiao et al., Dynamical Isometry and a Mean Field Theory of CNNs: How to Train 10,000-Layer Vanilla Convolutional Neural Networks (2018)",u:"https://arxiv.org/abs/1806.05393",req:false}],
ex:[
{t:"num",q:md`A deep ReLU network without biases is initialised with $\sigma_w^2 = 1.9$ instead of 2. By what factor has the pre-activation variance changed after 50 layers? (4 decimal places)`,a:0.076945,tol:2e-4,why:md`Each layer multiplies the variance by $\sigma_w^2/2 = 0.95$, and $0.95^{50}\approx0.077$. Small errors compound geometrically with depth, which is why He initialisation matters.`},
{t:"num",q:md`Near the ordered fixed point, correlations approach 1 like $e^{-\ell/\xi_c}$ with depth scale $\xi_c = -1/\ln\chi_1$. What is $\xi_c$ when $\chi_1 = 0.9$? (4 decimal places)`,a:9.491222,tol:2e-3,why:md`$-1/\ln0.9$. Schoenholz et al. found that networks deeper than a few multiples of $\xi_c$ cannot be trained, and that $\xi_c$ diverges at the edge of chaos, $\chi_1 = 1$.`},
{t:"num",q:md`For a linear network ($\phi(x) = x$), what is the fixed point of the variance map $q\mapsto\sigma_w^2q + \sigma_b^2$ with $\sigma_w^2 = 0.5$ and $\sigma_b^2 = 0.1$?`,a:0.2,tol:1e-9,why:md`$q^* = \sigma_b^2/(1 - \sigma_w^2)$.`},
{t:"mc",q:md`Pennington, Schoenholz and Ganguli asked what more than $\chi_1 = 1$ is needed for very deep networks to train fast. What was their answer?`,o:["Dynamical isometry: the whole singular value spectrum of the input–output Jacobian should concentrate near 1, which orthogonal weights achieve for tanh at criticality but which no initialisation achieves for ReLU","Only the mean squared singular value matters, which χ1 = 1 already fixes","Batch normalisation is required","Very deep networks cannot be trained without residual connections"],a:0,why:md`$\chi_1$ controls the mean squared singular value. With Gaussian weights the spread of the spectrum still grows with depth, so gradients along some directions explode or vanish.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["For tanh networks without biases, the edge of chaos is at σ_w² = 1","In the chaotic phase, two nearby inputs become decorrelated with depth","In the ordered phase, all inputs map to nearly the same representation deep in the network","He initialisation for ReLU sets σ_w² = 2 so that the forward variance is preserved","Mean-field predictions for random networks become exact only at depth one"],a:[0,1,2,3],why:md`Mean-field theory is exact at infinite width for any fixed depth. Its corrections scale like depth divided by width, the expansion parameter of Roberts, Yaida and Hanin.`},
{t:"proof",q:md`Let $u_1, u_2$ be jointly Gaussian with mean zero, variances $q$ and covariance $qc$, and define the correlation map $c' = \big(\sigma_w^2E[\phi(u_1)\phi(u_2)] + \sigma_b^2\big)/q^*$ at the fixed point $q = q^*$. Using Price's theorem, $\partial E[g(u_1, u_2)]/\partial\operatorname{Cov}(u_1, u_2) = E[\partial_1\partial_2g(u_1, u_2)]$, prove that the slope of the map at $c = 1$ equals $\chi_1 = \sigma_w^2E[\phi'(\sqrt{q^*}z)^2]$.`,sol:md`The covariance is $qc$, so by the chain rule and Price's theorem with $g = \phi(u_1)\phi(u_2)$,
$$\frac{dc'}{dc} = \frac{\sigma_w^2}{q^*}\cdot q^*\,E[\phi'(u_1)\phi'(u_2)] = \sigma_w^2E[\phi'(u_1)\phi'(u_2)].$$
At $c = 1$ the two variables coincide, $u_1 = u_2 = \sqrt{q^*}z$, so the slope is $\sigma_w^2E[\phi'(\sqrt{q^*}z)^2] = \chi_1$. ∎

Since $c = 1$ is always a fixed point, $\chi_1 < 1$ makes it stable (ordered phase) and $\chi_1 > 1$ unstable (chaotic phase). $\chi_1$ is also the factor by which the squared norm of a backpropagated gradient changes per layer, so the same number governs both forward expressivity and backward trainability.`}
],
lab:{title:"Lab: mean-field signal propagation and the edge of chaos",pkgs:["numpy"],
prompt:md`Expectations over $z\sim\mathcal N(0, 1)$ use 80-point probabilists' Gauss–Hermite quadrature, already provided as \`Z\` and \`WZ\` (weights normalised to sum to 1).

1. \`gauss_expect(f)\`, \`variance_map(q, phi, sw2, sb2)\`, \`fixed_point_q(phi, sw2, sb2, q0=1.0, iters=500)\` by iteration, and \`chi1(q, dphi, sw2)\`.
2. \`corr_map(c, q, phi, sw2, sb2)\`: two-dimensional quadrature with $u_1 = \sqrt qz_1$ and $u_2 = \sqrt q(cz_1 + \sqrt{1 - c^2}z_2)$; and \`deep_corr(c0, depth, q, phi, sw2, sb2)\` returning the list of \`depth + 1\` correlations.
3. \`simulate_pair(x1, x2, depth, width, phi, sw2, sb2, rng)\`: propagate two inputs through a random network. Layer 1 takes the raw inputs; later layers apply \`phi\` first. Weights have variance \`sw2 / fan_in\`, drawn with \`rng.standard_normal((fan_in, width))\` before the biases. Return the lists of pre-activation second moments $q$ of the first input and of correlations, one entry per layer.
4. \`edge_of_chaos_sw2(phi, dphi, sb2, lo=0.5, hi=5.0, iters=60)\`: bisection on $\sigma_w^2$ for $\chi_1(q^*) = 1$.`,
starter:md`import numpy as np

WZ = WZ / WZ.sum()

def gauss_expect(f):
    pass

def variance_map(q, phi, sw2, sb2):
    pass

def fixed_point_q(phi, sw2, sb2, q0=1.0, iters=500):
    pass

def chi1(q, dphi, sw2):
    pass

def corr_map(c, q, phi, sw2, sb2):
    pass

def deep_corr(c0, depth, q, phi, sw2, sb2):
    pass

def simulate_pair(x1, x2, depth, width, phi, sw2, sb2, rng):
    pass

def edge_of_chaos_sw2(phi, dphi, sb2, lo=0.5, hi=5.0, iters=60):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
dt = lambda x: 1 - np.tanh(x) ** 2
relu = lambda x: np.maximum(x, 0)
assert np.isclose(gauss_expect(lambda z: z ** 2), 1) and np.isclose(gauss_expect(lambda z: z ** 4), 3)
assert np.isclose(gauss_expect(lambda z: relu(z) ** 2), 0.5), "E[relu(z)^2] = 1/2"
assert np.isclose(variance_map(3.0, relu, 2.0, 0.0), 3.0), "He initialisation preserves the forward variance"
q = fixed_point_q(np.tanh, 4.0, 0.05)
assert np.isclose(variance_map(q, np.tanh, 4.0, 0.05), q, atol=1e-8)
assert np.isclose(corr_map(1.0, q, np.tanh, 4.0, 0.05), 1.0, atol=1e-8), "c = 1 is always a fixed point"
eps = 1e-4
slope = (1 - corr_map(1 - eps, q, np.tanh, 4.0, 0.05)) / eps
assert np.isclose(slope, chi1(q, dt, 4.0), rtol=0.02), "chi_1 is the slope of the correlation map at c = 1"
chaos = deep_corr(0.5, 40, q, np.tanh, 4.0, 0.05)
assert chi1(q, dt, 4.0) > 1 and chaos[-1] < 0.3 and abs(chaos[-1] - chaos[-2]) < 1e-3, "chaotic phase: nearby inputs decorrelate to c* < 1"
q2 = fixed_point_q(np.tanh, 1.0, 0.3)
order = deep_corr(0.2, 40, q2, np.tanh, 1.0, 0.3)
assert chi1(q2, dt, 1.0) < 1 and order[-1] > 0.9999, "ordered phase: every input collapses onto one"
x1 = rng.normal(size=100); x2 = 0.5 * x1 + np.sqrt(0.75) * rng.normal(size=100)
qs, cs = simulate_pair(x1, x2, 30, 1000, np.tanh, 4.0, 0.05, rng)
assert abs(np.mean(qs[-10:]) - q) < 0.15 * q and abs(np.mean(cs[-10:]) - chaos[-1]) < 0.08, "a finite random network obeys the mean-field theory"
qs, cs = simulate_pair(x1, x2, 30, 1000, np.tanh, 1.0, 0.3, rng)
assert cs[-1] > 0.99
assert abs(edge_of_chaos_sw2(np.tanh, dt, 0.0) - 1.0) < 0.03, "with no bias, the tanh edge of chaos is sigma_w^2 = 1"
e = edge_of_chaos_sw2(np.tanh, dt, 0.05)
assert 1.6 < e < 1.9 and np.isclose(chi1(fixed_point_q(np.tanh, e, 0.05), dt, e), 1, atol=1e-3)
assert edge_of_chaos_sw2(np.tanh, dt, 0.3) > e, "more bias variance needs more weight variance to stay critical"
r = []
for sw2 in [2.0, 1.5]:
    qs, _ = simulate_pair(x1, x2, 50, 500, relu, sw2, 0.0, rng)
    r.append(qs[-1] / qs[0])
assert 0.4 < r[0] < 2.5 and r[1] < 1e-4, f"ReLU signals survive 50 layers only at sigma_w^2 = 2 ({r})"
print("all good")
`,
solution:md`import numpy as np

Z, WZ = np.polynomial.hermite_e.hermegauss(80)
WZ = WZ / WZ.sum()


def gauss_expect(f):
    return float(np.sum(WZ * f(Z)))


def variance_map(q, phi, sw2, sb2):
    return sw2 * gauss_expect(lambda z: phi(np.sqrt(q) * z) ** 2) + sb2


def fixed_point_q(phi, sw2, sb2, q0=1.0, iters=500):
    q = q0
    for _ in range(iters):
        q = variance_map(q, phi, sw2, sb2)
    return q


def chi1(q, dphi, sw2):
    return sw2 * gauss_expect(lambda z: dphi(np.sqrt(q) * z) ** 2)


def corr_map(c, q, phi, sw2, sb2):
    z1, z2 = Z[:, None], Z[None, :]
    w = WZ[:, None] * WZ[None, :]
    u1 = np.sqrt(q) * z1
    u2 = np.sqrt(q) * (c * z1 + np.sqrt(max(1 - c * c, 0.0)) * z2)
    return float((sw2 * np.sum(w * phi(u1) * phi(u2)) + sb2) / q)


def deep_corr(c0, depth, q, phi, sw2, sb2):
    cs = [c0]
    for _ in range(depth):
        cs.append(corr_map(cs[-1], q, phi, sw2, sb2))
    return cs


def simulate_pair(x1, x2, depth, width, phi, sw2, sb2, rng):
    h = np.stack([x1, x2])
    qs, cs = [], []
    for _ in range(depth):
        W = rng.standard_normal((h.shape[1], width)) * np.sqrt(sw2 / h.shape[1])
        b = rng.standard_normal(width) * np.sqrt(sb2)
        pre = (phi(h) if len(qs) else h) @ W + b
        qs.append(float(np.mean(pre[0] ** 2)))
        cs.append(float(np.mean(pre[0] * pre[1]) / np.sqrt(np.mean(pre[0] ** 2) * np.mean(pre[1] ** 2))))
        h = pre
    return qs, cs


def edge_of_chaos_sw2(phi, dphi, sb2, lo=0.5, hi=5.0, iters=60):
    for _ in range(iters):
        mid = (lo + hi) / 2
        if chi1(fixed_point_q(phi, mid, sb2), dphi, mid) < 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`How many samples in $[0, 1]$ make the two-sided Hoeffding bound guarantee accuracy 0.02 with probability 0.95?`,a:4612,tol:0,why:md`$n\ge\ln(40)/(2\times0.0004) = 4611.1$.`},
{t:"num",q:md`What is the ReLU step kernel $(\pi - \theta)/(2\pi)$ for vectors at angle $\pi/2$?`,a:0.25,tol:1e-9,why:md`One quarter.`},
{t:"num",q:md`What is the asymptotic ridgeless excess risk at $\gamma = 4$ with $r^2 = 1$ and $\sigma^2 = 0.25$? (4 decimal places)`,a:0.833333,tol:2e-4,why:md`$1 - 1/4 + 0.25/3$.`},
{t:"num",q:md`What is the largest stable learning rate for gradient descent on a quadratic whose sharpest Hessian eigenvalue is 40?`,a:0.05,tol:1e-9,why:md`$2/40$.`},
{t:"num",q:md`What is the KL divergence between $\mathcal N(w, s^2I)$ and $\mathcal N(0, s^2I)$ when $\lVert w\rVert^2 = 50$ and $s = 0.5$?`,a:100,tol:1e-9,why:md`$\lVert w\rVert^2/(2s^2)$.`},
{t:"mc",q:md`Which explanation for the generalisation of deep networks is ruled out by Zhang et al.'s random-label experiments?`,o:["That the hypothesis class realised by the architecture is too small to fit arbitrary labels","That the optimiser's implicit bias matters","That flat minima generalise better","That data-dependent bounds can be non-vacuous"],a:0,why:md`The same architecture fits random labels, so capacity alone cannot be the reason.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["In the NTK regime the network behaves like its linearisation around initialisation","Logistic-loss gradient descent on separable data converges in direction to the max-margin classifier","The PL condition requires convexity","He initialisation sets σ_w² = 2 for ReLU","At the edge of stability sharpness hovers around 2/η"],a:[0,1,3,4],why:md`PL does not require convexity.`},
{t:"proof",q:md`Prove that the PAC-Bayes-kl bound is never looser than McAllester's bound: if $\mathrm{kl}(\hat L\Vert L)\le\epsilon$ for Bernoulli parameters, then $L\le\hat L + \sqrt{\epsilon/2}$.`,sol:md`Pinsker's inequality for Bernoulli distributions states $\mathrm{kl}(q\Vert p)\ge2(q - p)^2$. So $2(\hat L - L)^2\le\epsilon$, giving $|L - \hat L|\le\sqrt{\epsilon/2}$ and in particular $L\le\hat L + \sqrt{\epsilon/2}$. ∎

The largest $L$ consistent with $\mathrm{kl}(\hat L\Vert L)\le\epsilon$ is therefore at most $\hat L + \sqrt{\epsilon/2}$, which is McAllester's form with $\epsilon = (\mathrm{KL} + \ln(2\sqrt n/\delta))/n$. When $\hat L$ is near zero Pinsker is loose, since $\mathrm{kl}(0\Vert p) = -\ln(1 - p)\approx p$, and the kl bound scales like $\epsilon$ rather than $\sqrt\epsilon$.`}
]},
project:{hours:30,title:"Theory against practice: bound, linearise and initialise a real network",
brief:md`Test three theories from this course against networks you train yourself, on MNIST or CIFAR-10 with a free notebook GPU.

**Requirements**

1. **A non-vacuous bound.** Replicate the core of Dziugaite and Roy (2017): train a multilayer perceptron on binary MNIST, then optimise a PAC-Bayes-kl bound over a diagonal Gaussian posterior centred near the trained weights, with the prior centred at the initialisation and a union bound over a grid of prior scales. Report the bound, the stochastic test error and the test error of the mean network. Repeat with random labels and report what the bound says.
2. **Lazy or not.** For a two-layer network at widths from 64 to 16,384, measure the relative weight change during training, the change of the empirical NTK, and the gap between the network and its linearisation on held-out points. Repeat under the maximal update parameterisation (μP) and contrast the two.
3. **Trainability phase diagram.** For tanh networks of depth 10 to 200, sweep $\sigma_w^2$ at fixed $\sigma_b^2$, train each briefly and plot test accuracy as a heat map. Overlay the mean-field prediction of the edge of chaos and a band of a few depth scales $\xi_c$ around it.
4. **Double descent.** Produce a model-wise double-descent curve with random-features regression or small networks, with label noise, and show how ridge regularisation changes it.

**Write-up (five pages):** for each experiment, the theoretical prediction, what you observed, and where the theory's assumptions break.`,
rubric:["A correctly computed non-vacuous PAC-Bayes bound, with the random-label control","Lazy-training measurements across widths and parameterisations","A trainability phase diagram with the mean-field overlay","A double-descent curve and the effect of regularisation","Clear comparison of theory with experiment"]}
});
