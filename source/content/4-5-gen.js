DE.course({
id:"gen",code:"DE 405",zone:4,order:5,title:"Generative Models",
tagline:"Latent-variable models and EM, variational autoencoders, autoregressive models and normalising flows, GANs, diffusion and flow matching, and how to evaluate what a generator has learned.",
modeled:[["Stanford CS236 Deep Generative Models","https://deepgenerativemodels.github.io/"],["MIT 6.S184 Flow Matching and Diffusion Models","https://diffusion.csail.mit.edu/"]],
texts:[["Murphy, Probabilistic Machine Learning: Advanced Topics (free)","https://probml.github.io/pml-book/book2.html"],["Bishop and Bishop, Deep Learning: Foundations and Concepts (free to read online)","https://www.bishopbook.com/"],["Tomczak, Deep Generative Modeling, 2nd ed. (Springer, 2024)","https://link.springer.com/book/10.1007/978-3-031-64087-2"]],
prereq:["dl","pgm"],
intro:md`A classifier learns $p(y\mid x)$; a generative model learns $p(x)$ itself, well enough to sample new images, sounds, molecules or text from it. This course covers the five families that have each, at some point, been the state of the art: latent-variable models fitted by EM and variational inference, autoregressive models and normalising flows with exact likelihoods, adversarial networks, and diffusion and flow-matching models, which now generate most images, video and audio. It ends with the hard question of how to tell whether a generator is any good, and whether it has merely memorised its training data.

It follows Stanford's CS236 and MIT's 6.S184, with the original papers as primary sources. DE 404 covered autoregressive language models; this course concentrates on continuous data.

**Format.** Seven modules, each with a lab built on models whose exact answers are known (linear-Gaussian VAEs, finite datasets with exact denoisers, Gaussian mixtures with exact scores), so every claim in the briefings is checked numerically.`,
modules:[
{id:"gm1",title:"Generative modelling: likelihood, divergences and latent variables",
brief:md`
## What it means to model data

A discriminative model answers a question about an input: is this a cat, what is the next word, how much will this house sell for. A **generative model** learns the distribution of the inputs themselves, $p(x)$, well enough to do three things: **sample** new examples, **evaluate** how probable an example is, and sometimes **represent** examples through latent variables that explain them. Few models do all three well. Each family in this course makes a different bargain among them, and the bargain explains most of its strengths and failures.

| Family | Exact likelihood | Fast sampling | Latent representation |
|---|---|---|---|
| Autoregressive | yes | no (sequential) | no |
| Normalising flow | yes | yes | yes, same dimension |
| VAE | lower bound | yes | yes |
| GAN | no | yes | yes |
| Diffusion / flow matching | bound or ODE estimate | many steps | noise as latent |

## Maximum likelihood is a divergence

Fitting $p_\theta$ by maximising the average log-likelihood of the data is equivalent, with infinite data, to minimising the **forward** Kullback–Leibler divergence
$$\operatorname{KL}(p_{\text{data}}\,\|\,p_\theta) = \mathbb E_{p_{\text{data}}}[\log p_{\text{data}}(x) - \log p_\theta(x)],$$
since the first term does not depend on $\theta$. This divergence is infinite if $p_\theta$ assigns zero probability anywhere the data has mass, so maximum likelihood is **mass-covering**: it spreads probability over every mode, even at the cost of putting mass between modes, where there is no data.

The **reverse** divergence, $\operatorname{KL}(p_\theta\,\|\,p_{\text{data}})$, punishes the opposite error, generating where there is no data, and tolerates ignoring modes. It is **mode-seeking**. Fit a single Gaussian to a two-humped distribution and forward KL straddles both humps, while reverse KL settles on one. The lab computes both. Variational inference uses reverse KL; GANs, as module 4 shows, minimise something closer to a symmetric divergence. Much of the qualitative behaviour of generative models (blurry VAE samples, sharp but mode-dropping GANs) traces back to which divergence they effectively minimise.

:::check A model of handwritten digits never generates the digit 7. Which divergence punishes this more severely?
The forward KL: the data has mass on sevens where the model has (near) zero, so $\log p_\theta$ there is very negative. The reverse KL only evaluates the model's own samples, so it never notices the missing mode.
:::

## Latent variables

Real data has structure that a simple distribution cannot capture: images of faces vary by identity, pose, lighting and expression. A **latent-variable model** posits hidden causes $z$ with a simple prior $p(z)$, and a simple conditional $p_\theta(x\mid z)$, so the marginal
$$p_\theta(x) = \int p(z)\,p_\theta(x\mid z)\,dz$$
can be very complex. The simplest is the **Gaussian mixture**: $z$ picks one of $K$ components, and $x\mid z$ is Gaussian. Factor analysis and probabilistic PCA use a continuous Gaussian $z$ and a linear map. Variational autoencoders (module 2) use a neural network for the map.

The difficulty is inference. Fitting needs the posterior $p_\theta(z\mid x)$, how likely each hidden cause is given the data, and computing it means evaluating the integral above, which is intractable for anything beyond simple models.

## Expectation–maximisation

For models where the posterior is tractable, **EM** (Dempster, Laird and Rubin, 1977) fits by alternating two steps. The **E-step** computes the posterior over $z$ for each data point under the current parameters; for a mixture, these are the **responsibilities**, $r_{ik} = \pi_k\mathcal N(x_i;\mu_k,\Sigma_k)/\sum_j\pi_j\mathcal N(x_i;\mu_j,\Sigma_j)$. The **M-step** re-estimates parameters as if those soft assignments were observed: weighted means, weighted covariances, and mixing weights equal to average responsibilities.

The proof in the exercises shows why this works. For any distribution $q(z)$,
$$\log p_\theta(x) = \underbrace{\mathbb E_q[\log p_\theta(x, z) - \log q(z)]}_{\text{ELBO}} + \operatorname{KL}(q\,\|\,p_\theta(z\mid x)).$$
The E-step makes the KL zero, so the lower bound touches the likelihood; the M-step raises the bound; so the likelihood never decreases. EM is **coordinate ascent** on the ELBO. The same identity, with $q$ restricted to a tractable family when the exact posterior is unavailable, is variational inference, which you met in DE 302 and which becomes the VAE in the next module.

:::pitfall EM's guarantee is local
The likelihood never decreases, but EM can converge to a poor local maximum, and with mixtures it can collapse a component onto a single point, where its variance goes to zero and the likelihood to infinity. In practice: several random restarts, k-means++ initialisation (DE 303), and a small ridge on each covariance, as in the lab.
:::

## Measuring a density model

Likelihoods of high-dimensional data are tiny numbers, so they are reported as **bits per dimension**: negative log-likelihood in nats divided by $D\ln2$. For images with 8-bit pixels, a continuous density must be compared with a discrete one fairly, so the data is **dequantised** by adding uniform noise within each pixel's bin, which makes the continuous likelihood a lower bound on the discrete one. A model that knew nothing would need 8 bits per dimension; good image models of CIFAR-10 need under 3.

:::example Likelihood is not sample quality
Theis, van den Oord and Bethge (2016) built a mixture that puts 99% of its weight on pure noise and 1% on an excellent model. Its log-likelihood is at most $\log100\approx4.6$ nats worse than the good model's, which is negligible spread over thousands of dimensions, yet 99 out of 100 samples are noise. Conversely, a model that memorises the training set has superb samples and terrible test likelihood. Likelihood, sample quality and generalisation are three different things, and module 7 is about measuring them separately.
:::

## What the lab builds

You implement a numerically stable log-sum-exp, the multivariate Gaussian log-density via Cholesky factorisation, and EM for full-covariance Gaussian mixtures, checking that the log-likelihood never decreases and that well-separated clusters are recovered. Then you convert likelihoods to bits per dimension and fit a single Gaussian to a bimodal density by forward and reverse KL, watching one cover both modes and the other choose a mode.
`,
read:[
{min:120,t:"Murphy, Probabilistic Machine Learning: Advanced Topics (2023), chapter 20 on generative models (overview)",u:"https://probml.github.io/pml-book/book2.html",req:true},
{min:90,t:"Bishop, Pattern Recognition and Machine Learning (2006), chapter 9 on mixture models and EM",u:"https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/",req:true},
{min:30,t:"Theis, van den Oord and Bethge, A note on the evaluation of generative models (2016)",u:"https://arxiv.org/abs/1511.01844",req:true},
{min:60,t:"Dempster, Laird and Rubin, Maximum Likelihood from Incomplete Data via the EM Algorithm (1977)",u:"https://doi.org/10.1111/j.2517-6161.1977.tb01600.x",req:false},
{min:30,t:"Minka, Divergence measures and message passing (2005)",u:"https://www.microsoft.com/en-us/research/publication/divergence-measures-and-message-passing/",req:false}],
ex:[
{t:"num",q:md`A model assigns a 32×32 RGB image a negative log-likelihood of 3,000 nats. What is that in bits per dimension? (4 decimal places)`,a:1.408882,tol:2e-4,why:md`$3000/(3072\ln2)\approx1.409$. Bits per dimension makes likelihoods comparable across image sizes.`},
{t:"num",q:md`A mixture has two equally weighted unit-variance Gaussian components with means 0 and 2. What is the responsibility of the first component for the point $x = 0$? (4 decimal places)`,a:0.880797,tol:2e-4,why:md`$\frac{e^0}{e^0 + e^{-2}} = \sigma(2)\approx0.8808$.`},
{t:"num",q:md`What is $\operatorname{KL}(\operatorname{Bern}(0.5)\,\|\,\operatorname{Bern}(0.9))$ in nats? (4 decimal places)`,a:0.510826,tol:2e-4,why:md`$0.5\ln\frac{0.5}{0.9} + 0.5\ln\frac{0.5}{0.1}\approx0.5108$.`},
{t:"mc",q:md`Maximising the average log-likelihood of data under a model $p_\theta$ is equivalent to minimising which quantity, in the limit of infinite data?`,o:[md`$\operatorname{KL}(p_{\text{data}}\,\|\,p_\theta)$, the forward KL divergence`,md`$\operatorname{KL}(p_\theta\,\|\,p_{\text{data}})$, the reverse KL divergence`,"The Jensen–Shannon divergence","The Wasserstein distance"],a:0,why:md`$\operatorname{KL}(p_{\text{data}}\|p_\theta) = -H(p_{\text{data}}) - \mathbb E_{p_{\text{data}}}\log p_\theta$, and the entropy term does not depend on $\theta$. Forward KL heavily penalises assigning low probability to real data, so maximum-likelihood models spread mass to cover every mode.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Each EM iteration cannot decrease the log-likelihood","EM is guaranteed to find the global maximum of the likelihood","Fitting a unimodal Gaussian to a bimodal distribution by reverse KL tends to lock onto one mode","High likelihood guarantees high sample quality","Latent-variable models express a complex marginal as an integral over simple conditionals"],a:[0,2,4],why:md`EM finds a local maximum (or saddle). Theis et al. show that likelihood and sample quality can be almost independent: a model can have excellent likelihood and poor samples, or the reverse.`},
{t:"proof",q:md`For a latent-variable model $p_\theta(x, z)$ and any distribution $q(z)$, prove that $\log p_\theta(x) = \mathbb E_q[\log p_\theta(x, z) - \log q(z)] + \operatorname{KL}(q(z)\,\|\,p_\theta(z\mid x))$. Deduce that EM's E-step (setting $q = p_{\theta_t}(z\mid x)$) followed by its M-step cannot decrease $\log p_\theta(x)$.`,sol:md`Since $p_\theta(x, z) = p_\theta(x)p_\theta(z\mid x)$,
$$\mathbb E_q[\log p_\theta(x, z) - \log q(z)] = \log p_\theta(x) + \mathbb E_q\Big[\log\frac{p_\theta(z\mid x)}{q(z)}\Big] = \log p_\theta(x) - \operatorname{KL}(q\,\|\,p_\theta(z\mid x)),$$
which rearranges to the identity. Call the first term $\mathcal L(q, \theta)$, the evidence lower bound; it is a lower bound because KL is non-negative.

E-step: with $q_t = p_{\theta_t}(z\mid x)$ the KL is 0, so $\mathcal L(q_t, \theta_t) = \log p_{\theta_t}(x)$. M-step: $\theta_{t+1}$ maximises $\mathcal L(q_t, \theta)$, so $\mathcal L(q_t, \theta_{t+1})\ge\mathcal L(q_t, \theta_t)$. Then
$$\log p_{\theta_{t+1}}(x)\ge\mathcal L(q_t, \theta_{t+1})\ge\mathcal L(q_t, \theta_t) = \log p_{\theta_t}(x). \;∎$$`}
],
lab:{title:"Lab: Gaussian mixtures by EM, bits per dimension, and forward versus reverse KL",pkgs:["numpy"],
prompt:md`1. \`logsumexp(a, axis=-1)\`, stable.
2. \`log_gaussian(X, mu, S)\`: log-density of each row of \`X\` under $\mathcal N(\mu, S)$, using a Cholesky factor rather than an explicit inverse.
3. \`gmm_logpdf(X, pi, mu, S)\` for a mixture with weights \`pi\`, means \`mu\` \`(K, d)\` and covariances \`S\` \`(K, d, d)\`.
4. \`gmm_em(X, K, iters, seed=0, reg=1e-6)\`: initialise the means at \`K\` distinct data points chosen with \`np.random.default_rng(seed)\`, every covariance at the data covariance plus \`reg\` times the identity, and equal weights. Run \`iters\` EM iterations, recording the total log-likelihood *before* each M-step. Return \`(pi, mu, S, history)\`.
5. \`bits_per_dim(nll_nats, D)\` and \`dequantized_bpd(logp_unit, D)\`: bits per dimension for 8-bit data scaled to $[0, 1]^D$, given a continuous log-density there (uniform dequantisation adds $D\ln256$ nats).
6. \`fit_forward_kl(xs, p)\`: the Gaussian minimising $\operatorname{KL}(p\,\|\,q)$ for a density tabulated on a grid (match the moments). \`reverse_kl(xs, p, m, s)\` by quadrature, and \`fit_reverse_kl(xs, p, means, sds)\` by grid search, returning \`(m, s)\`.`,
starter:md`import numpy as np

def logsumexp(a, axis=-1):
    pass

def log_gaussian(X, mu, S):
    pass

def gmm_logpdf(X, pi, mu, S):
    pass

def gmm_em(X, K, iters, seed=0, reg=1e-6):
    pass

def bits_per_dim(nll_nats, D):
    pass

def dequantized_bpd(logp_unit, D):
    pass

def fit_forward_kl(xs, p):
    pass

def reverse_kl(xs, p, m, s):
    pass

def fit_reverse_kl(xs, p, means, sds):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
assert np.isclose(logsumexp(np.array([1000.0, 1000.0])), 1000 + np.log(2))
X = rng.normal(size=(5, 2)); mu = np.array([0.3, -0.2]); S = np.array([[2.0, 0.5], [0.5, 1.0]])
Si = np.linalg.inv(S); D = X - mu
ref = -0.5 * np.einsum('ij,jk,ik->i', D, Si, D) - 0.5 * np.log(np.linalg.det(S)) - np.log(2 * np.pi)
assert np.allclose(log_gaussian(X, mu, S), ref)
true_mu = np.array([[-4.0, 0.0], [4.0, 1.0], [0.0, 6.0]])
lab = rng.choice(3, 600, p=[0.5, 0.3, 0.2])
Xd = true_mu[lab] + rng.normal(size=(600, 2)) * 0.7
pi, mu, S, hist = gmm_em(Xd, 3, 60, seed=1)
assert np.all(np.diff(hist) > -1e-6), "EM never decreases the log-likelihood"
order = np.argsort(mu[:, 0] * 10 + mu[:, 1])
assert np.allclose(mu[order], true_mu[np.argsort(true_mu[:, 0] * 10 + true_mu[:, 1])], atol=0.25)
assert np.allclose(np.sort(pi), [0.2, 0.3, 0.5], atol=0.06)
assert np.isclose(gmm_logpdf(Xd, pi, mu, S).sum(), hist[-1], rtol=1e-3)
assert np.isclose(bits_per_dim(3072 * np.log(2) * 3.0, 3072), 3.0)
assert np.isclose(dequantized_bpd(0.0, 1), 8.0), "a uniform density on the unit cube costs 8 bits per 8-bit dimension"
xs = np.linspace(-10, 10, 2001)
p = 0.5 * np.exp(-0.5 * (xs + 3) ** 2) / np.sqrt(2 * np.pi) + 0.5 * np.exp(-0.5 * (xs - 3) ** 2) / np.sqrt(2 * np.pi)
m, s = fit_forward_kl(xs, p)
assert abs(m) < 1e-6 and abs(s - np.sqrt(10)) < 1e-3, "forward KL matches moments: it covers both modes"
mr, sr = fit_reverse_kl(xs, p, np.linspace(-5, 5, 41), np.linspace(0.5, 4, 36))
assert abs(abs(mr) - 3) < 0.3 and abs(sr - 1) < 0.2, "reverse KL seeks one mode"
assert reverse_kl(xs, p, mr, sr) < reverse_kl(xs, p, m, s)
print("all good")
`,
solution:md`import numpy as np

def logsumexp(a, axis=-1):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(a - m), axis=axis))

def log_gaussian(X, mu, S):
    d = X.shape[1]
    L = np.linalg.cholesky(S)
    z = np.linalg.solve(L, (X - mu).T)
    return -0.5 * np.sum(z ** 2, axis=0) - np.sum(np.log(np.diag(L))) - 0.5 * d * np.log(2 * np.pi)

def gmm_logpdf(X, pi, mu, S):
    comp = np.stack([np.log(pi[k]) + log_gaussian(X, mu[k], S[k]) for k in range(len(pi))], axis=1)
    return logsumexp(comp, axis=1)

def gmm_em(X, K, iters, seed=0, reg=1e-6):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    mu = X[rng.choice(n, K, replace=False)].copy()
    S = np.array([np.cov(X.T) + reg * np.eye(d) for _ in range(K)])
    pi = np.full(K, 1.0 / K)
    hist = []
    for _ in range(iters):
        comp = np.stack([np.log(pi[k]) + log_gaussian(X, mu[k], S[k]) for k in range(K)], axis=1)
        ll = logsumexp(comp, axis=1)
        hist.append(float(ll.sum()))
        R = np.exp(comp - ll[:, None])
        Nk = R.sum(axis=0)
        pi = Nk / n
        mu = (R.T @ X) / Nk[:, None]
        for k in range(K):
            D = X - mu[k]
            S[k] = (R[:, k, None] * D).T @ D / Nk[k] + reg * np.eye(d)
    return pi, mu, S, hist

def bits_per_dim(nll_nats, D):
    return nll_nats / (D * np.log(2))

def dequantized_bpd(logp_unit, D):
    return (-logp_unit + D * np.log(256)) / (D * np.log(2))

def fit_forward_kl(xs, p):
    w = p / p.sum()
    m = np.sum(w * xs)
    return m, np.sqrt(np.sum(w * (xs - m) ** 2))

def reverse_kl(xs, p, m, s):
    dx = xs[1] - xs[0]
    q = np.exp(-0.5 * ((xs - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    ok = q > 1e-300
    return float(np.sum(q[ok] * (np.log(q[ok]) - np.log(np.maximum(p[ok], 1e-300)))) * dx)

def fit_reverse_kl(xs, p, means, sds):
    best = min((reverse_kl(xs, p, m, s), m, s) for m in means for s in sds)
    return best[1], best[2]
`}},
{id:"gm2",title:"Variational autoencoders",
brief:md`
## Amortised variational inference

The previous module ended with an identity: for any $q(z)$, $\log p_\theta(x) = \operatorname{ELBO}(q, \theta) + \operatorname{KL}(q\,\|\,p_\theta(z\mid x))$. EM sets $q$ to the exact posterior, which requires a tractable model. If $p_\theta(x\mid z)$ is a deep network, the posterior has no closed form, and classical variational inference would optimise a separate $q$ for every data point, a costly inner loop.

The **variational autoencoder** (Kingma and Welling, 2014; Rezende, Mohamed and Wierstra, 2014) replaces that inner loop with a second network, the **encoder** $q_\phi(z\mid x)$, that predicts the variational parameters for any $x$ in one pass. This is **amortised inference**: the cost of inference is paid once, during training, and spread over all future inputs. The **decoder** $p_\theta(x\mid z)$ maps latents back to data. Both are trained together to maximise the ELBO, written as
$$\mathcal L(\theta, \phi; x) = \underbrace{\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]}_{\text{reconstruction}} - \underbrace{\operatorname{KL}(q_\phi(z\mid x)\,\|\,p(z))}_{\text{regularisation}}.$$
The first term asks that latents sampled from the encoder reconstruct the input; the second asks that the encoder's distributions stay close to the prior, so that sampling $z\sim p(z)$ and decoding produces realistic data.

With a diagonal Gaussian encoder $q = \mathcal N(\mu, \operatorname{diag}\sigma^2)$ and a standard normal prior, the KL has a closed form:
$$\operatorname{KL} = \tfrac12\sum_j\big(\sigma_j^2 + \mu_j^2 - 1 - \log\sigma_j^2\big).$$

## The reparameterisation trick

Training needs $\nabla_\phi\,\mathbb E_{q_\phi}[f(z)]$, but the expectation is over a distribution that depends on $\phi$, so one cannot simply differentiate the samples. The **score-function** or REINFORCE estimator, $\mathbb E_q[f(z)\nabla_\phi\log q_\phi(z)]$, is unbiased and works for any distribution, including discrete ones, but its variance is often enormous because it uses only the value of $f$, not its slope.

The **reparameterisation trick** writes the sample as a deterministic function of the parameters and independent noise: $z = \mu + \sigma\odot\varepsilon$ with $\varepsilon\sim\mathcal N(0, I)$. Now $\mathbb E_q[f(z)] = \mathbb E_\varepsilon[f(\mu + \sigma\odot\varepsilon)]$, and the gradient moves inside the expectation and flows through $f$ by ordinary backpropagation. The lab measures both estimators on the same problem; the reparameterised one has a small fraction of the variance. This trick is the reason VAEs train with plain stochastic gradient descent, and the same idea, *move the randomness to an input*, reappears in diffusion training and in reinforcement learning's pathwise gradients.

:::check Why can't the reparameterisation trick be applied directly to a categorical latent variable?
Sampling a category is a step function of the parameters, so its derivative is zero almost everywhere. Workarounds include the Gumbel-softmax relaxation and the straight-through estimator used by VQ-VAE.
:::

## Where the gap comes from

The ELBO falls short of $\log p_\theta(x)$ by $\operatorname{KL}(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x))$. Cremer, Li and Duvenaud (2018) split this into two parts: the **approximation gap**, because the best member of the variational family (say, diagonal Gaussians) still differs from the true posterior, and the **amortisation gap**, because the encoder does not output the best member for every $x$. The lab uses a linear-Gaussian model where everything is exact, so you can see the approximation gap directly: when the true posterior is correlated, a diagonal $q$ leaves a strict gap even at its best.

**Importance weighting** narrows the gap without changing $q$. Draw $K$ samples and average the weights $w_k = p(x, z_k)/q(z_k)$ inside the log:
$$\mathcal L_K = \mathbb E\Big[\log\frac1K\sum_{k=1}^Kw_k\Big].$$
This is still a lower bound (Jensen), equals the ELBO at $K = 1$, increases with $K$, and approaches $\log p(x)$. Burda, Grosse and Salakhutdinov's **IWAE** trains with it; it is also the standard way to *estimate* a VAE's test log-likelihood.

## Failure modes

**Blurry samples.** With a Gaussian decoder of fixed variance, the reconstruction term is a squared error, and a decoder uncertain between several sharp outputs minimises squared error by predicting their average. Combined with the mass-covering forward KL, VAEs tend to produce plausible but soft images.

**Posterior collapse.** A sufficiently powerful decoder, such as an autoregressive one, can model the data without using $z$ at all. The cheapest way to satisfy the KL term is then $q_\phi(z\mid x) = p(z)$ for every $x$: the latent carries no information. Remedies include annealing the KL weight from 0 to 1, limiting the decoder, and **free bits**, which stop penalising the KL below a threshold.

:::pitfall The KL weight is a choice, not a constant
**$\beta$-VAE** (Higgins et al., 2017) multiplies the KL by $\beta > 1$, which encourages more independent, sometimes interpretable latent factors at the cost of reconstruction. Setting $\beta < 1$ does the reverse. Either way, the objective is no longer a bound on $\log p(x)$, so likelihoods reported with $\beta\ne1$ are not comparable.
:::

## The VAE's second life

Pure VAEs are no longer state of the art for samples, but their encoder–decoder structure is everywhere. **VQ-VAE** (van den Oord et al., 2017) uses a discrete codebook of latent vectors and a learned autoregressive prior over the codes. The autoencoders inside **latent diffusion** models such as Stable Diffusion (module 7) are VAEs with a small KL weight and adversarial and perceptual losses, used to compress images by a factor of about 48 before diffusion runs in the latent space. Learning compressed latent representations remains the VAE's most important job.

:::example Reading a VAE's numbers
A VAE on binarised MNIST reports an ELBO of $-85$ nats and an IWAE estimate with $K = 5000$ of $-80$ nats. The 5-nat gap is the inference gap, how much the encoder's $q$ misses the true posterior, and the second number is the better estimate of $\log p(x)$. If a paper reports only the ELBO, its model may be better than it looks.
:::

## What the lab builds

In a linear-Gaussian model with known likelihood and posterior, you compute the Gaussian KL, the ELBO in closed form and by Monte Carlo with reparameterised samples, and the IWAE bound. You verify that the ELBO is tight for the exact posterior, strictly loose for a diagonal approximation to a correlated posterior, and that IWAE closes the gap as $K$ grows. Finally you compare reparameterisation and score-function gradient estimators.
`,
read:[
{min:45,t:"Kingma and Welling, Auto-Encoding Variational Bayes (2014)",u:"https://arxiv.org/abs/1312.6114",req:true},
{min:120,t:"Kingma and Welling, An Introduction to Variational Autoencoders (2019)",u:"https://arxiv.org/abs/1906.02691",req:true},
{min:40,t:"Burda, Grosse and Salakhutdinov, Importance Weighted Autoencoders (2016)",u:"https://arxiv.org/abs/1509.00519",req:true},
{min:40,t:"Rezende, Mohamed and Wierstra, Stochastic Backpropagation and Approximate Inference in Deep Generative Models (2014)",u:"https://arxiv.org/abs/1401.4082",req:false},
{min:30,t:"Higgins et al., beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework (2017)",u:"https://openreview.net/forum?id=Sy2fzU9gl",req:false},
{min:30,t:"van den Oord, Vinyals and Kavukcuoglu, Neural Discrete Representation Learning (VQ-VAE, 2017)",u:"https://arxiv.org/abs/1711.00937",req:false}],
ex:[
{t:"num",q:md`What is $\operatorname{KL}(\mathcal N(0, 4)\,\|\,\mathcal N(0, 1))$ in nats? (4 decimal places)`,a:0.806853,tol:2e-4,why:md`$\tfrac12(\sigma^2 + \mu^2 - 1 - \ln\sigma^2) = \tfrac12(4 - 1 - \ln4)\approx0.8069$.`},
{t:"num",q:md`What is $\operatorname{KL}(\mathcal N((1, 1), I)\,\|\,\mathcal N(0, I))$?`,a:1,tol:1e-9,why:md`With unit variances only the mean term remains: $\tfrac12\|\mu\|^2 = 1$.`},
{t:"num",q:md`In the linear-Gaussian model $z\sim\mathcal N(0, 1)$, $x\mid z\sim\mathcal N(wz + b, I)$ with $\|w\|^2 = 3$, what is the posterior variance of $z$ given $x$?`,a:0.25,tol:1e-9,why:md`$(1 + \|w\|^2/\sigma^2)^{-1} = 1/4$, whatever $x$ is. The lab uses this model because its exact posterior and likelihood are known.`},
{t:"mc",q:md`What does the reparameterisation trick achieve?`,o:[md`Writing $z = \mu + \sigma\odot\varepsilon$ with $\varepsilon\sim\mathcal N(0, I)$ moves the randomness out of the parameters, so gradients of $\mathbb E_q[f(z)]$ can flow through $f$ with low variance`,"It makes the posterior exact","It removes the KL term from the ELBO","It allows discrete latent variables"],a:0,why:md`The alternative, the score-function (REINFORCE) estimator, is unbiased but typically far noisier, as the lab measures. Discrete latents cannot be reparameterised this way, which is why VQ-VAE uses a straight-through estimator.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The gap between log-likelihood and the ELBO is the KL from q to the true posterior","The IWAE bound with K = 1 equals the ELBO","A diagonal Gaussian q can exactly match any posterior","Posterior collapse is when the decoder ignores z and q matches the prior","VAE samples tend to be blurry partly because a Gaussian likelihood averages over plausible outputs"],a:[0,1,3,4],why:md`A diagonal q cannot represent posterior correlations; the gap that remains is the amortisation and approximation error the lab exhibits.`},
{t:"proof",q:md`Let $w_k = p(x, z_k)/q(z_k)$ with $z_1, \ldots, z_K$ drawn independently from $q$, and $\mathcal L_K = \mathbb E\big[\log\frac1K\sum_kw_k\big]$. Prove that $\mathcal L_K\le\log p(x)$, and that $\mathcal L_1$ is the ELBO.`,sol:md`Each $w_k$ has $\mathbb E_q[w_k] = \int q(z)\frac{p(x, z)}{q(z)}\,dz = p(x)$, so $\mathbb E\big[\frac1K\sum_kw_k\big] = p(x)$. Since log is concave, Jensen's inequality gives
$$\mathcal L_K = \mathbb E\Big[\log\frac1K\sum_kw_k\Big]\le\log\mathbb E\Big[\frac1K\sum_kw_k\Big] = \log p(x).$$
For $K = 1$, $\mathcal L_1 = \mathbb E_q[\log p(x, z) - \log q(z)]$, the ELBO. Burda et al. further show $\mathcal L_K\le\mathcal L_{K+1}$ and that $\mathcal L_K\to\log p(x)$ when the weights are bounded, because the average concentrates around $p(x)$ as $K$ grows. ∎`}
],
lab:{title:"Lab: the ELBO, importance-weighted bounds and gradient estimators in an exactly solvable model",pkgs:["numpy"],
prompt:md`The model is linear-Gaussian: $z\sim\mathcal N(0, I_k)$ and $x\mid z\sim\mathcal N(Wz + b, s_2I)$, so $p(x) = \mathcal N(b, WW^\top + s_2I)$.

1. \`gaussian_kl(mu, logvar)\`: $\operatorname{KL}(\mathcal N(\mu, \operatorname{diag}e^{\text{logvar}})\,\|\,\mathcal N(0, I))$ over the last axis.
2. \`log_normal(x, mean, var)\`: diagonal Gaussian log-density summed over the last axis (broadcasting).
3. \`log_marginal(x, W, b, s2)\` and \`exact_posterior(x, W, b, s2)\` returning \`(mean, cov)\`.
4. \`elbo_analytic(x, W, b, s2, mu_q, logvar_q)\`: the ELBO for a diagonal Gaussian \`q\`, in closed form.
5. \`log_weights(x, W, b, s2, mu_q, logvar_q, n, rng)\`: draw \`n\` reparameterised samples $z = \mu + \sigma\varepsilon$ with \`rng.standard_normal((n, k))\` and return $\log p(x, z) - \log q(z)$ for each. Then \`elbo_mc(...)\` (their mean) and \`iwae_bound(x, W, b, s2, mu_q, logvar_q, K, rng)\` (a stable log-mean-exp of \`K\` weights).
6. \`reparam_grad(f_prime, mu, n, rng)\` and \`score_function_grad(f, mu, n, rng)\`: per-sample estimates of $\frac{d}{d\mu}\mathbb E_{z\sim\mathcal N(\mu, 1)}[f(z)]$, each from \`n\` draws of \`rng.standard_normal(n)\`.`,
starter:md`import numpy as np

def gaussian_kl(mu, logvar):
    pass

def log_normal(x, mean, var):
    pass

def log_marginal(x, W, b, s2):
    pass

def exact_posterior(x, W, b, s2):
    pass

def elbo_analytic(x, W, b, s2, mu_q, logvar_q):
    pass

def log_weights(x, W, b, s2, mu_q, logvar_q, n, rng):
    pass

def elbo_mc(x, W, b, s2, mu_q, logvar_q, n, rng):
    pass

def iwae_bound(x, W, b, s2, mu_q, logvar_q, K, rng):
    pass

def reparam_grad(f_prime, mu, n, rng):
    pass

def score_function_grad(f, mu, n, rng):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
assert np.isclose(gaussian_kl(np.zeros(3), np.zeros(3)), 0)
assert np.isclose(gaussian_kl(np.array([1.0]), np.array([0.0])), 0.5)
assert np.isclose(gaussian_kl(np.array([0.0]), np.array([np.log(4.0)])), 0.5 * (4 - 1 - np.log(4)))
D = 5
W1 = rng.normal(size=(D, 1)); b = rng.normal(size=D); s2 = 0.3
z = rng.normal(size=1); x = W1 @ z + b + np.sqrt(s2) * rng.normal(size=D)
lp = log_marginal(x, W1, b, s2)
mpost, cpost = exact_posterior(x, W1, b, s2)
lv = np.log(np.diag(cpost))
assert np.isclose(elbo_analytic(x, W1, b, s2, mpost, lv), lp), "the ELBO is tight when q is the exact posterior"
w = log_weights(x, W1, b, s2, mpost, lv, 7, rng)
assert np.allclose(w, lp), "with the exact posterior every importance weight equals p(x)"
assert elbo_analytic(x, W1, b, s2, mpost + 0.5, lv) < lp
W2 = rng.normal(size=(D, 2)); x2 = W2 @ rng.normal(size=2) + b + np.sqrt(s2) * rng.normal(size=D)
lp2 = log_marginal(x2, W2, b, s2)
m2, c2 = exact_posterior(x2, W2, b, s2)
assert abs(c2[0, 1]) > 1e-3
e2 = elbo_analytic(x2, W2, b, s2, m2, np.log(np.diag(c2)))
assert e2 < lp2, "a diagonal q cannot match a correlated posterior: a strict gap remains"
assert abs(elbo_mc(x2, W2, b, s2, m2, np.log(np.diag(c2)), 40000, rng) - e2) < 0.02, "Monte Carlo ELBO agrees with the closed form"
mq, lq = m2 + 0.3, np.log(np.diag(c2)) + 0.5
r = np.random.default_rng(1)
b1 = np.mean([iwae_bound(x2, W2, b, s2, mq, lq, 1, r) for _ in range(2000)])
b10 = np.mean([iwae_bound(x2, W2, b, s2, mq, lq, 10, r) for _ in range(2000)])
b200 = np.mean([iwae_bound(x2, W2, b, s2, mq, lq, 200, r) for _ in range(300)])
assert b1 < b10 < b200 <= lp2 + 0.01, "the IWAE bound tightens as K grows"
assert abs(b1 - elbo_analytic(x2, W2, b, s2, mq, lq)) < 0.05
f = lambda z: z ** 2; fp = lambda z: 2 * z
gr = reparam_grad(fp, 1.5, 20000, np.random.default_rng(2)); gs = score_function_grad(f, 1.5, 20000, np.random.default_rng(3))
assert abs(gr.mean() - 3) < 0.05 and abs(gs.mean() - 3) < 0.25, "both estimators are unbiased for d/dmu E[z^2] = 2 mu"
assert gs.var() > 4 * gr.var(), "the score-function estimator has much higher variance"
print("all good")
`,
solution:md`import numpy as np

def gaussian_kl(mu, logvar):
    return 0.5 * np.sum(np.exp(logvar) + mu ** 2 - 1 - logvar, axis=-1)

def log_normal(x, mean, var):
    return -0.5 * np.sum(np.log(2 * np.pi * var) + (x - mean) ** 2 / var, axis=-1)

def log_marginal(x, W, b, s2):
    C = W @ W.T + s2 * np.eye(len(b))
    d = x - b
    _, logdet = np.linalg.slogdet(C)
    return float(-0.5 * (d @ np.linalg.solve(C, d) + logdet + len(b) * np.log(2 * np.pi)))

def exact_posterior(x, W, b, s2):
    k = W.shape[1]
    cov = np.linalg.inv(np.eye(k) + W.T @ W / s2)
    return cov @ W.T @ (x - b) / s2, cov

def elbo_analytic(x, W, b, s2, mu_q, logvar_q):
    var_q = np.exp(logvar_q)
    r = x - b - W @ mu_q
    rec = -0.5 * len(b) * np.log(2 * np.pi * s2) - (r @ r + np.sum((W ** 2) @ var_q)) / (2 * s2)
    return float(rec - gaussian_kl(mu_q, logvar_q))

def log_weights(x, W, b, s2, mu_q, logvar_q, n, rng):
    eps = rng.standard_normal((n, len(mu_q)))
    z = mu_q + np.exp(0.5 * logvar_q) * eps
    lp = log_normal(z, 0.0, 1.0) + log_normal(x, z @ W.T + b, s2)
    lq = log_normal(z, mu_q, np.exp(logvar_q))
    return lp - lq

def elbo_mc(x, W, b, s2, mu_q, logvar_q, n, rng):
    return float(np.mean(log_weights(x, W, b, s2, mu_q, logvar_q, n, rng)))

def iwae_bound(x, W, b, s2, mu_q, logvar_q, K, rng):
    lw = log_weights(x, W, b, s2, mu_q, logvar_q, K, rng)
    m = lw.max()
    return float(m + np.log(np.mean(np.exp(lw - m))))

def reparam_grad(f_prime, mu, n, rng):
    z = mu + rng.standard_normal(n)
    return f_prime(z)

def score_function_grad(f, mu, n, rng):
    z = mu + rng.standard_normal(n)
    return f(z) * (z - mu)
`}},
{id:"gm3",title:"Exact likelihood: autoregressive models and normalising flows",
brief:md`
## Two ways to get the likelihood exactly

VAEs settle for a bound. Two families instead compute $\log p(x)$ exactly, which makes training plain maximum likelihood and makes model comparison honest. **Autoregressive models** factorise the joint distribution with the chain rule. **Normalising flows** transform a simple distribution through an invertible map and track how the map stretches volume. They are closely related, and some of the best flows are autoregressive models in disguise.

## Autoregressive models

Any distribution over $x = (x_1, \ldots, x_D)$ can be written exactly as
$$p(x) = \prod_{i=1}^Dp(x_i\mid x_{<i}).$$
Model each conditional with a network and the likelihood is a product of $D$ easy terms. You have already met the most successful example: a language model is an autoregressive model over tokens (DE 404). For images, **PixelRNN** and **PixelCNN** (van den Oord et al., 2016) order pixels in raster scan and model each sub-pixel's 256 intensities with a softmax. They held the best image likelihoods for years.

The price is in sampling. Training and density evaluation run in parallel with masking, because all the conditionals can be computed at once from the true data. But generating requires $D$ sequential passes, one per dimension: 3,072 for a 32×32 colour image. Order also matters: raster order is arbitrary for images, and a poor order makes conditionals hard to learn.

**MADE** (Germain et al., 2015) shows how to make an ordinary fully connected network autoregressive with masks. Assign each input a degree $1, \ldots, D$ and each hidden unit a degree; allow a connection only from lower or equal degree into a hidden unit, and only from strictly lower degree into output $i$. Then output $i$ can depend only on inputs before $i$, and one forward pass gives all $D$ conditionals. The lab builds these masks and checks the property by computing the network's Jacobian, which must be strictly lower-triangular.

:::check Why must the output connections use "strictly less than" while hidden connections use "less than or equal to"?
Output $i$ must not see input $i$ itself. If hidden units of degree $i$ could feed output $i$, information from input $i$ (which reaches degree-$i$ hidden units) would leak to it.
:::

## Change of variables

A normalising flow draws $z$ from a simple base density, usually $\mathcal N(0, I)$, and sets $x = g(z)$ for an invertible, differentiable $g$. With $f = g^{-1}$,
$$\log p_X(x) = \log p_Z(f(x)) + \log|\det J_f(x)|.$$
The Jacobian term corrects for how $f$ expands or compresses space: probability mass is conserved, so where the map compresses, density rises. Composing $L$ simple invertible layers gives an expressive map, and the log-determinants simply add.

Three requirements pull against each other: each layer must be invertible, its Jacobian determinant must be cheap (a general one costs $O(D^3)$), and it must be expressive. Every flow architecture is a different answer.

## Coupling layers

**RealNVP** (Dinh, Sohl-Dickstein and Bengio, 2017) splits the coordinates into two halves using a binary mask. The masked half passes through unchanged. The other half is scaled and shifted by amounts computed from the first:
$$y_{\bar m} = x_{\bar m}\odot\exp(s(x_m)) + t(x_m),\qquad y_m = x_m.$$
The Jacobian is triangular, with ones for the passed-through half and $e^{s}$ for the transformed half, so $\log|\det J| = \sum s$. Inversion is just as cheap, $x_{\bar m} = (y_{\bar m} - t(y_m))\odot e^{-s(y_m)}$, because $y_m = x_m$ lets us recompute $s$ and $t$. Crucially, $s$ and $t$ can be any neural networks; they are never inverted. Alternating masks let every coordinate be transformed by some layer. **Glow** (Kingma and Dhariwal, 2018) added learned invertible 1×1 convolutions to mix channels between couplings.

## Autoregressive flows

Make the scale and shift of dimension $i$ depend on all earlier dimensions and you get an **autoregressive flow**. The Jacobian is again triangular. The **masked autoregressive flow** (Papamakarios, Pavlakou and Murray, 2017) uses MADE to compute all shifts and scales from $x$ in one pass, so density evaluation is fast but sampling is sequential. The **inverse autoregressive flow** (Kingma et al., 2016) computes them from $z$, so sampling is fast but evaluating the density of an arbitrary $x$ is sequential. This is the same trade-off as autoregressive models, now as a property of a map, and it is why IAF suits VAE posteriors (sampling) and MAF suits density estimation.

:::pitfall High likelihood does not mean in-distribution
Nalisnick et al. (2019) trained flows on CIFAR-10 and found they assign *higher* likelihood to SVHN house numbers, which they never saw. Likelihood is dominated by low-level statistics such as smoothness, and simpler images score higher. Using a density model's likelihood as an out-of-distribution detector requires corrections, such as comparing against a reference model.
:::

## Where flows went

Discrete-layer flows hit a ceiling: equal dimensions everywhere, constrained architectures, and samples that lagged GANs. Their ideas survived in two forms. **Continuous normalising flows** define $g$ by integrating an ODE, $\dot x = v_\theta(x, t)$, where invertibility is automatic and the log-density evolves by the trace of the Jacobian. Training them by simulation was slow, until **flow matching** (module 6) found a way to train $v_\theta$ without simulating, and flows returned as one of the leading image and video generators. Meanwhile, autoregressive modelling, discrete rather than continuous, became the foundation of language models.

:::example A one-line flow
If $z\sim\mathcal N(0, 1)$ and $x = 2z + 1$, then $x\sim\mathcal N(1, 4)$, and the formula gives $\log p_X(x) = \log\mathcal N((x - 1)/2; 0, 1) - \log2$. The $-\log2$ says the map doubles lengths, halving density. A coupling layer is a data-dependent version of the same arithmetic, applied to half the coordinates at a time.
:::

## What the lab builds

You implement an affine coupling layer with its inverse and log-determinant, stack alternating layers into a flow, and verify three things numerically: exact invertibility, agreement of the log-determinant with a finite-difference Jacobian, and that the flow's density integrates to one over the plane. Then you build MADE's masks and confirm the autoregressive property from the network's Jacobian.
`,
read:[
{min:90,t:"Papamakarios, Nalisnick, Rezende, Mohamed and Lakshminarayanan, Normalizing Flows for Probabilistic Modeling and Inference (2021)",u:"https://arxiv.org/abs/1912.02762",req:true},
{min:40,t:"Dinh, Sohl-Dickstein and Bengio, Density Estimation using Real NVP (2017)",u:"https://arxiv.org/abs/1605.08803",req:true},
{min:30,t:"Germain, Gregor, Murray and Larochelle, MADE: Masked Autoencoder for Distribution Estimation (2015)",u:"https://arxiv.org/abs/1502.03509",req:true},
{min:40,t:"van den Oord, Kalchbrenner and Kavukcuoglu, Pixel Recurrent Neural Networks (2016)",u:"https://arxiv.org/abs/1601.06759",req:false},
{min:30,t:"Kingma and Dhariwal, Glow: Generative Flow with Invertible 1x1 Convolutions (2018)",u:"https://arxiv.org/abs/1807.03039",req:false},
{min:30,t:"Papamakarios, Pavlakou and Murray, Masked Autoregressive Flow for Density Estimation (2017)",u:"https://arxiv.org/abs/1705.07057",req:false}],
ex:[
{t:"num",q:md`An affine coupling layer applies log-scales $s = (0.5, -0.2)$ to the two transformed coordinates of a point. What is the log-absolute-determinant of its Jacobian there?`,a:0.3,tol:1e-9,why:md`The Jacobian is triangular with diagonal entries 1 (passed-through coordinates) and $e^{s_i}$, so the log-determinant is $\sum_is_i = 0.3$.`},
{t:"num",q:md`If $z\sim\mathcal N(0, 1)$ and $x = 2z + 1$, what is the density of $x$ at $x = 1$? (4 decimal places)`,a:0.199471,tol:2e-4,why:md`$p_x(1) = p_z(0)\,|dz/dx| = \frac1{\sqrt{2\pi}}\cdot\frac12\approx0.1995$.`},
{t:"num",q:md`An autoregressive model generates 32×32 RGB images one sub-pixel at a time. How many sequential network evaluations does one sample take?`,a:3072,tol:0,why:md`$32\times32\times3$. Likelihood evaluation, by contrast, takes one parallel pass with masking, the same asymmetry as language-model training versus decoding.`},
{t:"mc",q:md`Why are coupling layers the workhorse of normalising flows?`,o:["Their Jacobian is triangular, so its determinant is a product of diagonal terms, and their inverse is as cheap as the forward pass, while the scale and shift networks can be arbitrary","They are the only invertible neural network layers","They make the latent space lower-dimensional","They avoid the need for a base distribution"],a:0,why:md`A general $d\times d$ determinant costs $O(d^3)$; the coupling structure makes it $O(d)$, and the conditioner networks never need to be inverted.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A masked autoregressive flow evaluates densities in one pass but samples sequentially","An inverse autoregressive flow samples in one pass but evaluates densities of arbitrary points sequentially","Normalising flows require the latent dimension to equal the data dimension","MADE enforces the autoregressive property by masking weight matrices","Flows always assign higher likelihood to in-distribution data than to out-of-distribution data"],a:[0,1,2,3],why:md`Nalisnick et al. (2019) found that flows trained on CIFAR-10 assign higher likelihood to SVHN, an out-of-distribution dataset: likelihood is not a reliable novelty detector.`},
{t:"proof",q:md`Let $f = f_L\circ\cdots\circ f_1$ be a composition of invertible differentiable maps, $z = f(x)$ with $z\sim p_Z$. Prove that $\log p_X(x) = \log p_Z(f(x)) + \sum_{\ell=1}^L\log|\det J_{f_\ell}(h_{\ell-1})|$, where $h_0 = x$ and $h_\ell = f_\ell(h_{\ell-1})$.`,sol:md`For one invertible map, the change-of-variables formula gives $p_X(x) = p_Z(f(x))\,|\det J_f(x)|$: probability mass in a small region is preserved, and the Jacobian determinant is the factor by which $f$ scales volume.

By the chain rule, $J_f(x) = J_{f_L}(h_{L-1})\cdots J_{f_1}(h_0)$, and the determinant of a product is the product of determinants, so $|\det J_f(x)| = \prod_\ell|\det J_{f_\ell}(h_{\ell-1})|$. Taking logs:
$$\log p_X(x) = \log p_Z(f(x)) + \sum_\ell\log|\det J_{f_\ell}(h_{\ell-1})|.$$
So each layer only needs to report its own log-determinant, which is how the lab's \`flow_forward\` accumulates them. ∎`}
],
lab:{title:"Lab: a RealNVP-style flow and a MADE network",pkgs:["numpy"],
prompt:md`1. \`mlp(h, p)\`: $\tanh(hW_1 + b_1)W_2 + b_2$ with parameters in a dictionary.
2. \`coupling_forward(x, mask, ps, pt)\`: with $x_m = x\odot\text{mask}$, $s = \tanh(\operatorname{mlp}(x_m, p_s))\odot(1 - \text{mask})$ and $t = \operatorname{mlp}(x_m, p_t)\odot(1 - \text{mask})$, return $y = x_m + (1 - \text{mask})\odot(x\odot e^s + t)$ and the per-row log-determinant. \`coupling_inverse(y, mask, ps, pt)\` inverts it.
3. \`flow_forward(x, layers)\` and \`flow_inverse(z, layers)\` for a list of \`(mask, ps, pt)\`, and \`flow_logprob(x, layers)\` with a standard normal base.
4. \`made_masks(D, hidden)\`: inputs get degrees $1, \ldots, D$; hidden unit $j$ of each layer gets degree $(j\bmod(D - 1)) + 1$; a hidden connection is allowed when the receiving degree is at least the sending degree, and an output connection to output $i$ only from degrees strictly below $i$. Return one \`(fan_in, fan_out)\` 0/1 mask per weight matrix.
5. \`made_forward(x, Ws, masks)\`: tanh hidden layers, linear output, every weight multiplied by its mask.`,
starter:md`import numpy as np

def mlp(h, p):
    pass

def coupling_forward(x, mask, ps, pt):
    pass

def coupling_inverse(y, mask, ps, pt):
    pass

def flow_forward(x, layers):
    pass

def flow_inverse(z, layers):
    pass

def flow_logprob(x, layers):
    pass

def made_masks(D, hidden):
    pass

def made_forward(x, Ws, masks):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
def P(d, h, scale=0.8): return {"W1": rng.normal(size=(d, h)) * scale, "b1": rng.normal(size=h) * 0.1, "W2": rng.normal(size=(h, d)) * scale, "b2": rng.normal(size=d) * 0.1}
d = 2
masks = [np.array([1.0, 0.0]), np.array([0.0, 1.0])] * 2
layers = [(m, P(d, 16), P(d, 16)) for m in masks]
x = rng.normal(size=(50, d))
y, ld = coupling_forward(x, masks[0], layers[0][1], layers[0][2])
assert np.allclose(y[:, 0], x[:, 0]), "masked coordinates pass through unchanged"
assert np.allclose(coupling_inverse(y, masks[0], layers[0][1], layers[0][2]), x), "the coupling layer inverts exactly"
z, ldt = flow_forward(x, layers)
assert np.allclose(flow_inverse(z, layers), x)
def jac_logdet(x0):
    e = 1e-6; J = np.zeros((d, d))
    for j in range(d):
        a = x0.copy(); a[j] += e; c = x0.copy(); c[j] -= e
        J[:, j] = (flow_forward(a[None], layers)[0][0] - flow_forward(c[None], layers)[0][0]) / (2 * e)
    return np.log(abs(np.linalg.det(J)))
for i in range(3):
    assert abs(jac_logdet(x[i]) - ldt[i]) < 1e-5, "the log-determinant must match the numerical Jacobian"
g = np.linspace(-16, 16, 321); dx = g[1] - g[0]
G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
mass = np.exp(flow_logprob(G, layers)).sum() * dx * dx
assert abs(mass - 1) < 0.02, "the flow density integrates to one"
ms = made_masks(4, [12, 12])
assert [m.shape for m in ms] == [(4, 12), (12, 12), (12, 4)]
Ws = [rng.normal(size=m.shape) for m in ms]
x0 = rng.normal(size=4); J = np.zeros((4, 4))
for j in range(4):
    a = x0.copy(); a[j] += 1e-6; c = x0.copy(); c[j] -= 1e-6
    J[:, j] = (made_forward(a[None], Ws, ms)[0] - made_forward(c[None], Ws, ms)[0]) / 2e-6
assert np.allclose(np.triu(J), 0, atol=1e-8), "output i may depend only on inputs before i"
assert np.abs(J[3, :3]).min() > 1e-8, "and the last output should actually use all earlier inputs"
assert np.allclose(made_forward(x0[None], Ws, ms)[0, 0], 0), "the first output has no inputs to depend on"
print("all good")
`,
solution:md`import numpy as np

def mlp(h, p):
    return np.tanh(h @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]

def coupling_forward(x, mask, ps, pt):
    xm = x * mask
    s = np.tanh(mlp(xm, ps)) * (1 - mask)
    t = mlp(xm, pt) * (1 - mask)
    y = xm + (1 - mask) * (x * np.exp(s) + t)
    return y, s.sum(axis=-1)

def coupling_inverse(y, mask, ps, pt):
    ym = y * mask
    s = np.tanh(mlp(ym, ps)) * (1 - mask)
    t = mlp(ym, pt) * (1 - mask)
    return ym + (1 - mask) * (y - t) * np.exp(-s)

def flow_forward(x, layers):
    logdet = np.zeros(x.shape[0])
    for mask, ps, pt in layers:
        x, ld = coupling_forward(x, mask, ps, pt)
        logdet = logdet + ld
    return x, logdet

def flow_inverse(z, layers):
    for mask, ps, pt in reversed(layers):
        z = coupling_inverse(z, mask, ps, pt)
    return z

def flow_logprob(x, layers):
    z, logdet = flow_forward(x, layers)
    d = x.shape[1]
    return -0.5 * np.sum(z ** 2, axis=1) - 0.5 * d * np.log(2 * np.pi) + logdet

def made_masks(D, hidden):
    m_in = np.arange(1, D + 1)
    ms, prev = [], m_in
    for h in hidden:
        m = np.arange(h) % max(1, D - 1) + 1
        ms.append((m[None, :] >= prev[:, None]).astype(float))
        prev = m
    ms.append((m_in[None, :] > prev[:, None]).astype(float))
    return ms

def made_forward(x, Ws, masks):
    h = x
    for W, M in zip(Ws[:-1], masks[:-1]):
        h = np.tanh(h @ (W * M))
    return h @ (Ws[-1] * masks[-1])
`}},
{id:"gm4",title:"Generative adversarial networks",
brief:md`
## Learning without a likelihood

Every model so far needed $p_\theta(x)$, or a bound on it. Goodfellow et al. (2014) asked whether a generator could be trained using only its samples. Their **generative adversarial network** pits two networks against each other. A **generator** $G$ maps noise $z\sim p(z)$ to samples $G(z)$. A **discriminator** $D$ outputs the probability that its input is real rather than generated. They play the minimax game
$$\min_G\max_D\;V(D, G) = \mathbb E_{x\sim p_{\text{data}}}[\log D(x)] + \mathbb E_{z}[\log(1 - D(G(z)))].$$
$D$ is trained as an ordinary classifier; $G$ is trained to fool it, receiving gradients through $D$. The generator never sees the data directly and never computes a density. It is an **implicit** model: easy to sample from, impossible to evaluate.

The analysis in the exercises shows that for a fixed generator the best discriminator is $D^* = p_{\text{data}}/(p_{\text{data}} + p_g)$, and with it the game's value is $-\log4 + 2\operatorname{JSD}(p_{\text{data}}\,\|\,p_g)$. So, idealised, a GAN minimises the **Jensen–Shannon divergence**, which is zero exactly when the generator matches the data. The discriminator acts as a learned, adaptive loss function, one that keeps finding whatever currently distinguishes fake from real. That is the source of GANs' sharp samples: no pixel-wise averaging, just whatever passes for real.

## Why the theory does not run itself

**Saturation.** Early in training, generated samples are obviously fake, $D(G(z))\approx0$, and $\log(1 - D)$ is flat there, so the generator gets almost no gradient. Goodfellow et al. already proposed the fix: train $G$ to maximise $\log D(G(z))$ instead. It has the same fixed point but strong gradients when $D$ is winning. The lab compares the two at a confident rejection.

**Disjoint supports.** Real images lie near a thin manifold in pixel space, and early generated images lie on another; the two typically do not overlap. Then a perfect discriminator exists, the JS divergence is stuck at $\log2$ however close or far the manifolds are, and its gradient tells the generator nothing about which direction to move. Arjovsky, Chintala and Bottou (2017) proposed the **Wasserstein-1** distance instead, the minimum cost of transporting one distribution onto the other, which grows smoothly with the distance between manifolds. By Kantorovich–Rubinstein duality,
$$W_1(p, q) = \sup_{\|f\|_L\le1}\mathbb E_p[f] - \mathbb E_q[f],$$
so the discriminator becomes a **critic** $f$ constrained to be 1-Lipschitz. Enforcing that constraint is the hard part: weight clipping (the original WGAN), a gradient penalty (WGAN-GP), or **spectral normalisation**, which divides each weight matrix by its largest singular value.

:::check Two point masses sit at 0 and at $c$. How do the Jensen–Shannon divergence and $W_1$ between them depend on $c$?
For any $c\ne0$, the JS divergence is $\log2$, constant. $W_1 = |c|$, which decreases smoothly as the masses approach, giving a useful gradient.
:::

## Games are not optimisation

Even with good losses, GAN training is a two-player game, and gradient methods behave differently on games. Take the simplest bilinear game, $\min_x\max_yxy$, with equilibrium at the origin. **Simultaneous gradient descent–ascent** ($x\leftarrow x - \eta y$, $y\leftarrow y + \eta x$) multiplies the distance from the origin by $\sqrt{1 + \eta^2}$ every step: it spirals outward forever. **Alternating** updates orbit at a roughly constant distance. **Extragradient**, which takes a look-ahead step and then updates using the gradients there, spirals inward and converges. The lab simulates all three.

This rotation is a property of the game's vector field, not of neural networks, and it explains why GANs oscillate. Mescheder, Geiger and Nowozin (2018) showed that common GAN setups do not converge even locally without help, and that a simple **zero-centred gradient penalty** on the discriminator at real data ($R_1$) restores local convergence. Two time-scale learning rates (a faster discriminator) and optimistic or extragradient optimisers are other responses.

## Mode collapse

The generator only has to fool the current discriminator. If one kind of output does that, it can produce only that, and when the discriminator adapts, jump to another. This is **mode collapse**: sharp samples, poor diversity. It is the reverse-KL-like, mode-seeking face of adversarial training, and it is hard to detect by looking at samples, which is why module 7's recall metric exists. Minibatch discrimination, unrolled GANs and the Wasserstein loss all reduce it.

:::pitfall GAN losses are not progress bars
The generator and discriminator losses go up and down as the players adapt; a falling generator loss can mean the discriminator has collapsed, not that samples improved. Monitor samples and a sample-quality metric such as FID on a fixed set of latent vectors.
:::

## What GANs achieved

Through careful architecture, GANs produced the first photorealistic generated images. DCGAN (2015) found stable convolutional designs; progressive growing (2018) trained resolution up in stages; **StyleGAN** (Karras, Laine and Aila, 2019) fed the latent code into every layer through learned style modulation, producing faces many people could not tell from photographs, with a latent space smooth enough for editing. BigGAN scaled class-conditional generation on ImageNet.

Diffusion models overtook GANs in image quality and diversity around 2021 (Dhariwal and Nichol's paper was titled *Diffusion Models Beat GANs on Image Synthesis*). But the adversarial idea persists: as a perceptual loss in the autoencoders of latent diffusion, in **adversarial distillation** that compresses slow diffusion samplers into one- to four-step generators, and in real-time applications where one forward pass is the whole budget.

:::example The discriminator as a learned metric
Pixel-wise losses judge a blurry average of two plausible images as close to both. A discriminator judges it as obviously fake. This is the deepest reason adversarial losses produce sharp outputs, and why they survive inside other models: they measure realism the way a trained observer would, not the way a ruler would.
:::

## What the lab builds

You compute the optimal discriminator and verify that the GAN value at the optimum equals $-\log4 + 2\operatorname{JSD}$, show that JS is blind to distance between disjoint distributions while $W_1$ is not, compare saturating and non-saturating generator gradients, and simulate simultaneous, alternating and extragradient dynamics on the bilinear game.
`,
read:[
{min:40,t:"Goodfellow et al., Generative Adversarial Nets (2014)",u:"https://arxiv.org/abs/1406.2661",req:true},
{min:60,t:"Goodfellow, NIPS 2016 Tutorial: Generative Adversarial Networks (2016)",u:"https://arxiv.org/abs/1701.00160",req:true},
{min:40,t:"Arjovsky, Chintala and Bottou, Wasserstein GAN (2017)",u:"https://arxiv.org/abs/1701.07875",req:true},
{min:40,t:"Mescheder, Geiger and Nowozin, Which Training Methods for GANs do actually Converge? (2018)",u:"https://arxiv.org/abs/1801.04406",req:false},
{min:30,t:"Gulrajani et al., Improved Training of Wasserstein GANs (2017)",u:"https://arxiv.org/abs/1704.00028",req:false},
{min:40,t:"Karras, Laine and Aila, A Style-Based Generator Architecture for Generative Adversarial Networks (2019)",u:"https://arxiv.org/abs/1812.04948",req:false}],
ex:[
{t:"num",q:md`What is the value of the GAN objective $\mathbb E_{p_{\text{data}}}\log D + \mathbb E_{p_g}\log(1 - D)$ at the global optimum, where $p_g = p_{\text{data}}$ and $D$ is optimal? (4 decimal places)`,a:-1.386294,tol:2e-4,why:md`$D = \tfrac12$ everywhere, giving $2\log\tfrac12 = -\log4$.`},
{t:"num",q:md`At a point where $p_{\text{data}} = 0.3$ and $p_g = 0.1$, what is the optimal discriminator's output?`,a:0.75,tol:1e-9,why:md`$D^* = p_{\text{data}}/(p_{\text{data}} + p_g) = 0.75$.`},
{t:"num",q:md`What is the Wasserstein-1 distance between the uniform distributions on $[0, 1]$ and $[2, 3]$?`,a:2,tol:1e-9,why:md`Every unit of mass moves by 2. The Jensen–Shannon divergence between them is $\ln2$, the same as for $[0, 1]$ and $[100, 101]$, so it gives a generator no sense of direction.`},
{t:"mc",q:md`Why do GANs in practice train the generator to maximise $\log D(G(z))$ rather than minimise $\log(1 - D(G(z)))$?`,o:["Early in training the discriminator rejects fakes confidently, where log(1 − D) is flat and gives almost no gradient; the non-saturating loss has the same fixed point but strong gradients there","It is cheaper to compute","It makes the discriminator more accurate","It prevents mode collapse"],a:0,why:md`Goodfellow et al. proposed this in the original paper; the lab compares the two gradients at a confident rejection.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Simultaneous gradient descent–ascent can diverge on the bilinear game min_x max_y xy","Mode collapse is when the generator covers only part of the data distribution","A WGAN critic must be (approximately) 1-Lipschitz","GANs provide an exact likelihood for each sample","Extragradient methods can converge on games where plain gradient descent–ascent cycles"],a:[0,1,2,4],why:md`GANs are implicit models: they can sample but give no density.`},
{t:"proof",q:md`For a fixed generator with density $p_g$, prove that the discriminator maximising $V(D) = \int p_{\text{data}}(x)\log D(x) + p_g(x)\log(1 - D(x))\,dx$ is $D^* = p_{\text{data}}/(p_{\text{data}} + p_g)$, and that $V(D^*) = -\log4 + 2\operatorname{JSD}(p_{\text{data}}\,\|\,p_g)$.`,sol:md`For each $x$ the integrand has the form $a\log y + b\log(1 - y)$ with $a, b\ge0$, which (for $a + b > 0$) is maximised over $y\in(0, 1)$ where its derivative $a/y - b/(1 - y)$ vanishes, at $y = a/(a + b)$. Choosing this pointwise gives $D^*$.

Substituting, with $m = \tfrac12(p_{\text{data}} + p_g)$:
$$V(D^*) = \int p_{\text{data}}\log\frac{p_{\text{data}}}{2m} + p_g\log\frac{p_g}{2m} = -2\log2 + \operatorname{KL}(p_{\text{data}}\|m) + \operatorname{KL}(p_g\|m),$$
and the two KL terms sum to $2\operatorname{JSD}$. So with an optimal discriminator, the generator minimises the Jensen–Shannon divergence, which is zero exactly when $p_g = p_{\text{data}}$. ∎`}
],
lab:{title:"Lab: the optimal discriminator, saturating losses and the dynamics of games",pkgs:["numpy"],
prompt:md`1. \`optimal_discriminator(p, q)\` for discrete distributions, \`gan_value(p, q, D)\` (terms with zero probability contribute 0), \`kl(p, q)\` and \`jsd(p, q)\`.
2. \`sigmoid(a)\`, and the derivatives with respect to the discriminator logit $a$ on a fake sample of the saturating generator loss $\log(1 - \sigma(a))$ (\`saturating_grad\`) and the non-saturating loss $-\log\sigma(a)$ (\`nonsaturating_grad\`).
3. For the game $\min_x\max_yxy$, return each method's whole trajectory as a \`(steps + 1, 2)\` array, starting from the initial point. In \`simultaneous_gda(x, y, lr, steps)\` both players step from the same point. In \`alternating_gda(x, y, lr, steps)\`, \`x\` steps first and then \`y\` responds to the new \`x\`. In \`extragradient(x, y, lr, steps)\`, take a look-ahead simultaneous step, then update the original point using the gradients at the look-ahead point.
4. \`wasserstein1_1d(a, b)\` for two equal-size samples: the mean absolute difference of the sorted samples.`,
starter:md`import numpy as np

def optimal_discriminator(p, q):
    pass

def gan_value(p, q, D):
    pass

def kl(p, q):
    pass

def jsd(p, q):
    pass

def sigmoid(a):
    pass

def saturating_grad(a):
    pass

def nonsaturating_grad(a):
    pass

def simultaneous_gda(x, y, lr, steps):
    pass

def alternating_gda(x, y, lr, steps):
    pass

def extragradient(x, y, lr, steps):
    pass

def wasserstein1_1d(a, b):
    pass
`,
tests:md`import numpy as np
p = np.array([0.5, 0.3, 0.2, 0.0]); q = np.array([0.1, 0.2, 0.3, 0.4])
Ds = optimal_discriminator(p, q)
assert np.allclose(Ds, [5 / 6, 0.6, 0.4, 0.0])
V = gan_value(p, q, Ds)
assert np.isclose(V, -np.log(4) + 2 * jsd(p, q)), "at the optimal discriminator the GAN value is -log 4 + 2 JSD"
rng = np.random.default_rng(0)
for _ in range(20):
    Dr = rng.uniform(0.01, 0.99, 4)
    assert gan_value(p, q, Dr) <= V + 1e-12, "no discriminator beats the optimal one"
assert np.isclose(jsd(p, p), 0) and np.isclose(jsd(np.array([1.0, 0, 0]), np.array([0, 0, 1.0])), np.log(2))
assert np.isclose(jsd(np.array([1.0, 0, 0]), np.array([0, 1.0, 0])), jsd(np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))), "JSD between disjoint supports is log 2, however far apart"
a = -8.0
assert abs(saturating_grad(a)) < 1e-3 and abs(nonsaturating_grad(a)) > 0.99, "when D confidently rejects fakes, only the non-saturating loss still gives gradient"
assert np.isclose(saturating_grad(0.0), -0.5) and np.isclose(nonsaturating_grad(0.0), -0.5)
r = lambda P: np.hypot(P[:, 0], P[:, 1])
s = simultaneous_gda(1.0, 1.0, 0.1, 200)
assert s.shape == (201, 2) and r(s)[-1] > 2 * r(s)[0] and np.all(np.diff(r(s)) > 0), "simultaneous gradient descent-ascent spirals outward on xy"
al = alternating_gda(1.0, 1.0, 0.1, 2000)
assert r(al).max() < 1.2 * r(al)[0] and r(al).min() > 0.8 * r(al)[0], "alternating updates orbit without converging"
eg = extragradient(1.0, 1.0, 0.1, 2000)
assert r(eg)[-1] < 1e-3, "extragradient converges to the equilibrium"
x1 = rng.normal(size=500)
assert np.isclose(wasserstein1_1d(x1, x1 + 3.0), 3.0), "W1 grows with the distance between distributions"
assert np.isclose(wasserstein1_1d(np.zeros(4), np.array([0, 0, 1.0, 3.0])), 1.0)
print("all good")
`,
solution:md`import numpy as np

def optimal_discriminator(p, q):
    return p / (p + q)

def gan_value(p, q, D):
    a = np.where(p > 0, p * np.log(np.where(p > 0, D, 1.0)), 0.0)
    b = np.where(q > 0, q * np.log(np.where(q > 0, 1 - D, 1.0)), 0.0)
    return float(a.sum() + b.sum())

def kl(p, q):
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))

def jsd(p, q):
    m = 0.5 * (p + q)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)

def sigmoid(a):
    return 1 / (1 + np.exp(-a))

def saturating_grad(a):
    return -sigmoid(a)

def nonsaturating_grad(a):
    return -(1 - sigmoid(a))

def simultaneous_gda(x, y, lr, steps):
    path = [(x, y)]
    for _ in range(steps):
        x, y = x - lr * y, y + lr * x
        path.append((x, y))
    return np.array(path)

def alternating_gda(x, y, lr, steps):
    path = [(x, y)]
    for _ in range(steps):
        x = x - lr * y
        y = y + lr * x
        path.append((x, y))
    return np.array(path)

def extragradient(x, y, lr, steps):
    path = [(x, y)]
    for _ in range(steps):
        xh, yh = x - lr * y, y + lr * x
        x, y = x - lr * yh, y + lr * xh
        path.append((x, y))
    return np.array(path)

def wasserstein1_1d(a, b):
    return float(np.mean(np.abs(np.sort(a) - np.sort(b))))
`}},
{id:"gm5",title:"Diffusion models",
brief:md`
## Destroy, then learn to undo

Diffusion models are built on an asymmetry. Turning an image into noise is trivial: add a little Gaussian noise, again and again. Undoing one small step of that is a well-posed learning problem: given a slightly noisy image, guess the slightly less noisy one. Sohl-Dickstein et al. (2015) proposed learning to reverse a gradual noising process, an idea borrowed from non-equilibrium thermodynamics. Ho, Jain and Abbeel (2020) made it work spectacularly with **DDPM**, and within two years diffusion models generated most of the images people saw. They now dominate image, video and audio generation and are spreading to proteins, molecules and robot control.

## The forward process

Fix a **noise schedule** $\beta_1, \ldots, \beta_T$ of small variances. The forward process adds noise and slightly shrinks the signal:
$$x_t = \sqrt{1 - \beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon_t,\qquad\varepsilon_t\sim\mathcal N(0, I).$$
The shrinking keeps the total variance bounded. Gaussians compose, so with $\bar\alpha_t = \prod_{s\le t}(1 - \beta_s)$ we can jump straight to any step:
$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\varepsilon.$$
As $\bar\alpha_t\to0$, $x_T$ becomes indistinguishable from pure noise, whatever $x_0$ was. DDPM used 1,000 steps with $\beta$ rising linearly from $10^{-4}$ to 0.02. Nichol and Dhariwal (2021) found that this destroys information too quickly at low resolutions and proposed a **cosine schedule** for $\bar\alpha_t$ that keeps more signal through the middle of the process.

## The reverse process and its training target

If $\beta_t$ is small, the reverse step $q(x_{t-1}\mid x_t)$ is approximately Gaussian, so we model it as $p_\theta(x_{t-1}\mid x_t) = \mathcal N(\mu_\theta(x_t, t), \sigma_t^2I)$. To train it we need targets. Conditioned on the clean $x_0$, the reverse step is exactly Gaussian (Bayes' rule with two Gaussians):
$$q(x_{t-1}\mid x_t, x_0) = \mathcal N\Big(\tfrac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1 - \bar\alpha_t}x_0 + \tfrac{\sqrt{1 - \beta_t}(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}x_t,\ \tfrac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\beta_t\Big).$$
So the model only has to estimate $x_0$ from $x_t$, or equivalently, since $x_t$ and $x_0$ determine $\varepsilon$, to estimate the noise. Writing the ELBO for this latent-variable model (the latents are $x_1, \ldots, x_T$) and reparameterising, Ho et al. arrived at a strikingly simple loss:
$$\mathcal L_{\text{simple}} = \mathbb E_{t, x_0, \varepsilon}\big\|\varepsilon - \varepsilon_\theta(\sqrt{\bar\alpha_t}x_0 + \sqrt{1 - \bar\alpha_t}\varepsilon,\ t)\big\|^2.$$
Pick a random image, a random time and random noise; corrupt; ask the network to predict the noise. That is all. The network, usually a U-Net (DE 402) with the time step fed in as an embedding, is trained as a **denoiser** at every noise level at once.

:::check Why is this a much easier training problem than a GAN's?
It is ordinary regression with a fixed target and a stable loss: no adversary, no game dynamics, no mode collapse. Every image and noise level gives a supervised example.
:::

## Sampling

Start from $x_T\sim\mathcal N(0, I)$. At each step, predict the noise, form the implied $\hat x_0$, take the posterior mean of $q(x_{t-1}\mid x_t, \hat x_0)$, and add fresh noise of the posterior variance. After $T$ steps you have a sample. This is **ancestral sampling**, and with $T = 1{,}000$ it means 1,000 network evaluations per image, the family's main cost.

**DDIM** (Song, Meng and Ermon, 2021) observed that the training loss only depends on the marginals $q(x_t\mid x_0)$, not on the step-by-step process, so other processes with the same marginals can reuse the same trained network. One choice is deterministic: from $x_t$, predict $\hat x_0$ and $\hat\varepsilon$, and set
$$x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1 - \bar\alpha_s}\,\hat\varepsilon$$
for an earlier time $s$, with no fresh noise. This allows skipping steps (50 instead of 1,000 with little loss in quality), gives a fixed mapping from noise to image that can be inverted, and turns out to be a discretisation of an ODE, the subject of the next module.

## Memorisation and the exact denoiser

What does the *optimal* denoiser look like? If the training set is a finite collection of points, $\mathbb E[x_0\mid x_t]$ is a weighted average of the training points, with weights given by how likely each point is to have produced $x_t$: a softmax over scaled distances. The lab implements this exactly and samples with it. Every sample lands on a training point. A perfectly trained diffusion model on a finite dataset is a lookup table.

Real models generalise because they do not learn this function exactly. Kadkhodaie et al. (2024) showed that when two networks are trained on disjoint halves of a large dataset, they generate nearly identical images from the same noise, which means they have learned a shared underlying density rather than their own training examples; with small datasets they memorise instead. The inductive biases of the network and its training, not the objective, are what make diffusion models creative.

:::pitfall Many parameterisations, one model
Networks can be trained to predict $\varepsilon$, $x_0$, or the "velocity" $v = \sqrt{\bar\alpha_t}\varepsilon - \sqrt{1 - \bar\alpha_t}x_0$. These are linear transformations of one another given $x_t$, but they weight the noise levels differently in the loss and behave differently at the extremes. Karras et al. (2022) untangled these choices; when reading a paper, check which target and which loss weighting it uses.
:::

:::example Signal-to-noise ratio as the clock
$\operatorname{SNR}(t) = \bar\alpha_t/(1 - \bar\alpha_t)$ falls monotonically from very large to nearly zero. Kingma et al. (2021) showed that the continuous-time variational bound depends on the schedule only through the SNR at the two ends, so schedules are better thought of as choices about how to spend training effort across noise levels than as parts of the model.
:::

## What the lab builds

You implement the linear and cosine schedules, the one-shot forward process, and the forward posterior, checked against Bayes' rule. Then, for a small finite dataset, you write the exact optimal denoiser and use it in both DDPM ancestral sampling and 40-step DDIM, verifying that both reproduce the training points, each in its correct proportion.
`,
read:[
{min:60,t:"Ho, Jain and Abbeel, Denoising Diffusion Probabilistic Models (2020)",u:"https://arxiv.org/abs/2006.11239",req:true},
{min:45,t:"Weng, What are Diffusion Models? (2021)",u:"https://lilianweng.github.io/posts/2021-07-11-diffusion-models/",req:true},
{min:40,t:"Song, Meng and Ermon, Denoising Diffusion Implicit Models (2021)",u:"https://arxiv.org/abs/2010.02502",req:true},
{min:40,t:"Sohl-Dickstein, Weiss, Maheswaranathan and Ganguli, Deep Unsupervised Learning using Nonequilibrium Thermodynamics (2015)",u:"https://arxiv.org/abs/1503.03585",req:false},
{min:30,t:"Nichol and Dhariwal, Improved Denoising Diffusion Probabilistic Models (2021)",u:"https://arxiv.org/abs/2102.09672",req:false},
{min:60,t:"Karras, Aittala, Aila and Laine, Elucidating the Design Space of Diffusion-Based Generative Models (2022)",u:"https://arxiv.org/abs/2206.00364",req:false},
{min:40,t:"Kadkhodaie, Guth, Simoncelli and Mallat, Generalization in diffusion models arises from geometry-adaptive harmonic representations (2024)",u:"https://arxiv.org/abs/2310.02557",req:false}],
ex:[
{t:"num",q:md`With $\bar\alpha_t = 0.64$, a clean value $x_0 = 2$ and noise $\varepsilon = -1$, what is $x_t$?`,a:1,tol:1e-9,why:md`$x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1 - \bar\alpha_t}\varepsilon = 0.8\times2 + 0.6\times(-1) = 1$.`},
{t:"num",q:md`What is the signal-to-noise ratio $\bar\alpha_t/(1 - \bar\alpha_t)$ when $\bar\alpha_t = 0.2$?`,a:0.25,tol:1e-9,why:md`$0.2/0.8$. Kingma et al. (2021) showed that the diffusion loss can be written entirely in terms of this SNR as a function of time.`},
{t:"num",q:md`With DDPM's linear schedule ($\beta$ from $10^{-4}$ to 0.02 over 1,000 steps), what is the signal coefficient $\sqrt{\bar\alpha_T}$ at the final step? (4 significant figures)`,a:0.006353,tol:2e-5,why:md`$\bar\alpha_T\approx4.04\times10^{-5}$, so about 0.6% of the signal amplitude remains: $x_T$ is nearly pure noise, which is why sampling can start from $\mathcal N(0, I)$.`},
{t:"mc",q:md`A network $\varepsilon_\theta(x_t, t)$ trained with DDPM's simple loss $\|\varepsilon - \varepsilon_\theta(x_t, t)\|^2$ is, at its optimum, related to the score of the noisy data distribution how?`,o:[md`$\varepsilon_\theta(x_t, t) = -\sqrt{1 - \bar\alpha_t}\,\nabla_{x_t}\log p_t(x_t)$: predicting the noise is estimating a scaled score`,"It equals the data mean","It is unrelated to the score","It equals the score of the clean data distribution"],a:0,why:md`This is Tweedie's formula (module 6) and is why diffusion models and score-based models are the same family.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The forward process q(x_t | x_0) can be sampled in one step for any t","DDIM can generate in far fewer steps than the number of training steps, with a deterministic sampler","The optimal denoiser for a finite training set reproduces training examples when sampled","Diffusion models must be trained with adversarial losses","The cosine schedule destroys information more gradually than the linear one in the middle of the process"],a:[0,1,2,4],why:md`The lab shows the third point: with the exact empirical denoiser, every sample is a training point. Real networks generalise because they cannot represent that function exactly, which Kadkhodaie et al. study.`},
{t:"proof",q:md`The forward process is $x_t = \sqrt{1 - \beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon_t$ with independent $\varepsilon_t\sim\mathcal N(0, I)$. Prove by induction that $x_t\mid x_0\sim\mathcal N(\sqrt{\bar\alpha_t}x_0, (1 - \bar\alpha_t)I)$, where $\bar\alpha_t = \prod_{s\le t}(1 - \beta_s)$.`,sol:md`For $t = 1$ this is the definition. Suppose $x_{t-1} = \sqrt{\bar\alpha_{t-1}}x_0 + \sqrt{1 - \bar\alpha_{t-1}}\,\eta$ with $\eta\sim\mathcal N(0, I)$ independent of $\varepsilon_t$. Then
$$x_t = \sqrt{(1 - \beta_t)\bar\alpha_{t-1}}\,x_0 + \sqrt{1 - \beta_t}\sqrt{1 - \bar\alpha_{t-1}}\,\eta + \sqrt{\beta_t}\,\varepsilon_t.$$
The first coefficient is $\sqrt{\bar\alpha_t}$. The noise terms are independent Gaussians, so their sum is Gaussian with variance $(1 - \beta_t)(1 - \bar\alpha_{t-1}) + \beta_t = 1 - (1 - \beta_t)\bar\alpha_{t-1} = 1 - \bar\alpha_t$. ∎

This closed form is what makes training efficient: pick a random $t$, noise $x_0$ directly to $x_t$, and regress, with no simulation of the chain.`}
],
lab:{title:"Lab: noise schedules, the forward posterior, the optimal denoiser and two samplers",pkgs:["numpy"],
prompt:md`Index time steps $t = 0, \ldots, T - 1$, with $\bar\alpha$ the cumulative product of $1 - \beta$ (so step 0 already has some noise).

1. \`linear_betas(T, b1=1e-4, b2=0.02)\`, \`cosine_alpha_bar(T, s=0.008)\` (Nichol and Dhariwal: $f(t) = \cos^2\!\big(\frac{t/T + s}{1 + s}\cdot\frac\pi2\big)$, returning $f(t)/f(0)$ for $t = 1, \ldots, T$), and \`betas_from_alpha_bar(abar, max_beta=0.999)\`.
2. \`q_sample(x0, t, abar, eps)\`.
3. \`posterior_mean_var(x0, xt, t, betas)\`: the mean and variance of $q(x_{t-1}\mid x_t, x_0)$, using $\bar\alpha_{-1} = 1$.
4. \`optimal_denoiser(xt, t, abar, data)\`: for a dataset of points (rows of \`data\`), $\mathbb E[x_0\mid x_t]$ is a softmax-weighted average of the points. Return \`(x0_hat, eps_hat)\`.
5. \`ddpm_sample(n, dim, betas, denoise, rng)\`: start from \`rng.standard_normal((n, dim))\`; at each step from $T - 1$ down to 0, call \`denoise(x, t, abar)\`, take the posterior mean, and add posterior noise except at $t = 0$.
6. \`ddim_sample(xT, abar, denoise, steps)\`: deterministic DDIM on the time steps \`np.linspace(T - 1, 0, steps).round().astype(int)\`, returning the final $\hat x_0$.`,
starter:md`import numpy as np

def linear_betas(T, b1=1e-4, b2=0.02):
    pass

def cosine_alpha_bar(T, s=0.008):
    pass

def betas_from_alpha_bar(abar, max_beta=0.999):
    pass

def q_sample(x0, t, abar, eps):
    pass

def posterior_mean_var(x0, xt, t, betas):
    pass

def optimal_denoiser(xt, t, abar, data):
    pass

def ddpm_sample(n, dim, betas, denoise, rng):
    pass

def ddim_sample(xT, abar, denoise, steps):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
b = linear_betas(1000)
assert b.shape == (1000,) and np.isclose(b[0], 1e-4) and np.isclose(b[-1], 0.02)
ab = np.cumprod(1 - b)
assert ab[-1] < 1e-4, "after 1000 linear steps almost no signal is left"
ac = cosine_alpha_bar(1000)
assert ac.shape == (1000,) and np.all(np.diff(ac) < 0) and ac[0] > 0.999
assert ac[499] > ab[499] + 0.3, "the cosine schedule destroys information more slowly in the middle"
bc = betas_from_alpha_bar(ac)
assert np.allclose(np.cumprod(1 - bc)[:-1], ac[:-1]) and bc.max() <= 0.999
x0 = np.full((20000, 1), 2.0); e = rng.standard_normal(x0.shape)
xt = q_sample(x0, 300, ab, e)
assert abs(xt.mean() - 2 * np.sqrt(ab[300])) < 0.03 and abs(xt.var() - (1 - ab[300])) < 0.03
t = 400; x0s, xts = rng.normal(size=3), rng.normal(size=3)
m, v = posterior_mean_var(x0s, xts, t, b)
ab_prev = ab[t - 1]
prec = 1 / (1 - ab_prev) + (1 - b[t]) / b[t]
mref = (np.sqrt(ab_prev) * x0s / (1 - ab_prev) + np.sqrt(1 - b[t]) * xts / b[t]) / prec
assert np.allclose(m, mref) and np.isclose(v, 1 / prec), "posterior matches Bayes' rule for two Gaussians"
m0, v0 = posterior_mean_var(x0s, xts, 0, b)
assert np.allclose(m0, x0s) and np.isclose(v0, 0), "at t = 0 the posterior is the clean data"
data = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
den = lambda x, t, a: optimal_denoiser(x, t, a, data)
xq = np.array([[1.9, 0.1]])
assert np.allclose(den(xq, 0, ab)[0], data[1], atol=1e-6), "at low noise the optimal denoiser snaps to the nearest data point"
assert np.allclose(den(np.zeros((1, 2)), 999, ab)[0], data.mean(0), atol=1e-2), "at high noise it returns the data mean"
xt1 = np.array([[0.5, -0.3]]); x0h, eh = den(xt1, 200, ab)
assert np.allclose(np.sqrt(ab[200]) * x0h + np.sqrt(1 - ab[200]) * eh, xt1)
bs = linear_betas(200, 1e-4, 0.1)
S = ddpm_sample(1500, 2, bs, den, np.random.default_rng(1))
dist = np.sqrt(((S[:, None] - data[None]) ** 2).sum(-1))
near = dist.min(1) < 0.05
assert near.mean() > 0.97, "with the exact denoiser for a finite dataset, samples reproduce training points: memorisation"
frac = np.bincount(dist.argmin(1), minlength=3) / 1500
assert np.all(np.abs(frac - 1 / 3) < 0.06), "each training point is reached equally often"
D = ddim_sample(np.random.default_rng(2).standard_normal((1500, 2)), np.cumprod(1 - bs), den, 40)
dD = np.sqrt(((D[:, None] - data[None]) ** 2).sum(-1))
assert (dD.min(1) < 0.05).mean() > 0.97 and np.all(np.abs(np.bincount(dD.argmin(1), minlength=3) / 1500 - 1 / 3) < 0.06), "deterministic DDIM in 40 steps does the same"
x_T = np.random.default_rng(3).standard_normal((5, 2))
assert np.allclose(ddim_sample(x_T, np.cumprod(1 - bs), den, 40), ddim_sample(x_T, np.cumprod(1 - bs), den, 40)), "DDIM is deterministic"
print("all good")
`,
solution:md`import numpy as np

def linear_betas(T, b1=1e-4, b2=0.02):
    return np.linspace(b1, b2, T)

def cosine_alpha_bar(T, s=0.008):
    t = np.arange(T + 1) / T
    f = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    return f[1:] / f[0]

def betas_from_alpha_bar(abar, max_beta=0.999):
    prev = np.concatenate([[1.0], abar[:-1]])
    return np.minimum(1 - abar / prev, max_beta)

def q_sample(x0, t, abar, eps):
    return np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * eps

def posterior_mean_var(x0, xt, t, betas):
    abar = np.cumprod(1 - betas)
    ab_prev = abar[t - 1] if t > 0 else 1.0
    c0 = np.sqrt(ab_prev) * betas[t] / (1 - abar[t])
    ct = np.sqrt(1 - betas[t]) * (1 - ab_prev) / (1 - abar[t])
    return c0 * x0 + ct * xt, (1 - ab_prev) / (1 - abar[t]) * betas[t]

def optimal_denoiser(xt, t, abar, data):
    d2 = ((xt[:, None, :] - np.sqrt(abar[t]) * data[None]) ** 2).sum(-1)
    logits = -d2 / (2 * (1 - abar[t]))
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    x0 = w @ data
    eps = (xt - np.sqrt(abar[t]) * x0) / np.sqrt(1 - abar[t])
    return x0, eps

def ddpm_sample(n, dim, betas, denoise, rng):
    abar = np.cumprod(1 - betas)
    x = rng.standard_normal((n, dim))
    for t in range(len(betas) - 1, -1, -1):
        x0, _ = denoise(x, t, abar)
        mean, var = posterior_mean_var(x0, x, t, betas)
        x = mean + (np.sqrt(var) * rng.standard_normal(x.shape) if t > 0 else 0.0)
    return x

def ddim_sample(xT, abar, denoise, steps):
    ts = np.linspace(len(abar) - 1, 0, steps).round().astype(int)
    x = xT
    for i, t in enumerate(ts):
        x0, eps = denoise(x, t, abar)
        if i == len(ts) - 1:
            return x0
        s = ts[i + 1]
        x = np.sqrt(abar[s]) * x0 + np.sqrt(1 - abar[s]) * eps
    return x
`}},
{id:"gm6",title:"Scores, flows and guidance",
brief:md`
## The score

For a density $p(x)$, the **score** is $\nabla_x\log p(x)$: a vector field pointing toward higher probability, whose length says how steeply it rises. It has a remarkable property: it does not depend on the normalising constant, because $\nabla\log(\tilde p/Z) = \nabla\log\tilde p$. Energy-based models with intractable $Z$ therefore have perfectly computable scores. And if you know the score, you can sample.

**Langevin dynamics** does it by noisy gradient ascent on $\log p$:
$$x\leftarrow x + h\,\nabla\log p(x) + \sqrt{2h}\,\xi,\qquad\xi\sim\mathcal N(0, I).$$
The drift pulls toward high density; the noise keeps it from collapsing to a mode; with small enough steps and long enough runs, the samples are distributed according to $p$. This is the same process physicists use for a particle in a potential at temperature 1, and the same idea as the Metropolis-adjusted samplers of DE 302.

## Learning scores without densities

We do not know the data's score. **Score matching** (Hyvärinen, 2005) fits a network $s_\theta(x)$ to it without knowing $p$, but needs the trace of the network's Jacobian. **Denoising score matching** (Vincent, 2011) avoids that. Perturb data with Gaussian noise, $\tilde x = x + \sigma\varepsilon$, and regress
$$\mathbb E\,\big\|s_\theta(\tilde x) + \varepsilon/\sigma\big\|^2.$$
The target $-\varepsilon/\sigma$ is the score of the noise kernel, which we know, and the minimiser turns out to be the score of the *noised* data distribution $p_\sigma$. The lab confirms that the true noisy score beats nearby alternatives on this loss.

**Tweedie's formula** ties this to denoising: for $y = x + \sigma\varepsilon$,
$$\mathbb E[x\mid y] = y + \sigma^2\nabla_y\log p_\sigma(y).$$
The best denoiser and the noisy score are the same object in different coordinates. Since DDPM's network predicts noise, $\varepsilon_\theta(x_t, t) = -\sqrt{1 - \bar\alpha_t}\,\nabla\log p_t(x_t)$ at the optimum: a diffusion model *is* a score model.

:::check Why can't we just learn the score of the clean data and run Langevin dynamics?
In low-density regions there is almost no data, so the learned score is unreliable exactly where samplers start. And for multimodal data, Langevin dynamics crosses between separated modes exponentially slowly, so samples get the mode proportions wrong. Noise fixes both: it fills space and blurs modes together.
:::

## Annealing and the SDE view

Song and Ermon (2019) learned scores at many noise levels with one network and sampled by **annealed Langevin dynamics**, starting at high noise where the distribution is smooth and unimodal, and lowering the noise gradually. Song et al. (2021) then unified this with DDPM in continuous time. The forward noising is a **stochastic differential equation**, $dx = f(x, t)\,dt + g(t)\,dw$. Anderson's 1982 result says its time reversal is another SDE,
$$dx = \big[f(x, t) - g(t)^2\nabla_x\log p_t(x)\big]dt + g(t)\,d\bar w,$$
which needs only the score at each time, exactly what the network learns. DDPM and annealed Langevin are two discretisations of two choices of forward SDE.

Every such SDE also has a deterministic **probability-flow ODE**, $\dot x = f - \tfrac12g^2\nabla\log p_t$, whose trajectories have the same marginals at every time. DDIM is a discretisation of it. An ODE gives a deterministic, invertible map from noise to data, so exact likelihoods can be computed (as in a continuous normalising flow), and high-order ODE solvers can cut sampling to 10–30 steps.

## Flow matching

If the end product is an ODE from noise to data, why not learn its velocity field directly? **Flow matching** (Lipman et al., 2023), **rectified flow** (Liu, Gong and Liu, 2023) and stochastic interpolants (Albergo and Vanden-Eijnden, 2023) do this. Pair a noise sample $x_0$ with a data sample $x_1$ and connect them by a straight line, $x_t = (1 - t)x_0 + tx_1$, whose velocity is $x_1 - x_0$. Regress
$$\mathbb E\,\big\|v_\theta(x_t, t) - (x_1 - x_0)\big\|^2.$$
The minimiser is the **marginal velocity** $v(x, t) = \mathbb E[x_1 - x_0\mid x_t = x]$, and integrating $\dot x = v(x, t)$ from $t = 0$ to 1 carries the noise distribution exactly onto the data distribution. No SDE theory, no noise schedule, no simulation during training: just regression on interpolations. Each conditional path is straight, which makes the learned ODE easier to integrate in few steps. Stable Diffusion 3, Flux and many video models use this formulation.

:::pitfall Straight conditional paths are not straight marginal paths
Each pair's path is straight, but the marginal velocity averages over all pairs passing through a point, so trajectories of the learned ODE still curve where paths cross. Rectified flow's **reflow** step retrains on (noise, generated sample) pairs produced by the current model, which straightens trajectories further and enables one- or two-step generation.
:::

## Guidance

Conditional generation (text to image, class to image) trains $\varepsilon_\theta(x_t, t, c)$ with the condition $c$. Samples are often only loosely tied to $c$. **Classifier guidance** (Dhariwal and Nichol, 2021) added the gradient of a separately trained noisy classifier, $\nabla\log p(c\mid x_t)$, to the score. **Classifier-free guidance** (Ho and Salimans, 2022) avoids the classifier: train one network with $c$ randomly dropped (say 10% of the time), and at sampling time combine
$$\tilde\varepsilon = \varepsilon_\theta(x_t, \varnothing) + w\,\big(\varepsilon_\theta(x_t, c) - \varepsilon_\theta(x_t, \varnothing)\big).$$
With $w = 1$ this is the conditional model; with $w > 1$ it pushes away from the unconditional prediction, sharpening adherence to the prompt at the cost of diversity. It approximately samples from $p(x)\,p(c\mid x)^w$, a tempered posterior. Almost every text-to-image system uses it, with $w$ typically between 3 and 8.

:::example Reading a sampler setting
"30 steps, DPM-Solver++, CFG 7" means a high-order ODE solver on the probability-flow ODE with 30 steps, where each step evaluates the network twice (conditional and unconditional) and extrapolates by a factor of 7. That is 60 network evaluations per image.
:::

## What the lab builds

You compute the exact score of a Gaussian mixture and check it against finite differences, sample the mixture by Langevin dynamics, verify that the noisy score minimises denoising score matching, derive the optimal flow-matching velocity for a finite dataset and check it by Monte Carlo, integrate it with Euler's method to carry noise onto the data, and implement classifier-free guidance.
`,
read:[
{min:45,t:"Song, Generative Modeling by Estimating Gradients of the Data Distribution (2021)",u:"https://yang-song.net/blog/2021/score/",req:true},
{min:60,t:"Song, Sohl-Dickstein, Kingma, Kumar, Ermon and Poole, Score-Based Generative Modeling through Stochastic Differential Equations (2021)",u:"https://arxiv.org/abs/2011.13456",req:true},
{min:45,t:"Lipman, Chen, Ben-Hamu, Nickel and Le, Flow Matching for Generative Modeling (2023)",u:"https://arxiv.org/abs/2210.02747",req:true},
{min:20,t:"Ho and Salimans, Classifier-Free Diffusion Guidance (2022)",u:"https://arxiv.org/abs/2207.12598",req:true},
{min:40,t:"Liu, Gong and Liu, Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow (2023)",u:"https://arxiv.org/abs/2209.03003",req:false},
{min:30,t:"Vincent, A Connection Between Score Matching and Denoising Autoencoders (2011)",u:"https://doi.org/10.1162/NECO_a_00142",req:false},
{min:30,t:"Efron, Tweedie's Formula and Selection Bias (2011)",u:"https://doi.org/10.1198/jasa.2011.tm11181",req:false}],
ex:[
{t:"num",q:md`What is the score $\frac{d}{dx}\log p(x)$ of $\mathcal N(1, 4)$ at $x = 3$?`,a:-0.5,tol:1e-9,why:md`$-(x - \mu)/\sigma^2 = -2/4$. The score points toward higher density.`},
{t:"num",q:md`A noisy observation $y = x + \sigma\varepsilon$ with $\sigma = 1$ takes the value 2, and the score of the noisy distribution there is $-0.5$. By Tweedie's formula, what is $\mathbb E[x\mid y = 2]$?`,a:1.5,tol:1e-9,why:md`$\mathbb E[x\mid y] = y + \sigma^2\nabla_y\log p(y) = 2 - 0.5$.`},
{t:"num",q:md`Classifier-free guidance with weight $w = 3$ combines an unconditional prediction 0.2 and a conditional prediction 0.5 (one coordinate). What is the guided prediction?`,a:1.1,tol:1e-9,why:md`$0.2 + 3\times(0.5 - 0.2) = 1.1$: it extrapolates past the conditional prediction, away from the unconditional one.`},
{t:"mc",q:md`Why do flow matching and rectified flow aim for straight paths from noise to data?`,o:["An ODE whose trajectories are nearly straight can be integrated accurately with very few Euler steps, so sampling is fast","Straight paths guarantee exact likelihoods","Curved paths cannot be learned by neural networks","Straight paths remove the need for noise"],a:0,why:md`With the linear interpolant, each conditional path is straight, though the marginal velocity field still curves where paths cross; rectified flow's reflow procedure straightens it further.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Denoising score matching never needs the data density itself","Langevin dynamics with an exact score samples from the target distribution as the step size goes to zero and the number of steps to infinity","Every diffusion SDE has a deterministic probability-flow ODE with the same marginals","Classifier-free guidance requires a separately trained classifier","Large guidance weights typically trade diversity for fidelity to the condition"],a:[0,1,2,4],why:md`Classifier-free guidance trains one network with the condition randomly dropped, so the same network gives both predictions; that is the point of its name.`},
{t:"proof",q:md`Let $y = x + \sigma\varepsilon$ with $\varepsilon\sim\mathcal N(0, I)$ independent of $x\sim p_X$, and let $p$ be the density of $y$. Prove Tweedie's formula $\mathbb E[x\mid y] = y + \sigma^2\nabla_y\log p(y)$.`,sol:md`Write $p(y) = \int p_X(x)\,\phi_\sigma(y - x)\,dx$, where $\phi_\sigma$ is the Gaussian density with $\nabla_y\phi_\sigma(y - x) = -\frac{y - x}{\sigma^2}\phi_\sigma(y - x)$. Differentiating under the integral,
$$\nabla_yp(y) = \int p_X(x)\phi_\sigma(y - x)\frac{x - y}{\sigma^2}\,dx = \frac{p(y)}{\sigma^2}\big(\mathbb E[x\mid y] - y\big),$$
using $p_X(x)\phi_\sigma(y - x)/p(y) = p(x\mid y)$. Dividing by $p(y)$ gives $\nabla_y\log p(y) = (\mathbb E[x\mid y] - y)/\sigma^2$, which rearranges to the formula. ∎

So an optimal denoiser and the score of the noisy distribution carry the same information, which is why training a network to denoise (or to predict the noise) trains it to estimate scores.`}
],
lab:{title:"Lab: Langevin sampling, denoising score matching, flow matching and guidance",pkgs:["numpy"],
prompt:md`1. \`gmm_score(x, pi, mu, sigma)\`: the score of an isotropic Gaussian mixture (shared standard deviation \`sigma\`) at each row of \`x\`.
2. \`langevin(score, x, step, n_steps, rng)\`: unadjusted Langevin dynamics $x\leftarrow x + h\,s(x) + \sqrt{2h}\,\xi$ with \`rng.standard_normal\`.
3. \`dsm_loss(score, x0, sigma, rng)\`: the denoising score-matching loss $\mathbb E\|s(x_0 + \sigma\varepsilon) + \varepsilon/\sigma\|^2$, averaged over rows.
4. \`interpolate(x0, x1, t)\`: the linear path from noise \`x0\` to data \`x1\`.
5. \`optimal_velocity(x, t, data)\`: for $x_0\sim\mathcal N(0, I)$ and $x_1$ uniform over the rows of \`data\`, the marginal velocity $\mathbb E[x_1 - x_0\mid x_t = x]$.
6. \`euler_ode(v, x, n_steps)\`: integrate $\dot x = v(x, t)$ from $t = 0$ to 1, evaluating $v$ at $t = k/n$.
7. \`cfg(eps_uncond, eps_cond, w)\`.`,
starter:md`import numpy as np

def gmm_score(x, pi, mu, sigma):
    pass

def langevin(score, x, step, n_steps, rng):
    pass

def dsm_loss(score, x0, sigma, rng):
    pass

def interpolate(x0, x1, t):
    pass

def optimal_velocity(x, t, data):
    pass

def euler_ode(v, x, n_steps):
    pass

def cfg(eps_uncond, eps_cond, w):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
pi = np.array([0.3, 0.7]); mu = np.array([[-3.0], [2.0]]); sg = 0.8
x = np.array([[-3.0], [2.0], [0.3]])
s = gmm_score(x, pi, mu, sg)
def logp(z): return np.log(pi[0] * np.exp(-(z + 3) ** 2 / (2 * sg ** 2)) + pi[1] * np.exp(-(z - 2) ** 2 / (2 * sg ** 2)))
num = (logp(x[:, 0] + 1e-5) - logp(x[:, 0] - 1e-5)) / 2e-5
assert np.allclose(s[:, 0], num, atol=1e-5), "score matches the numerical gradient of log p"
from math import erf, sqrt
mu2, sg2 = np.array([[-1.5], [1.5]]), 0.9
X = langevin(lambda z: gmm_score(z, pi, mu2, sg2), rng.normal(size=(4000, 1)) * 3, 0.05, 1500, np.random.default_rng(1))
p_pos = pi[0] * (1 - 0.5 * (1 + erf(1.5 / (sg2 * sqrt(2))))) + pi[1] * 0.5 * (1 + erf(1.5 / (sg2 * sqrt(2))))
assert abs((X[:, 0] > 0).mean() - p_pos) < 0.03, "Langevin dynamics with the true score samples the mixture"
true_sd = np.sqrt(sg2 ** 2 + 1.5 ** 2 - (0.4 * 1.5) ** 2)
assert abs(X[:, 0].std() - true_sd) < 0.06
data = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
x0 = data[rng.integers(0, 3, 3000)]
sig = 0.5
true_noisy_score = lambda z: gmm_score(z, np.full(3, 1 / 3), data, sig)
l_true = dsm_loss(true_noisy_score, x0, sig, np.random.default_rng(5))
l_off = dsm_loss(lambda z: 1.1 * true_noisy_score(z), x0, sig, np.random.default_rng(5))
l_zero = dsm_loss(lambda z: 0 * z, x0, sig, np.random.default_rng(5))
assert l_true < l_off < l_zero, "the score of the noised data distribution minimises denoising score matching"
a, b = rng.normal(size=(4, 2)), rng.normal(size=(4, 2))
assert np.allclose(interpolate(a, b, 0.0), a) and np.allclose(interpolate(a, b, 1.0), b) and np.allclose(interpolate(a, b, 0.25), 0.75 * a + 0.25 * b)
t = 0.4; xs = np.array([[0.2, 0.3]])
x1s = data[rng.integers(0, 3, 400000)]; x0s = rng.standard_normal((400000, 2))
xt = interpolate(x0s, x1s, t)
near = np.sqrt(((xt - xs) ** 2).sum(1)) < 0.08
mc = (x1s[near] - x0s[near]).mean(0)
assert np.allclose(optimal_velocity(xs, t, data)[0], mc, atol=0.12), "the optimal velocity is E[x1 - x0 | x_t]"
Y = euler_ode(lambda z, tt: optimal_velocity(z, tt, data), np.random.default_rng(7).standard_normal((1500, 2)), 100)
dY = np.sqrt(((Y[:, None] - data[None]) ** 2).sum(-1))
assert (dY.min(1) < 0.1).mean() > 0.97, "integrating the flow carries noise onto the data"
assert np.all(np.abs(np.bincount(dY.argmin(1), minlength=3) / 1500 - 1 / 3) < 0.06)
eu, ec = np.array([1.0, 0.0]), np.array([0.0, 1.0])
assert np.allclose(cfg(eu, ec, 0.0), eu) and np.allclose(cfg(eu, ec, 1.0), ec) and np.allclose(cfg(eu, ec, 3.0), [-2.0, 3.0])
print("all good")
`,
solution:md`import numpy as np

def gmm_score(x, pi, mu, sigma):
    d2 = ((x[:, None, :] - mu[None]) ** 2).sum(-1)
    logits = np.log(pi)[None] - d2 / (2 * sigma ** 2)
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return (w @ mu - x) / sigma ** 2

def langevin(score, x, step, n_steps, rng):
    for _ in range(n_steps):
        x = x + step * score(x) + np.sqrt(2 * step) * rng.standard_normal(x.shape)
    return x

def dsm_loss(score, x0, sigma, rng):
    eps = rng.standard_normal(x0.shape)
    xn = x0 + sigma * eps
    return float(np.mean(np.sum((score(xn) + eps / sigma) ** 2, axis=1)))

def interpolate(x0, x1, t):
    return (1 - t) * x0 + t * x1

def optimal_velocity(x, t, data):
    d2 = ((x[:, None, :] - t * data[None]) ** 2).sum(-1)
    logits = -d2 / (2 * (1 - t) ** 2)
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return (w @ data - x) / (1 - t)

def euler_ode(v, x, n_steps):
    h = 1.0 / n_steps
    for k in range(n_steps):
        x = x + h * v(x, k * h)
    return x

def cfg(eps_uncond, eps_cond, w):
    return eps_uncond + w * (eps_cond - eps_uncond)
`}},
{id:"gm7",title:"Evaluating and scaling generative models",
brief:md`
## The evaluation problem

A classifier is judged on held-out labels. A generator has no labels, and what we want from it is several things at once: samples that look real (**fidelity**), samples that cover the variety of the data (**diversity**), samples that are new rather than copied (**novelty**), and, for conditional models, samples that match the condition. No single number captures all four. Module 1 showed that likelihood does not track sample quality, so the field uses sample-based metrics, computed in the feature space of a pre-trained network. Each has known biases, and reading results well means knowing them.

## Inception Score

Salimans et al. (2016) proposed passing samples through an ImageNet classifier (Inception v3) and computing
$$\operatorname{IS} = \exp\big(\mathbb E_x\operatorname{KL}(p(y\mid x)\,\|\,p(y))\big).$$
It is high when each sample is classified confidently (fidelity, as judged by the classifier) and the classes are spread evenly (diversity across classes). The exercises prove it lies between 1 and the number of classes. Its flaws are serious: it never looks at the real data, it cannot see diversity *within* a class, it rewards memorising one perfect image per class, and it is meaningless for data unlike ImageNet.

## Fréchet Inception Distance

**FID** (Heusel et al., 2017) compares generated and real images directly. Embed both sets with Inception's penultimate layer (2,048 features), fit a Gaussian to each, and compute the **Fréchet distance** between the Gaussians, which is the Wasserstein-2 distance between them:
$$\operatorname{FID} = \|\mu_r - \mu_g\|^2 + \operatorname{tr}\big(\Sigma_r + \Sigma_g - 2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}\big).$$
Lower is better; it penalises both low fidelity and low diversity, and it became the standard image-generation metric.

Its problems: it is **biased** upward at small sample sizes, by an amount that depends on the model, so FIDs computed with different numbers of samples cannot be compared (the lab measures this); it depends on implementation details such as image resizing; it summarises everything in two moments of one network's features; and Inception's features reflect ImageNet classification, not human perception. Stein et al. (2023) ran large human studies and found that FID ranks modern diffusion models unfairly against GANs, and that features from self-supervised models such as DINOv2 agree with human judgement much better.

:::check A model's FID is 3.1 with 50,000 samples, and a competitor reports 2.9 with 10,000. Which is better?
You cannot tell. The 10,000-sample estimate carries a larger upward bias, so the competitor might be even better than reported, but the two numbers are not on the same scale. Recompute both at the same sample size against the same reference set.
:::

## Precision and recall

FID blends fidelity and diversity into one number. Sajjadi et al. (2018) and Kynkäänniemi et al. (2019) separated them. Embed real and generated samples; approximate each set's manifold as the union of balls around its points, each with radius equal to the distance to its $k$-th nearest neighbour in the same set. **Precision** is the fraction of generated samples inside the real manifold; **recall** is the fraction of real samples inside the generated manifold. A mode-collapsed GAN has high precision and low recall; a blurry VAE has the reverse. The lab constructs both cases. Truncation tricks and guidance (module 6) trade recall for precision, which a single FID figure hides.

## Memorisation

A generator that reproduces its training set has perfect precision and recall, and excellent FID against training images. Novelty must be tested separately. Carlini et al. (2023) generated millions of images from Stable Diffusion and Imagen with training captions as prompts, and extracted more than a hundred near-exact copies of training images, mostly images duplicated many times in the training data. The privacy and copyright implications are real, and deduplicating training data is now standard. A simple check, used in the lab, flags a sample as a likely copy if its nearest training neighbour is much closer than its second-nearest. Module 5's lesson applies: the exact optimum of the diffusion objective *is* memorisation, so generalisation is something to verify, not assume.

:::pitfall Nearest neighbours in pixel space mislead
A shifted or recoloured copy of a training image can be far away in pixel distance, and two unrelated images with similar backgrounds can be close. Memorisation checks should use perceptual or self-supervised feature spaces, and should look at the matches with human eyes.
:::

## Scaling generators

Two architectural moves made today's large image and video models possible. **Latent diffusion** (Rombach et al., 2022) trains an autoencoder (a VAE with perceptual and adversarial losses, module 2) to compress images by a factor of about 48, then runs diffusion in the latent space. Most of the remaining information in pixels is imperceptible detail the decoder can restore, so the expensive diffusion model spends its capacity on semantics. Conditioning on text enters through cross-attention to a text encoder's outputs. This was Stable Diffusion.

**Diffusion transformers** (Peebles and Xie, 2023) replaced the U-Net with a plain transformer over patches of the latent, with the time step and condition injected through adaptive layer norm. Sample quality improved predictably with compute, like a language model's loss, and transformers brought the whole scaling toolkit of DE 404 with them. Video models generalise the patches to spacetime.

:::example A results table, read critically
A paper reports FID 2.1 (lower than the baseline's 2.4) at CFG 4, 250 sampling steps, versus the baseline at CFG 1.5, 50 steps. Ask: are the guidance weights each model's best, or chosen to favour one? What are precision and recall, since guidance trades one for the other? What is the cost in network evaluations, 500 against 100? And was the reference set the same? Most disagreements between generative-model papers dissolve under these four questions.
:::

## What the lab builds

You implement the matrix square root of a positive semi-definite matrix, the Fréchet distance and FID, and demonstrate FID's small-sample bias. You compute the Inception Score and check its bounds, implement $k$-NN precision and recall and show how mode dropping and blurring move them in opposite directions, and write a nearest-neighbour test that flags near-copies of training data.
`,
read:[
{min:40,t:"Heusel et al., GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID, 2017)",u:"https://arxiv.org/abs/1706.08500",req:true},
{min:30,t:"Kynkäänniemi et al., Improved Precision and Recall Metric for Assessing Generative Models (2019)",u:"https://arxiv.org/abs/1904.06991",req:true},
{min:45,t:"Rombach, Blattmann, Lorenz, Esser and Ommer, High-Resolution Image Synthesis with Latent Diffusion Models (2022)",u:"https://arxiv.org/abs/2112.10752",req:true},
{min:40,t:"Carlini et al., Extracting Training Data from Diffusion Models (2023)",u:"https://arxiv.org/abs/2301.13188",req:true},
{min:30,t:"Peebles and Xie, Scalable Diffusion Models with Transformers (2023)",u:"https://arxiv.org/abs/2212.09748",req:false},
{min:45,t:"Stein et al., Exposing flaws of generative model evaluation metrics and their unfair treatment of diffusion models (2023)",u:"https://arxiv.org/abs/2306.04675",req:false},
{min:20,t:"Salimans et al., Improved Techniques for Training GANs (Inception Score, 2016)",u:"https://arxiv.org/abs/1606.03498",req:false}],
ex:[
{t:"num",q:md`What is the Fréchet distance between $\mathcal N(0, 1)$ and $\mathcal N(1, 4)$?`,a:2,tol:1e-9,why:md`In one dimension it is $(\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2 = 1 + 1$.`},
{t:"num",q:md`A generator produces samples that a classifier assigns, with certainty, to each of 5 classes equally often. What is its Inception Score?`,a:5,tol:1e-9,why:md`$\exp(I(x; y)) = \exp(H(y)) = 5$, the maximum for 5 classes.`},
{t:"num",q:md`A latent diffusion autoencoder maps a 512×512 RGB image to a 64×64×4 latent. By what factor does this reduce the number of values the diffusion model must process?`,a:48,tol:0,why:md`$786{,}432/16{,}384 = 48$. Because diffusion cost scales with the number of values (and attention with its square), this is what made high-resolution text-to-image models affordable.`},
{t:"mc",q:md`Why should FID values computed with different numbers of samples not be compared?`,o:["The estimator is biased upward at small sample sizes, by an amount that depends on the sample size and the model","FID is undefined below 50,000 samples","FID decreases as more samples are used for any model, regardless of quality, so larger is always better","Different sample sizes use different Inception networks"],a:0,why:md`The lab measures this bias directly. Report FID at a fixed, stated number of samples (often 50,000) and against a fixed reference set.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Precision measures how many generated samples fall on the real data manifold; recall how much of the real manifold the samples cover","Mode dropping lowers recall more than precision","FID depends on features from a network trained on ImageNet, so it can misjudge images far from ImageNet","Diffusion models never reproduce training images","Diffusion transformers replace the U-Net with a transformer over latent patches"],a:[0,1,2,4],why:md`Carlini et al. extracted over a hundred near-copies of training images from Stable Diffusion and Imagen, mostly images duplicated many times in the training data.`},
{t:"proof",q:md`Prove that the Inception Score $\exp\big(\mathbb E_x\operatorname{KL}(p(y\mid x)\,\|\,p(y))\big)$, with $p(y) = \mathbb E_xp(y\mid x)$, lies between 1 and the number of classes $K$.`,sol:md`The expected KL is the mutual information: $\mathbb E_x\operatorname{KL}(p(y\mid x)\|p(y)) = \mathbb E_x\sum_yp(y\mid x)\log\frac{p(y\mid x)}{p(y)} = I(x; y)$.

Mutual information is non-negative, so the score is at least $e^0 = 1$, with equality when $p(y\mid x)$ does not depend on $x$ (all samples look alike to the classifier, or it is equally unsure about all of them).

Also $I(x; y) = H(y) - H(y\mid x)\le H(y)\le\log K$, since entropy is non-negative and the uniform distribution maximises entropy over $K$ outcomes. So the score is at most $K$, with equality when every sample is classified with certainty and the classes are used equally often. ∎

The proof also shows the score's blind spots: it never looks at real data, and it rewards one perfect image per class as highly as a diverse set.`}
],
lab:{title:"Lab: FID and its bias, Inception Score, precision and recall, and memorisation",pkgs:["numpy"],
prompt:md`1. \`sqrtm_psd(A)\`: the symmetric square root of a positive semi-definite matrix, via \`np.linalg.eigh\`.
2. \`frechet_distance(mu1, S1, mu2, S2)\` $= \|\mu_1 - \mu_2\|^2 + \operatorname{tr}(S_1 + S_2) - 2\operatorname{tr}\big((S_1^{1/2}S_2S_1^{1/2})^{1/2}\big)$, and \`fid_from_features(F1, F2)\` using sample means and covariances.
3. \`inception_score(probs)\` from a matrix of class probabilities, one row per sample.
4. \`pairwise_dist(A, B)\`, \`knn_radii(X, k)\` (each point's distance to its \`k\`-th nearest neighbour in \`X\`, not counting itself), and \`coverage_fraction(queries, ref, k)\`: the fraction of queries within the \`k\`-NN radius of at least one reference point.
5. \`precision_recall(real, fake, k=3)\`: Kynkäänniemi et al.'s metrics, returned as \`(precision, recall)\`.
6. \`copy_fraction(fake, train, ratio=1/3)\`: the fraction of generated samples whose nearest training point is less than \`ratio\` times as far as their second-nearest.`,
starter:md`import numpy as np

def sqrtm_psd(A):
    pass

def frechet_distance(mu1, S1, mu2, S2):
    pass

def fid_from_features(F1, F2):
    pass

def inception_score(probs, eps=1e-12):
    pass

def pairwise_dist(A, B):
    pass

def knn_radii(X, k):
    pass

def coverage_fraction(queries, ref, k):
    pass

def precision_recall(real, fake, k=3):
    pass

def copy_fraction(fake, train, ratio=1 / 3):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
A = rng.normal(size=(4, 4)); S = A @ A.T + 0.1 * np.eye(4)
R = sqrtm_psd(S); assert np.allclose(R @ R, S) and np.allclose(R, R.T)
assert np.isclose(frechet_distance(np.zeros(1), np.eye(1) * 4.0, np.ones(1) * 3, np.eye(1) * 9.0), 9 + 1), "in 1-D the Frechet distance is (m1-m2)^2 + (s1-s2)^2"
d1, d2 = np.array([1.0, 4.0, 9.0]), np.array([4.0, 1.0, 1.0])
assert np.isclose(frechet_distance(np.zeros(3), np.diag(d1), np.zeros(3), np.diag(d2)), np.sum((np.sqrt(d1) - np.sqrt(d2)) ** 2))
B = rng.normal(size=(4, 4)); S2 = B @ B.T + 0.1 * np.eye(4); m1, m2 = rng.normal(size=4), rng.normal(size=4)
f = frechet_distance(m1, S, m2, S2)
assert f > 0 and np.isclose(f, frechet_distance(m2, S2, m1, S)), "symmetric"
assert abs(frechet_distance(m1, S, m1, S)) < 1e-8
small = [fid_from_features(rng.normal(size=(50, 8)), rng.normal(size=(50, 8))) for _ in range(20)]
big = [fid_from_features(rng.normal(size=(2000, 8)), rng.normal(size=(2000, 8))) for _ in range(5)]
assert np.mean(small) > 5 * np.mean(big) > 0, "FID is biased upward at small sample sizes: compare only at equal n"
P = np.eye(10)[rng.integers(0, 10, 5000)]
assert abs(inception_score(P) - 10) < 0.1, "confident and evenly spread over 10 classes gives IS near 10"
assert np.isclose(inception_score(np.tile(np.eye(10)[3], (100, 1))), 1.0), "all one class gives IS 1"
assert np.isclose(inception_score(np.full((100, 10), 0.1)), 1.0), "unconfident predictions give IS 1"
centers = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], float)
real = centers[rng.integers(0, 4, 800)] + rng.normal(size=(800, 2))
dropped = centers[rng.integers(0, 2, 800)] + rng.normal(size=(800, 2))
blurry = centers[rng.integers(0, 4, 800)] + 3 * rng.normal(size=(800, 2))
p1, r1 = precision_recall(real, dropped)
p2, r2 = precision_recall(real, blurry)
p3, r3 = precision_recall(real, centers[rng.integers(0, 4, 800)] + rng.normal(size=(800, 2)))
assert p1 > 0.9 and r1 < 0.6, "mode dropping: high precision, low recall"
assert p2 < 0.6 and r2 > 0.8, "blurry samples: low precision, high recall"
assert p3 > 0.9 and r3 > 0.9
train = rng.normal(size=(300, 16))
gen = np.vstack([train[:30] + 0.01 * rng.normal(size=(30, 16)), rng.normal(size=(170, 16))])
assert abs(copy_fraction(gen, train) - 0.15) < 0.02, "near-copies of training points are flagged; fresh samples are not"
print("all good")
`,
solution:md`import numpy as np

def sqrtm_psd(A):
    w, V = np.linalg.eigh((A + A.T) / 2)
    return (V * np.sqrt(np.maximum(w, 0))) @ V.T

def frechet_distance(mu1, S1, mu2, S2):
    r = sqrtm_psd(S1)
    cross = np.trace(sqrtm_psd(r @ S2 @ r))
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(S1) + np.trace(S2) - 2 * cross)

def fid_from_features(F1, F2):
    return frechet_distance(F1.mean(0), np.cov(F1, rowvar=False), F2.mean(0), np.cov(F2, rowvar=False))

def inception_score(probs, eps=1e-12):
    py = probs.mean(axis=0)
    kl = np.sum(probs * (np.log(probs + eps) - np.log(py + eps)), axis=1)
    return float(np.exp(kl.mean()))

def pairwise_dist(A, B):
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
    return np.sqrt(np.maximum(d2, 0))

def knn_radii(X, k):
    D = pairwise_dist(X, X)
    return np.sort(D, axis=1)[:, k]

def coverage_fraction(queries, ref, k):
    r = knn_radii(ref, k)
    return float(np.mean((pairwise_dist(queries, ref) <= r[None]).any(axis=1)))

def precision_recall(real, fake, k=3):
    return coverage_fraction(fake, real, k), coverage_fraction(real, fake, k)

def copy_fraction(fake, train, ratio=1 / 3):
    D = np.sort(pairwise_dist(fake, train), axis=1)
    return float(np.mean(D[:, 0] < ratio * D[:, 1]))
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`What is $\operatorname{KL}(\mathcal N(1, e^{-1})\,\|\,\mathcal N(0, 1))$ in one dimension? (4 decimal places)`,a:0.683940,tol:2e-4,why:md`$\tfrac12(e^{-1} + 1 - 1 + 1) = \tfrac12(1 + e^{-1})\approx0.6839$.`},
{t:"num",q:md`If $z\sim\mathcal N(0, 1)$ and $x = 3z$, what is $\log p_X(0)$? (4 decimal places)`,a:-2.017551,tol:2e-4,why:md`$\log p_Z(0) - \log3 = -\tfrac12\log(2\pi) - \log3\approx-2.0176$.`},
{t:"num",q:md`With $\bar\alpha_t = 0.36$, $x_t = 1$ and predicted noise $\hat\varepsilon = 0.5$, what is the implied clean estimate $\hat x_0$?`,a:1.0,tol:1e-9,why:md`$\hat x_0 = (x_t - \sqrt{1 - \bar\alpha_t}\,\hat\varepsilon)/\sqrt{\bar\alpha_t} = (1 - 0.8\times0.5)/0.6 = 1$.`},
{t:"num",q:md`The GAN value function at the optimal discriminator equals $-\log4 + 2\operatorname{JSD}$. What is it when $p_g$ and $p_{\text{data}}$ have disjoint supports? (4 decimal places)`,a:0,tol:2e-4,why:md`$\operatorname{JSD} = \log2$, so the value is $-\log4 + 2\log2 = 0$: the discriminator is perfect, and the value no longer changes as the generator moves.`},
{t:"num",q:md`How many sequential network evaluations does DDIM with 50 steps need to produce a batch of 64 images?`,a:50,tol:0,why:md`The batch is processed in parallel; the steps are sequential.`},
{t:"mc",q:md`Which family offers exact likelihoods and one-pass sampling, at the cost of architectural constraints?`,o:["Normalising flows built from coupling layers","GANs","Autoregressive models","VAEs"],a:0,why:md`Autoregressive models have exact likelihoods but sequential sampling; VAEs give a bound; GANs give no likelihood.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The ELBO equals the log-likelihood when q is the exact posterior","Predicting the noise in diffusion is equivalent to estimating the score","FID compares Gaussians fitted to features of real and generated images","Classifier-free guidance with w = 1 gives the conditional model's prediction","Maximum likelihood is mode-seeking"],a:[0,1,2,3],why:md`Maximum likelihood minimises forward KL, which is mass-covering, not mode-seeking.`},
{t:"proof",q:md`Show that if a generative model's samples are exact copies of training points chosen uniformly, it maximises the training-set likelihood among all distributions, and explain what this implies about using training likelihood (or any metric computed against the training set) to judge generative models.`,sol:md`Let the training set be $x_1, \ldots, x_n$ (distinct, for simplicity). The average log-likelihood of a distribution $q$ on the training set is $\frac1n\sum_i\log q(x_i)$, maximised subject to $\sum_xq(x) = 1$ by $q(x_i) = 1/n$ (Gibbs' inequality, or a Lagrange multiplier argument), which is exactly the empirical distribution: sampling a training point uniformly at random.

So the training set's own empirical distribution is the maximum-likelihood model, and it generalises not at all: it assigns zero probability to every unseen point. Any evaluation that rewards closeness to the training set, including training likelihood and FID against training images, can be maximised by memorisation. Models must be judged on held-out data, and checked for copying directly, as in the module 7 lab. ∎`}
]},
project:{hours:24,title:"A diffusion model from scratch, honestly evaluated",
brief:md`Build and evaluate image generators on a small dataset (MNIST, Fashion-MNIST or CIFAR-10 at 32×32).

**Requirements**

1. **Baseline.** A convolutional VAE: report its ELBO in bits per dimension on the test set and show samples and reconstructions.
2. **Diffusion model.** A U-Net (or a small diffusion transformer) trained with the DDPM noise-prediction loss, written by you in PyTorch: the noise schedule, forward process, training loop and an exponential moving average of the weights.
3. **Samplers.** Ancestral DDPM sampling and DDIM; plot sample quality against the number of steps (10 to 1,000).
4. **Conditioning.** Class-conditional training with label dropout and classifier-free guidance; show the effect of the guidance weight on samples and on FID.
5. **Flow matching.** Retrain the same network with the conditional flow-matching objective and compare sample quality at equal numbers of function evaluations.
6. **Evaluation.** FID (with a fixed number of samples and a stated feature extractor), precision and recall, and a memorisation check: for 1,000 samples, find nearest training neighbours and report how many are near-copies.

**Write-up (four pages):** methods, a results table, the sampler and guidance curves, the comparison of objectives, and what the memorisation check found.`,
rubric:["VAE baseline with a correct bits-per-dimension figure","Own DDPM training loop with EMA, working samples","DDIM and step-count analysis","Classifier-free guidance with a guidance sweep","Flow-matching comparison at equal compute","FID, precision/recall and memorisation check, properly reported"]}
});
