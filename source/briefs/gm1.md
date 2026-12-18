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
