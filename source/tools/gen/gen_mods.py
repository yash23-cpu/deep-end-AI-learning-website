import sys; sys.path.insert(0,'/tmp/gen')
from common import *
LABDIR[0]='/tmp/gmlab'
AX="https://arxiv.org/abs/"
mods=[]
mods.append(r'''{id:"gm1",title:"Generative modelling: likelihood, divergences and latent variables",
brief:md`x`,
'''+reads(
rd(120,"Murphy, Probabilistic Machine Learning: Advanced Topics (2023), chapter 20 on generative models (overview)","https://probml.github.io/pml-book/book2.html",True),
rd(90,"Bishop, Pattern Recognition and Machine Learning (2006), chapter 9 on mixture models and EM","https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/",True),
rd(30,"Theis, van den Oord and Bethge, A note on the evaluation of generative models (2016)",AX+"1511.01844",True),
rd(60,"Dempster, Laird and Rubin, Maximum Likelihood from Incomplete Data via the EM Algorithm (1977)","https://doi.org/10.1111/j.2517-6161.1977.tb01600.x",False),
rd(30,"Minka, Divergence measures and message passing (2005)","https://www.microsoft.com/en-us/research/publication/divergence-measures-and-message-passing/",False))+r'''ex:[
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
'''+lab("Lab: Gaussian mixtures by EM, bits per dimension, and forward versus reverse KL",r'''1. \`logsumexp(a, axis=-1)\`, stable.
2. \`log_gaussian(X, mu, S)\`: log-density of each row of \`X\` under $\mathcal N(\mu, S)$, using a Cholesky factor rather than an explicit inverse.
3. \`gmm_logpdf(X, pi, mu, S)\` for a mixture with weights \`pi\`, means \`mu\` \`(K, d)\` and covariances \`S\` \`(K, d, d)\`.
4. \`gmm_em(X, K, iters, seed=0, reg=1e-6)\`: initialise the means at \`K\` distinct data points chosen with \`np.random.default_rng(seed)\`, every covariance at the data covariance plus \`reg\` times the identity, and equal weights. Run \`iters\` EM iterations, recording the total log-likelihood *before* each M-step. Return \`(pi, mu, S, history)\`.
5. \`bits_per_dim(nll_nats, D)\` and \`dequantized_bpd(logp_unit, D)\`: bits per dimension for 8-bit data scaled to $[0, 1]^D$, given a continuous log-density there (uniform dequantisation adds $D\ln256$ nats).
6. \`fit_forward_kl(xs, p)\`: the Gaussian minimising $\operatorname{KL}(p\,\|\,q)$ for a density tabulated on a grid (match the moments). \`reverse_kl(xs, p, m, s)\` by quadrature, and \`fit_reverse_kl(xs, p, means, sds)\` by grid search, returning \`(m, s)\`.''',"gm1_sol.py","gm1_test.py")+r'''},''')
mods.append(r'''{id:"gm2",title:"Variational autoencoders",
brief:md`x`,
'''+reads(
rd(45,"Kingma and Welling, Auto-Encoding Variational Bayes (2014)",AX+"1312.6114",True),
rd(120,"Kingma and Welling, An Introduction to Variational Autoencoders (2019)",AX+"1906.02691",True),
rd(40,"Burda, Grosse and Salakhutdinov, Importance Weighted Autoencoders (2016)",AX+"1509.00519",True),
rd(40,"Rezende, Mohamed and Wierstra, Stochastic Backpropagation and Approximate Inference in Deep Generative Models (2014)",AX+"1401.4082",False),
rd(30,"Higgins et al., beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework (2017)","https://openreview.net/forum?id=Sy2fzU9gl",False),
rd(30,"van den Oord, Vinyals and Kavukcuoglu, Neural Discrete Representation Learning (VQ-VAE, 2017)",AX+"1711.00937",False))+r'''ex:[
{t:"num",q:md`What is $\operatorname{KL}(\mathcal N(0, 4)\,\|\,\mathcal N(0, 1))$ in nats? (4 decimal places)`,a:0.806853,tol:2e-4,why:md`$\tfrac12(\sigma^2 + \mu^2 - 1 - \ln\sigma^2) = \tfrac12(4 - 1 - \ln4)\approx0.8069$.`},
{t:"num",q:md`What is $\operatorname{KL}(\mathcal N((1, 1), I)\,\|\,\mathcal N(0, I))$?`,a:1,tol:1e-9,why:md`With unit variances only the mean term remains: $\tfrac12\|\mu\|^2 = 1$.`},
{t:"num",q:md`In the linear-Gaussian model $z\sim\mathcal N(0, 1)$, $x\mid z\sim\mathcal N(wz + b, I)$ with $\|w\|^2 = 3$, what is the posterior variance of $z$ given $x$?`,a:0.25,tol:1e-9,why:md`$(1 + \|w\|^2/\sigma^2)^{-1} = 1/4$, whatever $x$ is. The lab uses this model because its exact posterior and likelihood are known.`},
{t:"mc",q:md`What does the reparameterisation trick achieve?`,o:[md`Writing $z = \mu + \sigma\odot\varepsilon$ with $\varepsilon\sim\mathcal N(0, I)$ moves the randomness out of the parameters, so gradients of $\mathbb E_q[f(z)]$ can flow through $f$ with low variance`,"It makes the posterior exact","It removes the KL term from the ELBO","It allows discrete latent variables"],a:0,why:md`The alternative, the score-function (REINFORCE) estimator, is unbiased but typically far noisier, as the lab measures. Discrete latents cannot be reparameterised this way, which is why VQ-VAE uses a straight-through estimator.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The gap between log-likelihood and the ELBO is the KL from q to the true posterior","The IWAE bound with K = 1 equals the ELBO","A diagonal Gaussian q can exactly match any posterior","Posterior collapse is when the decoder ignores z and q matches the prior","VAE samples tend to be blurry partly because a Gaussian likelihood averages over plausible outputs"],a:[0,1,3,4],why:md`A diagonal q cannot represent posterior correlations; the gap that remains is the amortisation and approximation error the lab exhibits.`},
{t:"proof",q:md`Let $w_k = p(x, z_k)/q(z_k)$ with $z_1, \ldots, z_K$ drawn independently from $q$, and $\mathcal L_K = \mathbb E\big[\log\frac1K\sum_kw_k\big]$. Prove that $\mathcal L_K\le\log p(x)$, and that $\mathcal L_1$ is the ELBO.`,sol:md`Each $w_k$ has $\mathbb E_q[w_k] = \int q(z)\frac{p(x, z)}{q(z)}\,dz = p(x)$, so $\mathbb E\big[\frac1K\sum_kw_k\big] = p(x)$. Since log is concave, Jensen's inequality gives
$$\mathcal L_K = \mathbb E\Big[\log\frac1K\sum_kw_k\Big]\le\log\mathbb E\Big[\frac1K\sum_kw_k\Big] = \log p(x).$$
For $K = 1$, $\mathcal L_1 = \mathbb E_q[\log p(x, z) - \log q(z)]$, the ELBO. Burda et al. further show $\mathcal L_K\le\mathcal L_{K+1}$ and that $\mathcal L_K\to\log p(x)$ when the weights are bounded, because the average concentrates around $p(x)$ as $K$ grows. ∎`}
],
'''+lab("Lab: the ELBO, importance-weighted bounds and gradient estimators in an exactly solvable model",r'''The model is linear-Gaussian: $z\sim\mathcal N(0, I_k)$ and $x\mid z\sim\mathcal N(Wz + b, s_2I)$, so $p(x) = \mathcal N(b, WW^\top + s_2I)$.

1. \`gaussian_kl(mu, logvar)\`: $\operatorname{KL}(\mathcal N(\mu, \operatorname{diag}e^{\text{logvar}})\,\|\,\mathcal N(0, I))$ over the last axis.
2. \`log_normal(x, mean, var)\`: diagonal Gaussian log-density summed over the last axis (broadcasting).
3. \`log_marginal(x, W, b, s2)\` and \`exact_posterior(x, W, b, s2)\` returning \`(mean, cov)\`.
4. \`elbo_analytic(x, W, b, s2, mu_q, logvar_q)\`: the ELBO for a diagonal Gaussian \`q\`, in closed form.
5. \`log_weights(x, W, b, s2, mu_q, logvar_q, n, rng)\`: draw \`n\` reparameterised samples $z = \mu + \sigma\varepsilon$ with \`rng.standard_normal((n, k))\` and return $\log p(x, z) - \log q(z)$ for each. Then \`elbo_mc(...)\` (their mean) and \`iwae_bound(x, W, b, s2, mu_q, logvar_q, K, rng)\` (a stable log-mean-exp of \`K\` weights).
6. \`reparam_grad(f_prime, mu, n, rng)\` and \`score_function_grad(f, mu, n, rng)\`: per-sample estimates of $\frac{d}{d\mu}\mathbb E_{z\sim\mathcal N(\mu, 1)}[f(z)]$, each from \`n\` draws of \`rng.standard_normal(n)\`.''',"gm2_sol.py","gm2_test.py")+r'''},''')
mods.append(r'''{id:"gm3",title:"Exact likelihood: autoregressive models and normalising flows",
brief:md`x`,
'''+reads(
rd(90,"Papamakarios, Nalisnick, Rezende, Mohamed and Lakshminarayanan, Normalizing Flows for Probabilistic Modeling and Inference (2021)",AX+"1912.02762",True),
rd(40,"Dinh, Sohl-Dickstein and Bengio, Density Estimation using Real NVP (2017)",AX+"1605.08803",True),
rd(30,"Germain, Gregor, Murray and Larochelle, MADE: Masked Autoencoder for Distribution Estimation (2015)",AX+"1502.03509",True),
rd(40,"van den Oord, Kalchbrenner and Kavukcuoglu, Pixel Recurrent Neural Networks (2016)",AX+"1601.06759",False),
rd(30,"Kingma and Dhariwal, Glow: Generative Flow with Invertible 1x1 Convolutions (2018)",AX+"1807.03039",False),
rd(30,"Papamakarios, Pavlakou and Murray, Masked Autoregressive Flow for Density Estimation (2017)",AX+"1705.07057",False))+r'''ex:[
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
'''+lab("Lab: a RealNVP-style flow and a MADE network",r'''1. \`mlp(h, p)\`: $\tanh(hW_1 + b_1)W_2 + b_2$ with parameters in a dictionary.
2. \`coupling_forward(x, mask, ps, pt)\`: with $x_m = x\odot\text{mask}$, $s = \tanh(\operatorname{mlp}(x_m, p_s))\odot(1 - \text{mask})$ and $t = \operatorname{mlp}(x_m, p_t)\odot(1 - \text{mask})$, return $y = x_m + (1 - \text{mask})\odot(x\odot e^s + t)$ and the per-row log-determinant. \`coupling_inverse(y, mask, ps, pt)\` inverts it.
3. \`flow_forward(x, layers)\` and \`flow_inverse(z, layers)\` for a list of \`(mask, ps, pt)\`, and \`flow_logprob(x, layers)\` with a standard normal base.
4. \`made_masks(D, hidden)\`: inputs get degrees $1, \ldots, D$; hidden unit $j$ of each layer gets degree $(j\bmod(D - 1)) + 1$; a hidden connection is allowed when the receiving degree is at least the sending degree, and an output connection to output $i$ only from degrees strictly below $i$. Return one \`(fan_in, fan_out)\` 0/1 mask per weight matrix.
5. \`made_forward(x, Ws, masks)\`: tanh hidden layers, linear output, every weight multiplied by its mask.''',"gm3_sol.py","gm3_test.py")+r'''},''')
mods.append(r'''{id:"gm4",title:"Generative adversarial networks",
brief:md`x`,
'''+reads(
rd(40,"Goodfellow et al., Generative Adversarial Nets (2014)",AX+"1406.2661",True),
rd(60,"Goodfellow, NIPS 2016 Tutorial: Generative Adversarial Networks (2016)",AX+"1701.00160",True),
rd(40,"Arjovsky, Chintala and Bottou, Wasserstein GAN (2017)",AX+"1701.07875",True),
rd(40,"Mescheder, Geiger and Nowozin, Which Training Methods for GANs do actually Converge? (2018)",AX+"1801.04406",False),
rd(30,"Gulrajani et al., Improved Training of Wasserstein GANs (2017)",AX+"1704.00028",False),
rd(40,"Karras, Laine and Aila, A Style-Based Generator Architecture for Generative Adversarial Networks (2019)",AX+"1812.04948",False))+r'''ex:[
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
'''+lab("Lab: the optimal discriminator, saturating losses and the dynamics of games",r'''1. \`optimal_discriminator(p, q)\` for discrete distributions, \`gan_value(p, q, D)\` (terms with zero probability contribute 0), \`kl(p, q)\` and \`jsd(p, q)\`.
2. \`sigmoid(a)\`, and the derivatives with respect to the discriminator logit $a$ on a fake sample of the saturating generator loss $\log(1 - \sigma(a))$ (\`saturating_grad\`) and the non-saturating loss $-\log\sigma(a)$ (\`nonsaturating_grad\`).
3. For the game $\min_x\max_yxy$, return each method's whole trajectory as a \`(steps + 1, 2)\` array, starting from the initial point. In \`simultaneous_gda(x, y, lr, steps)\` both players step from the same point. In \`alternating_gda(x, y, lr, steps)\`, \`x\` steps first and then \`y\` responds to the new \`x\`. In \`extragradient(x, y, lr, steps)\`, take a look-ahead simultaneous step, then update the original point using the gradients at the look-ahead point.
4. \`wasserstein1_1d(a, b)\` for two equal-size samples: the mean absolute difference of the sorted samples.''',"gm4_sol.py","gm4_test.py")+r'''},''')
mods.append(r'''{id:"gm5",title:"Diffusion models",
brief:md`x`,
'''+reads(
rd(60,"Ho, Jain and Abbeel, Denoising Diffusion Probabilistic Models (2020)",AX+"2006.11239",True),
rd(45,"Weng, What are Diffusion Models? (2021)","https://lilianweng.github.io/posts/2021-07-11-diffusion-models/",True),
rd(40,"Song, Meng and Ermon, Denoising Diffusion Implicit Models (2021)",AX+"2010.02502",True),
rd(40,"Sohl-Dickstein, Weiss, Maheswaranathan and Ganguli, Deep Unsupervised Learning using Nonequilibrium Thermodynamics (2015)",AX+"1503.03585",False),
rd(30,"Nichol and Dhariwal, Improved Denoising Diffusion Probabilistic Models (2021)",AX+"2102.09672",False),
rd(60,"Karras, Aittala, Aila and Laine, Elucidating the Design Space of Diffusion-Based Generative Models (2022)",AX+"2206.00364",False),
rd(40,"Kadkhodaie, Guth, Simoncelli and Mallat, Generalization in diffusion models arises from geometry-adaptive harmonic representations (2024)",AX+"2310.02557",False))+r'''ex:[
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
'''+lab("Lab: noise schedules, the forward posterior, the optimal denoiser and two samplers",r'''Index time steps $t = 0, \ldots, T - 1$, with $\bar\alpha$ the cumulative product of $1 - \beta$ (so step 0 already has some noise).

1. \`linear_betas(T, b1=1e-4, b2=0.02)\`, \`cosine_alpha_bar(T, s=0.008)\` (Nichol and Dhariwal: $f(t) = \cos^2\!\big(\frac{t/T + s}{1 + s}\cdot\frac\pi2\big)$, returning $f(t)/f(0)$ for $t = 1, \ldots, T$), and \`betas_from_alpha_bar(abar, max_beta=0.999)\`.
2. \`q_sample(x0, t, abar, eps)\`.
3. \`posterior_mean_var(x0, xt, t, betas)\`: the mean and variance of $q(x_{t-1}\mid x_t, x_0)$, using $\bar\alpha_{-1} = 1$.
4. \`optimal_denoiser(xt, t, abar, data)\`: for a dataset of points (rows of \`data\`), $\mathbb E[x_0\mid x_t]$ is a softmax-weighted average of the points. Return \`(x0_hat, eps_hat)\`.
5. \`ddpm_sample(n, dim, betas, denoise, rng)\`: start from \`rng.standard_normal((n, dim))\`; at each step from $T - 1$ down to 0, call \`denoise(x, t, abar)\`, take the posterior mean, and add posterior noise except at $t = 0$.
6. \`ddim_sample(xT, abar, denoise, steps)\`: deterministic DDIM on the time steps \`np.linspace(T - 1, 0, steps).round().astype(int)\`, returning the final $\hat x_0$.''',"gm5_sol.py","gm5_test.py")+r'''},''')
mods.append(r'''{id:"gm6",title:"Scores, flows and guidance",
brief:md`x`,
'''+reads(
rd(45,"Song, Generative Modeling by Estimating Gradients of the Data Distribution (2021)","https://yang-song.net/blog/2021/score/",True),
rd(60,"Song, Sohl-Dickstein, Kingma, Kumar, Ermon and Poole, Score-Based Generative Modeling through Stochastic Differential Equations (2021)",AX+"2011.13456",True),
rd(45,"Lipman, Chen, Ben-Hamu, Nickel and Le, Flow Matching for Generative Modeling (2023)",AX+"2210.02747",True),
rd(20,"Ho and Salimans, Classifier-Free Diffusion Guidance (2022)",AX+"2207.12598",True),
rd(40,"Liu, Gong and Liu, Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow (2023)",AX+"2209.03003",False),
rd(30,"Vincent, A Connection Between Score Matching and Denoising Autoencoders (2011)","https://doi.org/10.1162/NECO_a_00142",False),
rd(30,"Efron, Tweedie's Formula and Selection Bias (2011)","https://doi.org/10.1198/jasa.2011.tm11181",False))+r'''ex:[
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
'''+lab("Lab: Langevin sampling, denoising score matching, flow matching and guidance",r'''1. \`gmm_score(x, pi, mu, sigma)\`: the score of an isotropic Gaussian mixture (shared standard deviation \`sigma\`) at each row of \`x\`.
2. \`langevin(score, x, step, n_steps, rng)\`: unadjusted Langevin dynamics $x\leftarrow x + h\,s(x) + \sqrt{2h}\,\xi$ with \`rng.standard_normal\`.
3. \`dsm_loss(score, x0, sigma, rng)\`: the denoising score-matching loss $\mathbb E\|s(x_0 + \sigma\varepsilon) + \varepsilon/\sigma\|^2$, averaged over rows.
4. \`interpolate(x0, x1, t)\`: the linear path from noise \`x0\` to data \`x1\`.
5. \`optimal_velocity(x, t, data)\`: for $x_0\sim\mathcal N(0, I)$ and $x_1$ uniform over the rows of \`data\`, the marginal velocity $\mathbb E[x_1 - x_0\mid x_t = x]$.
6. \`euler_ode(v, x, n_steps)\`: integrate $\dot x = v(x, t)$ from $t = 0$ to 1, evaluating $v$ at $t = k/n$.
7. \`cfg(eps_uncond, eps_cond, w)\`.''',"gm6_sol.py","gm6_test.py")+r'''},''')
mods.append(r'''{id:"gm7",title:"Evaluating and scaling generative models",
brief:md`x`,
'''+reads(
rd(40,"Heusel et al., GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID, 2017)",AX+"1706.08500",True),
rd(30,"Kynkäänniemi et al., Improved Precision and Recall Metric for Assessing Generative Models (2019)",AX+"1904.06991",True),
rd(45,"Rombach, Blattmann, Lorenz, Esser and Ommer, High-Resolution Image Synthesis with Latent Diffusion Models (2022)",AX+"2112.10752",True),
rd(40,"Carlini et al., Extracting Training Data from Diffusion Models (2023)",AX+"2301.13188",True),
rd(30,"Peebles and Xie, Scalable Diffusion Models with Transformers (2023)",AX+"2212.09748",False),
rd(45,"Stein et al., Exposing flaws of generative model evaluation metrics and their unfair treatment of diffusion models (2023)",AX+"2306.04675",False),
rd(20,"Salimans et al., Improved Techniques for Training GANs (Inception Score, 2016)",AX+"1606.03498",False))+r'''ex:[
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
'''+lab("Lab: FID and its bias, Inception Score, precision and recall, and memorisation",r'''1. \`sqrtm_psd(A)\`: the symmetric square root of a positive semi-definite matrix, via \`np.linalg.eigh\`.
2. \`frechet_distance(mu1, S1, mu2, S2)\` $= \|\mu_1 - \mu_2\|^2 + \operatorname{tr}(S_1 + S_2) - 2\operatorname{tr}\big((S_1^{1/2}S_2S_1^{1/2})^{1/2}\big)$, and \`fid_from_features(F1, F2)\` using sample means and covariances.
3. \`inception_score(probs)\` from a matrix of class probabilities, one row per sample.
4. \`pairwise_dist(A, B)\`, \`knn_radii(X, k)\` (each point's distance to its \`k\`-th nearest neighbour in \`X\`, not counting itself), and \`coverage_fraction(queries, ref, k)\`: the fraction of queries within the \`k\`-NN radius of at least one reference point.
5. \`precision_recall(real, fake, k=3)\`: Kynkäänniemi et al.'s metrics, returned as \`(precision, recall)\`.
6. \`copy_fraction(fake, train, ratio=1/3)\`: the fraction of generated samples whose nearest training point is less than \`ratio\` times as far as their second-nearest.''',"gm7_sol.py","gm7_test.py")+r'''},''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`What is $\operatorname{KL}(\mathcal N(1, e^{-1})\,\|\,\mathcal N(0, 1))$ in one dimension? (4 decimal places)`,a:0.683940,tol:2e-4,why:md`$\tfrac12(e^{-1} + 1 - 1 + 1) = \tfrac12(1 + e^{-1})\approx0.6839$.`},
{t:"num",q:md`If $z\sim\mathcal N(0, 1)$ and $x = 3z$, what is $\log p_X(0)$? (4 decimal places)`,a:-2.017551,tol:2e-4,why:md`$\log p_Z(0) - \log3 = -\tfrac12\log(2\pi) - \log3\approx-2.0176$.`},
{t:"num",q:md`With $\bar\alpha_t = 0.36$, $x_t = 1$ and predicted noise $\hat\varepsilon = 0.5$, what is the implied clean estimate $\hat x_0$?`,a:1.0,tol:1e-9,why:md`$\hat x_0 = (x_t - \sqrt{1 - \bar\alpha_t}\,\hat\varepsilon)/\sqrt{\bar\alpha_t} = (1 - 0.8\times0.5)/0.6 = 1$.`},
{t:"num",q:md`The GAN value function at the optimal discriminator equals $-\log4 + 2\operatorname{JSD}$. What is it when $p_g$ and $p_{\text{data}}$ have disjoint supports? (4 decimal places)`,a:0,tol:2e-4,why:md`$\operatorname{JSD} = \log2$, so the value is $-\log4 + 2\log2 = 0$: the discriminator is perfect, and the value no longer changes as the generator moves.`},
{t:"num",q:md`How many sequential network evaluations does DDIM with 50 steps need to produce a batch of 64 images?`,a:50,tol:0,why:md`The batch is processed in parallel; the steps are sequential.`},
{t:"mc",q:md`Which family offers exact likelihoods and one-pass sampling, at the cost of architectural constraints?`,o:["Normalising flows built from coupling layers","GANs","Autoregressive models","VAEs"],a:0,why:md`Autoregressive models have exact likelihoods but sequential sampling; VAEs give a bound; GANs give no likelihood.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The ELBO equals the log-likelihood when q is the exact posterior","Predicting the noise in diffusion is equivalent to estimating the score","FID compares Gaussians fitted to features of real and generated images","Classifier-free guidance with w = 1 gives the conditional model's prediction","Maximum likelihood is mode-seeking"],a:[0,1,2,3],why:md`Maximum likelihood minimises forward KL, which is mass-covering, not mode-seeking.`},
{t:"proof",q:md`Show that if a generative model's samples are exact copies of training points chosen uniformly, it maximises the training-set likelihood among all distributions, and explain what this implies about using training likelihood (or any metric computed against the training set) to judge generative models.`,sol:md`Let the training set be $x_1, \ldots, x_n$ (distinct, for simplicity). The average log-likelihood of a distribution $q$ on the training set is $\frac1n\sum_i\log q(x_i)$, maximised subject to $\sum_xq(x) = 1$ by $q(x_i) = 1/n$ (Gibbs' inequality, or a Lagrange multiplier argument), which is exactly the empirical distribution: sampling a training point uniformly at random.

So the training set's own empirical distribution is the maximum-likelihood model, and it generalises not at all: it assigns zero probability to every unseen point. Any evaluation that rewards closeness to the training set, including training likelihood and FID against training images, can be maximised by memorisation. Models must be judged on held-out data, and checked for copying directly, as in the module 7 lab. ∎`}
]},'''
project=r'''project:{hours:24,title:"A diffusion model from scratch, honestly evaluated",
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
});'''
head=r'''DE.course({
id:"gen",code:"DE 405",zone:4,order:5,title:"Generative Models",
tagline:"Latent-variable models and EM, variational autoencoders, autoregressive models and normalising flows, GANs, diffusion and flow matching, and how to evaluate what a generator has learned.",
modeled:[["Stanford CS236 Deep Generative Models","https://deepgenerativemodels.github.io/"],["MIT 6.S184 Flow Matching and Diffusion Models","https://diffusion.csail.mit.edu/"]],
texts:[["Murphy, Probabilistic Machine Learning: Advanced Topics (free)","https://probml.github.io/pml-book/book2.html"],["Bishop and Bishop, Deep Learning: Foundations and Concepts (free to read online)","https://www.bishopbook.com/"],["Tomczak, Deep Generative Modeling, 2nd ed. (Springer, 2024)","https://link.springer.com/book/10.1007/978-3-031-64087-2"]],
prereq:["dl","pgm"],
intro:md`A classifier learns $p(y\mid x)$; a generative model learns $p(x)$ itself, well enough to sample new images, sounds, molecules or text from it. This course covers the five families that have each, at some point, been the state of the art: latent-variable models fitted by EM and variational inference, autoregressive models and normalising flows with exact likelihoods, adversarial networks, and diffusion and flow-matching models, which now generate most images, video and audio. It ends with the hard question of how to tell whether a generator is any good, and whether it has merely memorised its training data.

It follows Stanford's CS236 and MIT's 6.S184, with the original papers as primary sources. DE 404 covered autoregressive language models; this course concentrates on continuous data.

**Format.** Seven modules, each with a lab built on models whose exact answers are known (linear-Gaussian VAEs, finite datasets with exact denoisers, Gaussian mixtures with exact scores), so every claim in the briefings is checked numerically.`,
modules:[
'''
assemble(head,mods,exam,project,'/home/user/deepend/content/4-5-gen.js')
