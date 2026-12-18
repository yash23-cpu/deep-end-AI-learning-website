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
