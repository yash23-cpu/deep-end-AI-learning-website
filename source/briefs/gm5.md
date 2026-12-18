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
