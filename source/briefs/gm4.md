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
