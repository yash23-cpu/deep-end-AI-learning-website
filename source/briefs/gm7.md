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
