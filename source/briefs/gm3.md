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
