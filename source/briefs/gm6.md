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
