## Relative entropy

The **Kullback–Leibler divergence** (relative entropy) from $q$ to $p$ is
$$D_{\mathrm{KL}}(p\,\|\,q) = \sum_xp(x)\log\frac{p(x)}{q(x)} = \mathbb E_{x\sim p}\big[\log p(x) - \log q(x)\big].$$
Read it through coding: if data come from $p$ but you use a code optimised for $q$ (lengths $-\log q(x)$), you pay $D_{\mathrm{KL}}(p\,\|\,q)$ extra bits per symbol on average. It is infinite if $q(x) = 0$ somewhere $p(x) > 0$: you assigned no codeword to something that happens.

**Gibbs' inequality.** $D_{\mathrm{KL}}(p\,\|\,q)\ge0$, with equality if and only if $p = q$.

*Proof.* $-\log$ is strictly convex, so by Jensen's inequality,
$$D_{\mathrm{KL}}(p\,\|\,q) = \mathbb E_p\Big[-\log\frac{q(X)}{p(X)}\Big]\ge-\log\mathbb E_p\Big[\frac{q(X)}{p(X)}\Big] = -\log\sum_{x: p(x)>0}q(x)\ge-\log1 = 0.$$
Equality in Jensen needs $q/p$ to be constant on the support of $p$, and the last step needs $q$ to put all its mass there, which together force $p = q$. ∎

Almost every inequality in information theory follows from this one. For example, $H(X)\le\log K$ because $\log K - H(X) = D_{\mathrm{KL}}(p\,\|\,\text{uniform})\ge0$, and $I(X; Y)\ge0$ because mutual information is a KL divergence.

:::pitfall KL is not a distance
It is not symmetric, $D_{\mathrm{KL}}(p\,\|\,q)\ne D_{\mathrm{KL}}(q\,\|\,p)$ in general, and it violates the triangle inequality. For $p = (\frac12, \frac12)$ and $q = (\frac9{10}, \frac1{10})$, $D(p\,\|\,q)\approx0.737$ bits but $D(q\,\|\,p)\approx0.531$ bits. Which direction you minimise changes the answer, as the last section shows.
:::

## Cross-entropy and maximum likelihood

The **cross-entropy** of $q$ relative to $p$ is the expected code length when coding $p$-data with $q$'s code:
$$H(p, q) = -\sum_xp(x)\log q(x) = H(p) + D_{\mathrm{KL}}(p\,\|\,q).$$
Now let $p$ be the empirical distribution of a training set $x_1, \ldots, x_N$ and $q_\theta$ a model. Then
$$H(\hat p, q_\theta) = -\frac1N\sum_{i=1}^N\log q_\theta(x_i),$$
which is the average negative log-likelihood. Since $H(\hat p)$ doesn't depend on $\theta$, **maximum likelihood is minimisation of the KL divergence from the data distribution to the model.** The cross-entropy loss of a classifier is the same quantity with $\hat p$ the one-hot label distribution. The irreducible part of the loss is $H(p)$, the entropy of the data itself: no model can push the loss below it, which is one reason language-model loss curves flatten.

:::example Label smoothing in information terms
With label smoothing at level $\varepsilon$, the target for a $K$-class problem becomes $(1 - \varepsilon)$ on the true class and $\varepsilon/(K - 1)$ on each other class. The cross-entropy to this target is minimised by predicting exactly the smoothed distribution, so the model is told never to be more than $1 - \varepsilon$ confident. With $K = 1000$ and $\varepsilon = 0.1$, the best achievable loss is the entropy of the target, $h(0.1) + 0.1\log_2999\approx0.469 + 0.997\approx1.47$ bits, instead of 0. Smoothing trades some calibration of the top class for robustness and better-behaved logits.
:::

## Perplexity

A language model's quality is usually reported as **perplexity**, the exponentiated cross-entropy per token on held-out text:
$$\mathrm{PPL} = 2^{H(\hat p, q)}\ \text{(bits)} = e^{H(\hat p, q)}\ \text{(nats)}.$$
It is the *effective branching factor*: a perplexity of 20 means the model is, on average, as uncertain as if it were choosing uniformly among 20 tokens. A uniform model over a vocabulary of $V$ tokens has perplexity exactly $V$; a perfect model has perplexity 1. Perplexity is only comparable between models with the **same tokeniser**, because a tokeniser with longer tokens has fewer, harder predictions. To compare across tokenisers, convert to **bits per byte** (or per character): total bits for the text divided by its length in bytes.

:::check A model has a cross-entropy of 3.0 nats per token on a test set. What is its perplexity, and how many bits per character is that if tokens average 4 characters?
Perplexity is $e^3\approx20.1$. Bits per token are $3/\ln2\approx4.33$, so bits per character are about $4.33/4\approx1.08$.
:::

**Smoothing.** A model estimated by counting assigns probability zero to anything unseen, which makes held-out cross-entropy infinite. *Add-$k$ smoothing* adds $k$ to every count before normalising. Large $k$ pulls the model towards uniform; tiny $k$ trusts the counts. The best $k$ is chosen on held-out data, a first taste of the bias–variance trade-off in language modelling.

## Forward and reverse KL

When the model family cannot represent the truth, the direction of the divergence decides which compromise you get. Suppose $p$ is a mixture of two well-separated Gaussians and $q$ must be a single Gaussian.

- **Forward KL**, $\min_qD_{\mathrm{KL}}(p\,\|\,q)$, is what maximum likelihood minimises. It is huge wherever $p > 0$ but $q\approx0$, so $q$ must **cover all of $p$'s mass**: it sits between the modes with a wide variance, putting a lot of probability where $p$ has almost none.
- **Reverse KL**, $\min_qD_{\mathrm{KL}}(q\,\|\,p)$, is huge wherever $q > 0$ but $p\approx0$, so $q$ avoids regions where $p$ is small and **locks onto one mode**, ignoring the other.

Both behaviours matter in practice. Variational inference minimises the reverse KL, which is why it tends to underestimate posterior uncertainty. Reinforcement learning from human feedback penalises the reverse KL from the policy to a reference model, $D_{\mathrm{KL}}(\pi\,\|\,\pi_{\text{ref}})$, which lets the policy concentrate on a few high-reward modes of the reference model's behaviour; that is one explanation for the reduced diversity of RLHF-tuned models. Maximum likelihood pretraining, by contrast, is mass-covering, which is why base models produce such varied (and sometimes strange) outputs.

:::check Why does the forward-KL fit in the example above put substantial probability at 0, where $p$ is nearly zero?
Because forward KL weights errors by $p$: the cost of $q$ being small somewhere $p$ is large is severe, while the cost of $q$ being large where $p$ is tiny is almost nothing, since those terms are multiplied by $p(x)\approx0$. Covering both modes with one Gaussian forces mass into the gap.
:::

## In the lab

You will implement KL divergence and cross-entropy (with correct handling of zeros), an add-$k$ smoothed character bigram model with its held-out perplexity, and a grid search that fits a single Gaussian to a bimodal mixture under forward and reverse KL, so you can watch mass-covering and mode-seeking happen.
