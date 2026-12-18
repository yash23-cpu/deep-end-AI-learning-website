## Why information theory sits under machine learning

In 1948 Claude Shannon asked how much a message can be compressed and how fast it can be sent through a noisy wire. His answers created a quantity, **entropy**, that turned out to be the native currency of machine learning. The loss that trains every language model is a cross-entropy. Decision trees split on information gain. Variational autoencoders, diffusion models and reinforcement learning from human feedback all carry a KL divergence term. Contrastive learning maximises a bound on mutual information. Perplexity, bits per byte and compression ratios are how language models are compared. This course gives you the definitions, the theorems behind them, and the practical habits (log bases, estimation bias, numerical stability) needed to use them correctly.

## Surprise and entropy

Suppose an event of probability $p$ happens. How surprised should you be? We want a measure $s(p)$ that is non-negative, decreasing in $p$ (rare events are more surprising), zero for certain events, and **additive for independent events**: $s(pq) = s(p) + s(q)$. Up to the choice of unit, the only continuous function with these properties is
$$s(p) = -\log p.$$
With $\log_2$ the unit is the **bit**; with the natural log it is the **nat** ($1\text{ nat} = 1/\ln2\approx1.443$ bits). The **entropy** of a discrete random variable $X$ with distribution $p$ is its expected surprise:
$$H(X) = -\sum_xp(x)\log p(x) = \mathbb E[-\log p(X)],$$
with the convention $0\log0 = 0$ (justified by $\lim_{p\to0}p\log p = 0$).

**Properties.** For $X$ taking $K$ values:

1. $H(X)\ge0$, with equality if and only if $X$ is deterministic.
2. $H(X)\le\log K$, with equality if and only if $X$ is uniform. (A proof via Jensen's inequality is one of this module's exercises; module 3 gives a second proof via KL.)
3. $H$ is concave in $p$: mixing distributions increases uncertainty.

The binary entropy function $h(p) = -p\log_2p - (1-p)\log_2(1-p)$ is the entropy of a coin with bias $p$. It is 1 bit at $p = \frac12$ and falls to 0 at either end. Memorise a few values: $h(0.1)\approx0.469$, $h(0.11)\approx0.500$, $h(0.25)\approx0.811$.

:::example Entropy of English, and of a tokeniser's output
If the 26 letters and the space were uniform, English would carry $\log_227\approx4.75$ bits per character. Letter frequencies alone bring that down to about 4.1. Shannon's 1951 guessing experiments, where people predicted the next letter of a text, suggested about **1 bit per character** once long context is used. Modern language models measure the same thing: a model achieving a loss of $L$ nats per token, with an average of $c$ characters per token, compresses text to $L/(c\ln2)$ bits per character. That's the sense in which a better language model *is* a better compressor, and why some papers report results in bits per byte.
:::

## Joint and conditional entropy

For a pair $(X, Y)$ with joint distribution $p(x, y)$, the **joint entropy** is $H(X, Y) = -\sum_{x,y}p(x, y)\log p(x, y)$. The **conditional entropy** is the average remaining uncertainty in $Y$ once $X$ is known:
$$H(Y\mid X) = \sum_xp(x)H(Y\mid X = x) = -\sum_{x,y}p(x, y)\log p(y\mid x).$$
Taking expectations of $\log p(x, y) = \log p(x) + \log p(y\mid x)$ gives the **chain rule**
$$H(X, Y) = H(X) + H(Y\mid X),$$
and more generally $H(X_1, \ldots, X_n) = \sum_iH(X_i\mid X_1, \ldots, X_{i-1})$. That is precisely how an autoregressive language model factorises the uncertainty of a sequence: one conditional distribution per token.

**Conditioning reduces entropy on average:** $H(Y\mid X)\le H(Y)$, with equality if and only if $X$ and $Y$ are independent. Note *on average*. For a particular value $x$, $H(Y\mid X = x)$ can exceed $H(Y)$: learning a surprising fact can make you less certain.

## Mutual information

The **mutual information** is the reduction in uncertainty about one variable from observing the other:
$$I(X; Y) = H(Y) - H(Y\mid X) = H(X) - H(X\mid Y) = H(X) + H(Y) - H(X, Y).$$
It is symmetric, non-negative, and zero if and only if $X$ and $Y$ are independent. Equivalently,
$$I(X; Y) = \sum_{x,y}p(x, y)\log\frac{p(x, y)}{p(x)p(y)},$$
the KL divergence (module 3) between the joint distribution and the product of its marginals: a measure of how far the pair is from independence. Unlike correlation, it detects *any* dependence. If $X$ is uniform on $\{-1, 0, 1\}$ and $Y = X^2$, the correlation is zero but $I(X; Y) = H(Y) = h(1/3)\approx0.918$ bits.

:::example A noisy copy
Let $X$ be a fair bit and let $Y$ equal $X$ with probability $0.9$ and $1 - X$ otherwise. Then $Y$ is also a fair bit, so $H(Y) = 1$. Given $X$, $Y$ is a coin with bias $0.1$, so $H(Y\mid X) = h(0.1)\approx0.469$. Therefore $I(X; Y)\approx1 - 0.469 = 0.531$ bits. Ten percent noise destroys almost half the information, which is why error-correcting codes (module 4) are so valuable.
:::

:::check In a decision tree, a split on feature $A$ has information gain $H(Y) - H(Y\mid A)$. What is this in the language of this module?
It is exactly the mutual information $I(Y; A)$ between the label and the feature, estimated on the training data at that node. ID3 and C4.5 choose the split with the largest estimated mutual information (C4.5 normalises it, because features with many values get inflated gains, for the reason in the next section).
:::

## Estimating information from data

In practice you rarely know $p$. The **plug-in estimator** replaces it with empirical frequencies. It is biased: the empirical distribution of $N$ samples looks less uniform than the truth (some values are missed or over-represented by chance), so plug-in entropy is biased **downwards** and plug-in mutual information **upwards**. For two independent variables with $K$ and $L$ values, the plug-in mutual information has expected value about
$$\frac{(K - 1)(L - 1)}{2N\ln2}\text{ bits}$$
instead of zero. With $K = L = 10$ and $N = 50$, that is about 1.2 bits of entirely spurious information. You will reproduce this in the lab.

:::pitfall Spurious information in small samples
High-cardinality features look informative on small datasets. This is why decision trees overfit on ID-like features, why naive mutual-information feature selection needs a permutation test (shuffle one variable to estimate the bias), and why estimating mutual information between neural network activations, which are continuous and high-dimensional, is far harder than papers sometimes make it look. Bias corrections (Miller–Madow), permutation baselines, and variational bounds (module 5) are the standard tools.
:::

:::check Is $H(X\mid Y) = H(Y\mid X)$ in general?
No. $H(X\mid Y) - H(Y\mid X) = H(X) - H(Y)$ by the chain rule applied both ways, so they are equal only when $H(X) = H(Y)$. If $Y = f(X)$ for a non-injective $f$, then $H(Y\mid X) = 0$ but $H(X\mid Y) > 0$.
:::

## In the lab

You will implement entropy, conditional entropy and mutual information from a joint probability table, check them against the worked example in Cover and Thomas (section 2.2), verify the identities above on random tables, and measure the plug-in estimator's bias on small and large samples.
