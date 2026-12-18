## The principle of maximum entropy

Suppose all you know about a distribution is a few expectations: a die's average roll, a word's average frequency, a feature's average value. Infinitely many distributions match. Which should you use? E. T. Jaynes (1957) argued for the one with **maximum entropy**: it satisfies the constraints and assumes nothing else, because any lower-entropy choice encodes information you don't have.

**Derivation.** Maximise $H(p) = -\sum_xp(x)\log p(x)$ subject to $\sum_xp(x) = 1$ and $\sum_xp(x)f_j(x) = \mu_j$ for $j = 1, \ldots, m$. The Lagrangian is
$$\mathcal L = -\sum_xp(x)\log p(x) + \sum_j\lambda_j\Big(\sum_xp(x)f_j(x) - \mu_j\Big) + \nu\Big(\sum_xp(x) - 1\Big).$$
Setting $\partial\mathcal L/\partial p(x) = -\log p(x) - 1 + \sum_j\lambda_jf_j(x) + \nu = 0$ gives
$$p(x) = \frac{1}{Z(\lambda)}\exp\Big(\sum_j\lambda_jf_j(x)\Big),\qquad Z(\lambda) = \sum_x\exp\Big(\sum_j\lambda_jf_j(x)\Big).$$
The multipliers $\lambda$ are chosen so the constraints hold. That this stationary point is the global maximum follows from Gibbs' inequality: for any $q$ satisfying the same constraints, $H(p) - H(q) = D_{\mathrm{KL}}(q\,\|\,p)\ge0$, because $\mathbb E_q[\log p(X)] = \mathbb E_p[\log p(X)]$ when both match the same expectations of the $f_j$.

**Famous special cases.**

| Support | Constraints | Maximum-entropy distribution |
|---|---|---|
| $K$ values | none | uniform |
| $x\ge0$ | mean $\mu$ | exponential with rate $1/\mu$ |
| $x\in\mathbb R$ | mean and variance | Gaussian |
| $\{1, \ldots, 6\}$ | mean 4.5 | $p_k\propto e^{\lambda k}$, tilted towards 6 |

The Gaussian result is one reason Gaussians appear everywhere: assuming a Gaussian with the right mean and variance is the least committal assumption you can make given those two numbers.

:::example Jaynes's Brandeis dice
A die is rolled many times and the average is 4.5 instead of 3.5. What is your best guess for the face probabilities? Maximum entropy gives $p_k\propto e^{\lambda k}$, and solving $\sum_kkp_k = 4.5$ numerically gives $\lambda\approx0.371$ and
$$p\approx(0.054, 0.079, 0.114, 0.165, 0.240, 0.347).$$
Each face is about $e^{0.371}\approx1.45$ times as likely as the one below it. You solve this by bisection on $\lambda$ in the lab, because the mean of $p_\lambda$ is increasing in $\lambda$.
:::

## Exponential families

The distributions maximum entropy produces form an **exponential family**:
$$p_\theta(x) = h(x)\exp\big(\theta^\top T(x) - A(\theta)\big),$$
with **natural parameters** $\theta$, **sufficient statistics** $T(x)$ and **log-partition function** $A(\theta) = \log\sum_xh(x)e^{\theta^\top T(x)}$. The Bernoulli, categorical, Gaussian, Poisson, exponential, gamma and beta distributions are all members. Three facts make them the backbone of classical statistics and of generalised linear models:

1. **$A$ is convex**, and its derivatives are the moments: $\nabla A(\theta) = \mathbb E_\theta[T(X)]$ and $\nabla^2A(\theta) = \mathrm{Cov}_\theta[T(X)]$.
2. **Maximum likelihood is moment matching.** The log-likelihood of data is $\theta^\top\sum_iT(x_i) - nA(\theta) + \text{const}$, a concave function whose gradient vanishes exactly when $\mathbb E_\theta[T] = \frac1n\sum_iT(x_i)$. So the maximum-likelihood fit within an exponential family is the maximum-entropy distribution matching the empirical moments. The two principles agree.
3. **The softmax is an exponential family.** A $K$-way softmax over logits $z$ is a categorical distribution with natural parameters $z$ and log-partition $A(z) = \log\sum_ke^{z_k}$, the log-sum-exp. Its gradient is the softmax itself. Multinomial logistic regression is therefore also called the *maximum-entropy classifier*, and the output layer of every language model is an exponential family over the vocabulary.

:::check Why is the gradient of the cross-entropy loss with respect to the logits equal to softmax$(z) - y$?
The loss is $-z_y + A(z)$ for the true class $y$. The gradient of $-z_y$ is $-e_y$ (minus the one-hot vector), and the gradient of the log-partition $A$ is the mean of the sufficient statistic, which for a categorical is the probability vector softmax$(z)$. So the gradient is predicted minus observed, the same form as fact 2.
:::

## Contrastive learning and InfoNCE

How do you learn representations without labels? One answer: train an encoder so that matching pairs (two augmentations of the same image, an image and its caption, a context and the future) can be picked out from mismatched ones. The **InfoNCE** loss (van den Oord, Li and Vinyals, 2018) takes a batch of $N$ pairs $(x_i, y_i)$ and a critic $f(x, y)$ (often a scaled dot product of embeddings) and computes
$$\mathcal L = -\frac1N\sum_{i=1}^N\log\frac{e^{f(x_i, y_i)}}{\sum_{j=1}^Ne^{f(x_i, y_j)}}.$$
This is just softmax cross-entropy for an $N$-way classification: *which of these $N$ candidates is $x_i$'s partner?* CLIP trains on a symmetric version of exactly this loss with batches of 32,768 image–text pairs.

**The bound.** InfoNCE has an information-theoretic meaning:
$$I(X; Y)\ge\log N - \mathcal L.$$
Minimising the loss maximises a lower bound on the mutual information between the paired views. The optimal critic is the log density ratio $f^\ast(x, y) = \log\frac{p(y\mid x)}{p(y)}$ plus any function of $x$ alone.

:::pitfall The bound saturates at log N
Since $\mathcal L\ge0$, the bound can never exceed $\log N$. With a batch of 256 the bound certifies at most $\log256\approx5.5$ nats, however much information the views share. McAllester and Stratos (2020) proved that this is not just a weakness of InfoNCE: *any* distribution-free high-confidence lower bound on mutual information from $N$ samples is at most about $\log N$. This is one reason contrastive methods use huge batches, and a reason to be sceptical of papers that report large mutual-information estimates from small samples.
:::

:::check With $N = 64$ and a perfect critic on pairs whose true mutual information is 10 nats, what does the InfoNCE bound report?
At most $\log64\approx4.16$ nats. The bound is valid (it is below 10) but very loose.
:::

**Temperature.** In practice $f(x, y) = \cos(e_x, e_y)/\tau$. A small temperature $\tau$ sharpens the softmax and makes the loss focus on the hardest negatives; too small, and training becomes unstable. CLIP learns $\tau$ as a parameter.

## In the lab

You will solve the Brandeis dice problem by bisection and verify that no other distribution with the same mean has higher entropy, then implement a numerically stable InfoNCE loss and its mutual-information bound, check it against the known mutual information of correlated Gaussians, and watch it saturate at $\log N$.
