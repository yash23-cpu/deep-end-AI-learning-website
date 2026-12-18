## Losses are likelihoods

The loss functions of deep learning are negative log-likelihoods (Prince, chapter 5). Choose a distribution for the target given the network's output, and minimise $-\sum_i\log p(y_i\mid f_\theta(x_i))$:

- a Gaussian with predicted mean gives **mean squared error**;
- a Bernoulli with predicted probability $\sigma(f)$ gives **binary cross-entropy**;
- a categorical with probabilities $\operatorname{softmax}(f)$ gives **cross-entropy**, the loss of every classifier and every language model.

This recipe tells you what to do for new kinds of target too: counts (Poisson), heavy-tailed values (Laplace, Student's $t$) or uncertainty estimates (predict both mean and variance).

## Stochastic gradient descent

The full gradient sums over the whole dataset, which is wasteful: early in training, a few hundred examples point in nearly the same direction as a million. **Minibatch SGD** estimates the gradient from a random batch of $B$ examples,
$$\theta\leftarrow\theta - \eta\,\frac1B\sum_{i\in\text{batch}}\nabla_\theta\ell_i(\theta).$$
The estimate is unbiased, and its variance falls like $1/B$. Noise isn't purely a cost: it helps escape saddle points and sharp regions, and it is part of why SGD-trained networks generalise.

## Momentum

On an ill-conditioned problem, gradient descent zig-zags across a narrow valley while crawling along it (DE 202). **Heavy-ball momentum** keeps a running velocity,
$$v\leftarrow\beta v + \nabla L(\theta),\qquad\theta\leftarrow\theta - \eta v,$$
which averages out the oscillating components and accelerates along consistent directions, by up to $1/(1 - \beta)$, a factor of 10 for $\beta = 0.9$. On a quadratic with condition number $\kappa$, well-tuned momentum needs about $\sqrt\kappa$ iterations per digit of accuracy, against $\kappa$ for plain gradient descent. Goh's Distill article makes this visible.

## Adaptive methods: RMSProp and Adam

Different parameters see gradients of very different scales: embedding rows for rare tokens are updated rarely, and layer norms and biases have different curvature from large matrices. **Adam** (Kingma and Ba, 2015) keeps exponential moving averages of the gradient and its elementwise square,
$$m_t = \beta_1m_{t-1} + (1 - \beta_1)g_t,\qquad v_t = \beta_2v_{t-1} + (1 - \beta_2)g_t^2,$$
corrects their bias toward the zero initialisation, $\hat m_t = m_t/(1 - \beta_1^t)$ and $\hat v_t = v_t/(1 - \beta_2^t)$, and steps
$$\theta\leftarrow\theta - \eta\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}.$$
Each coordinate's step is roughly $\eta$ times a signal-to-noise ratio, so it is invariant to rescaling the gradient. That makes $\eta$ much easier to tune, and Adam (in its AdamW form, module 5) trains nearly every transformer. Defaults $\beta_1 = 0.9$ and $\beta_2 = 0.999$ are standard; large language models often use $\beta_2 = 0.95$ for stability.

:::check With bias correction, how large is Adam's very first step on a coordinate, and why?
At $t = 1$, $\hat m_1 = g_1$ and $\hat v_1 = g_1^2$, so the step is $\eta\,g_1/|g_1|$: exactly $\eta$ in magnitude (ignoring $\epsilon$), whatever the gradient's scale. Without bias correction, $\hat v$ would be $0.001g_1^2$ and the first step about 3 times larger than $\eta$, in every coordinate at once.
:::

## Learning-rate schedules

The learning rate is the most important hyperparameter. Modern recipes combine two ideas:

- **Warmup**: increase $\eta$ linearly from near zero over the first few hundred or thousand steps. Early on, the curvature is high and Adam's statistics are unreliable, and large steps diverge. Goyal et al. (2017) needed warmup to train ImageNet with batches of 8,192.
- **Decay**: lower $\eta$ over training, so that the iterates settle into a minimum instead of bouncing around it. **Cosine decay** to zero or near zero is the common default; "warmup–stable–decay" schedules, which hold the rate constant and decay sharply at the end, are popular for large models because training can be extended without restarting.

:::pitfall The recipe for debugging training
When a network won't train, don't change five things at once. Karpathy's recipe: first overfit a single batch to near-zero loss (if you can't, there's a bug); check the initial loss against its theoretical value ($\ln K$ for $K$ balanced classes); visualise the exact data entering the network; then scale up. Most "optimisation problems" are bugs in data handling or loss computation.
:::

## Batch size and the linear scaling rule

Doubling the batch halves the noise; to keep the per-example progress similar, Goyal et al. scale the learning rate proportionally to $B$ (the **linear scaling rule**), with warmup. This works up to a **critical batch size**, beyond which bigger batches give diminishing returns in the number of steps. Module 7 shows how to estimate it from the gradient noise itself.

## What makes this work at all

The loss surface of a deep network is non-convex, with countless saddle points and many minima. Yet in practice, for sufficiently large networks, gradient methods reliably find minima with low training loss, and different minima generalise similarly. Part of the explanation is overparameterisation: wide networks have so many directions that poor local minima are rare (in the infinite-width limit, training becomes convex in function space, the neural tangent kernel regime of DE 303). But the full story is open.

:::example Experiments worth running after the lab
Once your spiral classifier trains, change one thing at a time and watch the loss curve. Replace full-batch gradients with batches of 16: the curve becomes noisy, and you will need a smaller peak learning rate. Replace Adam with plain gradient descent at the same learning rate, then with momentum, and compare how many steps each needs. Remove the warmup and raise the peak rate until training diverges. Ten minutes of this teaches more about optimisers than any table of defaults.
:::

## In the lab

You will implement momentum and Adam steps, warmup with cosine decay, He initialisation and full backpropagation through a ReLU network with softmax cross-entropy, checked against finite differences. Then you'll put them together and train a two-hidden-layer network on three interleaved spirals to over 97% accuracy.
