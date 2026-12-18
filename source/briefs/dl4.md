## Why depth was hard

Until the mid-2000s, fully connected networks with more than a few hidden layers were notoriously hard to train, and until 2015 about twenty layers was the practical limit even for convolutional networks. The reason is **signal propagation**: a deep network multiplies many Jacobians together, and products of many random matrices tend to shrink or grow exponentially. If forward activations vanish, the output ignores the input; if backward gradients vanish, the early layers never learn; if either explodes, training diverges. Three ideas fixed this: careful **initialisation**, **normalisation** layers and **residual connections**. Every modern architecture uses all three.

## Initialisation

Consider a layer $z = Wx$ with $n$ inputs, weights independent with mean 0 and variance $\sigma^2$, and inputs with second moment $q$. Then $\operatorname{Var}(z_i) = n\sigma^2q$ (the proof exercise). To keep the scale constant from layer to layer:

- **Xavier/Glorot** initialisation (Glorot and Bengio, 2010) sets $\sigma^2 = 1/n$ (or $2/(n_{\text{in}} + n_{\text{out}})$ to balance forward and backward passes). It suits tanh, which is approximately linear near zero.
- **He/Kaiming** initialisation (He et al., 2015) sets $\sigma^2 = 2/n$. A ReLU zeroes half of a symmetric input, halving the second moment, and the factor 2 compensates.

With Xavier on a ReLU network the signal halves at every layer: after 30 layers it has shrunk by $2^{-30}\approx10^{-9}$. With weights that are simply "small", say standard deviation 0.01, tanh activations vanish even faster. The lab measures all of this.

:::check Biases are usually initialised to zero, but weights must not be. Why?
If all weights in a layer start equal, every unit computes the same function and receives the same gradient, so they stay identical forever. Random weights break the symmetry. Biases don't need to, because the weights already have.
:::

Initialisation keeps the *variance* right, but in a deep plain network the signal can still degrade in subtler ways. **Dynamical isometry** asks for all singular values of the input–output Jacobian to be near 1, not just their average, and orthogonal initialisation achieves it for linear and tanh networks (Saxe et al., 2014; Pennington et al., 2017).

## Batch normalisation

Ioffe and Szegedy (2015) normalised each feature over the minibatch, then let the network rescale it:
$$\hat x = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}},\qquad y = \gamma\hat x + \beta.$$
Batch normalisation (BN) made training far less sensitive to initialisation and learning rate, and it was the key ingredient in training very deep ResNets. The original motivation, reducing "internal covariate shift", has not held up; later work suggests that BN smooths the loss landscape (Santurkar et al., 2018) and that it lets the effective learning rate adapt automatically.

BN has costs. Each example's output depends on the rest of its batch, which breaks down for small batches, makes training and inference behave differently (inference uses running averages), and is awkward for sequences. Its backward pass is also more subtle than it looks: $\mu_B$ and $\sigma_B$ depend on every input, so
$$\frac{\partial L}{\partial x_i} = \frac1{N\sqrt{\sigma_B^2 + \epsilon}}\Big(N\,\hat g_i - \sum_j\hat g_j - \hat x_i\sum_j\hat g_j\hat x_j\Big),\qquad\hat g = \gamma\odot\frac{\partial L}{\partial y}.$$
The two subtracted terms project out the directions that a shift or rescaling of the batch would change, which is why the input gradient sums to zero over the batch.

## Layer normalisation

**Layer normalisation** (Ba, Kiros and Hinton, 2016) normalises each example over its own features instead. It behaves identically at training and inference, doesn't care about batch size, and is the standard in transformers. **RMSNorm** (Zhang and Sennrich, 2019) drops the mean subtraction and is used in most recent large language models, including the Llama family.

:::pitfall Where the norm goes matters
The original transformer applied layer norm *after* each residual addition ("Post-LN"). That configuration needs careful warmup and becomes unstable in deep stacks. Almost all current models normalise the input to each block, inside the residual branch ("Pre-LN"): $x + \operatorname{Attn}(\operatorname{LN}(x))$. Xiong et al. (2020) showed why: in Post-LN, gradients near the output are large at initialisation.
:::

## Residual connections

He et al. (2016) changed each block from $h\mapsto F(h)$ to
$$h\mapsto h + F(h).$$
The block now only has to learn a correction to the identity. Gradients flow through the identity path unchanged, since $\partial(h + F(h))/\partial h = I + \partial F/\partial h$, so even a thousand-layer network has a short gradient path from the loss to the first layer. ResNets won ImageNet 2015 with 152 layers. Every transformer is a residual network: the **residual stream** that interpretability research studies (DE 505) is exactly this running sum.

To keep the sum from growing with depth, residual branches are scaled down at initialisation, for example by $1/\sqrt{\text{depth}}$, or by initialising each block's last layer to zero so that the network starts as the identity.

:::example Shattered gradients
Balduzzi et al. (2017) found a striking symptom of depth. Feed a one-dimensional input through a deep network and plot the gradient of the output with respect to the input. In a shallow network it varies smoothly, like brown noise. In a deep plain ReLU network it becomes almost uncorrelated between nearby inputs, like white noise, even with He initialisation: the gradient carries almost no useful information. In a residual network it stays smooth. The lab reproduces this at depth 100.
:::

## In the lab

You will measure activation scales through 30 layers under three initialisations, implement batch normalisation's forward and backward passes (checked against finite differences) and layer normalisation, and reproduce the shattered-gradients experiment: the correlation between gradients at neighbouring inputs must fall below 0.7 for a plain 100-layer network and stay above 0.9 for a residual one.
