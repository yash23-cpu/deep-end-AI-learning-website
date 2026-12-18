## A random network as a dynamical system

Before any training, a deep network is a composition of random maps, and how it transforms its inputs decides whether it can be trained at all. Poole et al. (2016) and Schoenholz et al. (2017) analysed this with **mean-field theory**, the method statistical physicists use to replace many interacting variables with their average effect. At infinite width each pre-activation in layer $\ell$ is Gaussian, with a variance $q^\ell$ that evolves by a deterministic recursion:
$$q^{\ell+1} = \sigma_w^2\,E_z\big[\phi(\sqrt{q^\ell}z)^2\big] + \sigma_b^2,\qquad z\sim\mathcal N(0, 1),$$
where weights have variance $\sigma_w^2/\text{fan-in}$ and biases variance $\sigma_b^2$. Iterating this **variance map** converges to a fixed point $q^*$, usually within a few layers. For ReLU without biases, $E[\mathrm{relu}(\sqrt qz)^2] = q/2$, so $q$ is preserved exactly when $\sigma_w^2 = 2$: **He initialisation**. Any other choice multiplies the variance by $\sigma_w^2/2$ per layer, which compounds geometrically.

## Correlations, order and chaos

What matters more than one input's scale is how the network treats two inputs. Their correlation $c^\ell$ evolves by its own map, $c^{\ell+1} = \big(\sigma_w^2E[\phi(u_1)\phi(u_2)] + \sigma_b^2\big)/q^*$, with $(u_1, u_2)$ jointly Gaussian with variance $q^*$ and correlation $c^\ell$. $c = 1$ is always a fixed point, and its stability is set by the slope there, which the proof in this module shows is
$$\chi_1 = \sigma_w^2\,E\big[\phi'(\sqrt{q^*}z)^2\big].$$
If $\chi_1 < 1$, the **ordered phase**, nearby inputs are pulled together: all inputs converge to the same representation deep in the network, and the output forgets the input. If $\chi_1 > 1$, the **chaotic phase**, nearby inputs are pushed apart until they reach a fixed correlation $c^* < 1$: small changes in the input are amplified into unrelated outputs. The boundary $\chi_1 = 1$ is the **edge of chaos**. For tanh without biases it is at $\sigma_w^2 = 1$; adding bias variance moves it to larger $\sigma_w^2$.

The same number controls gradients. Backpropagation multiplies by the transposed Jacobian of each layer, whose mean squared singular value is $\chi_1$, so gradient norms grow or shrink like $\chi_1^\ell$. Expressivity going forward and trainability going backward are governed by one quantity.

:::example Depth scales
Near a stable fixed point, deviations decay like $e^{-\ell/\xi}$. For correlations, $\xi_c = -1/\ln\chi_1$, which diverges as $\chi_1\to1$. Schoenholz et al. trained networks of many depths across the $(\sigma_w^2, \sigma_b^2)$ plane and found that networks train only when their depth is at most a few multiples of $\xi_c$. The trainable region is a band around the edge of chaos that narrows as depth grows. This is the same **critical slowing down** that physicists see near a phase transition, where correlation lengths diverge.
:::

## Dynamical isometry

$\chi_1 = 1$ fixes the average squared singular value of the input–output Jacobian, not its spread. Pennington, Schoenholz and Ganguli (2017) used free probability, the theory of spectra of large random matrices, to compute the whole distribution. With Gaussian weights the spread grows with depth even at criticality, so some directions still explode and others vanish. With orthogonal weights and tanh at criticality, the singular values concentrate near 1, which they called **dynamical isometry**, and such networks trained orders of magnitude faster. ReLU networks cannot achieve it with any initialisation, because the derivative is either 0 or 1. Xiao et al. used the same theory to train vanilla convolutional networks with 10,000 layers and no residual connections or normalisation.

## Beyond infinite width

Residual connections and normalisation layers change the picture. A residual network with branches scaled down by depth stays close to the identity at initialisation, avoiding ordered collapse by construction, which is one way to see why ResNets and transformers can be so deep. Mean-field theory is exact at infinite width and fixed depth. At finite width, corrections grow with the ratio of depth to width. Roberts, Yaida and Hanin's book develops this as an effective theory, an expansion in depth over width borrowed from quantum field theory, and shows that representation learning appears only at that next order.

:::pitfall Initialisation is not just variance
Getting $\sigma_w^2$ right keeps the forward variance stable but does not guarantee that the network trains well. Correlation collapse, gradient spread, and the interaction with normalisation all matter. Modern recipes such as small or zero initialisation of residual branches (Fixup, ReZero, and scaled initialisations in transformers) are designed with these effects in mind.
:::

## The lab

You will compute Gaussian expectations by Gauss–Hermite quadrature, iterate the variance and correlation maps, verify that $\chi_1$ is the slope of the correlation map, find ordered and chaotic behaviour in tanh networks, confirm the mean-field predictions with a simulated random network of width 1000, locate the edge of chaos by bisection, and see ReLU signals survive 50 layers only at $\sigma_w^2 = 2$.
