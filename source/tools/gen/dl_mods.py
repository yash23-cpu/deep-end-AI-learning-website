import sys; sys.path.insert(0,'/tmp/gen')
from common import *
LABDIR[0]='/tmp/dllab'
UDL="https://udlbook.github.io/udlbook/"
GBC="https://www.deeplearningbook.org/"
D2L="https://d2l.ai/"
mods=[]
mods.append(r'''{id:"dl1",title:"Neural networks: expressivity, depth and universal approximation",
brief:md`x`,
'''+reads(
rd(180,"Prince, Understanding Deep Learning, ch. 3–4 (shallow neural networks; deep neural networks)",UDL,True,"Free PDF. The clearest modern treatment of ReLU networks as piecewise-linear functions, with excellent figures."),
rd(150,"Goodfellow, Bengio and Courville, Deep Learning, ch. 6 (deep feedforward networks)",GBC,True),
rd(45,"Telgarsky, Benefits of depth in neural networks (2016)","https://arxiv.org/abs/1602.04485",True),
rd(45,"Cybenko, Approximation by Superpositions of a Sigmoidal Function (1989)","https://doi.org/10.1007/BF02551274",False),
rd(60,"Montúfar, Pascanu, Cho and Bengio, On the Number of Linear Regions of Deep Neural Networks (2014)","https://arxiv.org/abs/1402.1869",False))+r'''ex:[
{t:"num",q:md`How many parameters (weights and biases) does a fully connected network with layer sizes 784, 256, 128 and 10 have?`,a:235146,tol:0,why:md`$784\cdot256 + 256 + 256\cdot128 + 128 + 128\cdot10 + 10 = 235{,}146$.`},
{t:"num",q:md`A network with one input, one hidden layer of 10 ReLU units and one linear output computes a piecewise-linear function of its input. At most how many linear pieces can it have?`,a:11,tol:0,why:md`Each unit $\max(0, w_jx + b_j)$ contributes at most one breakpoint, at $x = -b_j/w_j$, and 10 breakpoints split the line into at most 11 pieces.`},
{t:"num",q:md`The tent map $T(x) = 2\min(x, 1 - x)$ on $[0, 1]$ has 2 linear pieces. How many does $T\circ T\circ T\circ T\circ T$ have?`,a:32,tol:0,why:md`Each composition doubles the number of pieces: $2^5 = 32$. As a ReLU network this needs 5 layers of 2 units, while a single hidden layer would need at least 31 units.`},
{t:"mc",q:md`What does the universal approximation theorem guarantee?`,o:["A network with one hidden layer and enough units can approximate any continuous function on a compact set to any accuracy","Gradient descent will find a good approximation","A fixed, modest number of hidden units suffices for any function","Deep networks generalise from finite data"],a:0,why:md`It is an existence result about representation only. It says nothing about how many units are needed (possibly exponentially many), about learning, or about generalisation.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Without nonlinear activations, a deep network computes a linear (affine) function","A ReLU network computes a continuous piecewise-linear function","Depth can produce exponentially more linear pieces than width for the same number of units","The universal approximation theorem guarantees that training will succeed","A regression network must end with a sigmoid output"],a:[0,1,2],why:md`A composition of affine maps is affine. Regression outputs are usually linear; a sigmoid would restrict them to $(0, 1)$.`},
{t:"proof",q:md`Using only ReLU units and affine maps, construct networks that compute exactly (a) $|x|$, (b) $\max(a, b)$, and (c) $\max(a, b, c, d)$. How does the depth of (c) generalise to $n$ inputs?`,sol:md`(a) $|x| = \operatorname{relu}(x) + \operatorname{relu}(-x)$: one hidden layer of two units, since $\operatorname{relu}(x) - \operatorname{relu}(-x) = x$ and $\operatorname{relu}(x) + \operatorname{relu}(-x) = |x|$.

(b) $\max(a, b) = a + \operatorname{relu}(b - a)$: if $b > a$ this is $b$, otherwise $a$. The pass-through of $a$ can itself be written $\operatorname{relu}(a) - \operatorname{relu}(-a)$, so a single hidden layer of three units suffices.

(c) $\max(a, b, c, d) = \max(\max(a, b), \max(c, d))$: two layers of (b), arranged as a binary tree.

For $n$ inputs the same tournament uses $\lceil\log_2n\rceil$ hidden layers and $O(n)$ units. Max-pooling layers in convolutional networks are exactly this function. ∎`}
],
'''+lab("Lab: what ReLU networks can represent",r'''Parameters are a list of \`(W, b)\` pairs with \`W\` of shape \`(fan_in, fan_out)\`, applied as \`h @ W + b\`.

1. \`relu(x)\` and \`mlp_forward(params, X)\`: ReLU after every layer except the last.
2. \`tent_params()\`: a one-hidden-layer network of width 2 computing the tent map $T(x) = 2x$ on $[0, \tfrac12]$ and $2 - 2x$ on $[\tfrac12, 1]$.
3. \`sawtooth_params(k)\`: a network with \`k\` hidden layers of width 2 computing $T$ composed with itself \`k\` times. Fold each layer's output map into the next layer's input map.
4. \`interp_params(f, n)\`: a one-hidden-layer network with \`n\` units that equals the piecewise-linear interpolant of \`f\` at the \`n + 1\` equally spaced knots of $[0, 1]$, a constructive universal approximation.
5. \`count_pieces(f, a, b, n=16385, tol=1e-6)\`: count the linear pieces of a piecewise-linear function by sampling it on a grid, detecting slope changes, and merging changes at adjacent grid cells into one breakpoint.''',"dl1_sol.py","dl1_test.py")+r'''},''')
mods.append(r'''{id:"dl2",title:"Backpropagation and automatic differentiation",
brief:md`x`,
'''+reads(
rd(120,"Prince, Understanding Deep Learning, ch. 7 (gradients and initialisation), sections 7.1–7.4",UDL,True),
rd(60,"Baydin, Pearlmutter, Radul and Siskind, Automatic Differentiation in Machine Learning: a Survey (2018), sections 1–3","https://arxiv.org/abs/1502.05767",True),
rd(150,"Karpathy, The spelled-out intro to neural networks and backpropagation: building micrograd (video)","https://www.youtube.com/watch?v=VMj-3S1tku0",True,"Two and a half hours of building a scalar autodiff engine live. Watch it with the lab open."),
rd(30,"Rumelhart, Hinton and Williams, Learning representations by back-propagating errors (1986)","https://doi.org/10.1038/323533a0",False),
rd(60,"Stanford CS231n, Backpropagation, intuitions and Derivatives, backpropagation, and vectorization","https://cs231n.github.io/optimization-2/",False))+r'''ex:[
{t:"num",q:md`Let $f = (xy + z)^2$ with $x = 2$, $y = 3$ and $z = -4$. What is $\partial f/\partial x$?`,a:12,tol:1e-9,why:md`$\partial f/\partial x = 2(xy + z)\cdot y = 2\cdot2\cdot3 = 12$. In the graph, the upstream gradient $2(xy + z) = 4$ is multiplied by the local gradient $y = 3$.`},
{t:"num",q:md`A scalar loss depends on $10^9$ parameters. How many reverse-mode (backward) passes do you need to compute the full gradient?`,a:1,tol:0,why:md`One. Reverse mode computes the gradient of one output with respect to all inputs at a small constant multiple of the cost of evaluating the function. Forward mode would need $10^9$ passes.`},
{t:"mc",q:md`When is forward-mode automatic differentiation preferable to reverse mode?`,o:["When the function has few inputs and many outputs","When the function has many inputs and one output","Whenever the function is nonlinear","When memory is unlimited"],a:0,why:md`Forward mode costs one pass per input, reverse mode one pass per output. Neural network training has one output (the loss) and many inputs (the parameters), so it uses reverse mode.`},
{t:"num",q:md`Logits $(2, 0, 0)$ go into softmax cross-entropy with true class 0. What is the gradient of the loss with respect to the first logit? (4 decimal places)`,a:-0.213014,tol:2e-4,why:md`The gradient is $p - y$. Here $p_0 = e^2/(e^2 + 2)\approx0.7870$, so $p_0 - 1\approx-0.2130$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Backpropagation is reverse-mode automatic differentiation applied to the loss","Reverse mode must store intermediate activations, so its memory grows with depth","Gradient checkpointing trades extra computation for less memory","Finite differences are accurate and cheap enough to train large networks","ReLU has no derivative at 0, and frameworks use a subgradient there"],a:[0,1,2,4],why:md`Finite differences need one or two function evaluations per parameter and lose about half the digits to cancellation. They are for checking gradients, not computing them.`},
{t:"proof",q:md`A linear layer computes $Y = XW + \mathbf 1b^\top$ for a batch $X\in\mathbb R^{n\times d}$, $W\in\mathbb R^{d\times m}$. Given $G = \partial L/\partial Y$ for a scalar loss $L$, prove that $\partial L/\partial X = GW^\top$, $\partial L/\partial W = X^\top G$ and $\partial L/\partial b = G^\top\mathbf 1$.`,sol:md`Write $Y_{ik} = \sum_jX_{ij}W_{jk} + b_k$. By the chain rule, $\frac{\partial L}{\partial\theta} = \sum_{i, k}G_{ik}\frac{\partial Y_{ik}}{\partial\theta}$.

For $X_{ij}$: $\partial Y_{ik}/\partial X_{ij} = W_{jk}$, and $Y_{i'k}$ for $i'\ne i$ does not depend on $X_{ij}$, so $\frac{\partial L}{\partial X_{ij}} = \sum_kG_{ik}W_{jk} = (GW^\top)_{ij}$.

For $W_{jk}$: $\partial Y_{ik}/\partial W_{jk} = X_{ij}$ for every $i$, so $\frac{\partial L}{\partial W_{jk}} = \sum_iX_{ij}G_{ik} = (X^\top G)_{jk}$.

For $b_k$: $\partial Y_{ik}/\partial b_k = 1$ for every $i$, so $\frac{\partial L}{\partial b_k} = \sum_iG_{ik}$.

A useful check: each gradient has the shape of the variable it belongs to, and there is only one way to multiply the available matrices to get that shape. ∎`}
],
'''+lab("Lab: a scalar autodiff engine and vectorised gradients",r'''1. Complete the \`Value\` class: \`__add__\`, \`__mul__\`, \`__pow__\` (constant exponent), \`tanh\`, \`exp\`, \`log\` and \`relu\`. Each creates a new \`Value\` whose \`_parents\` are its inputs and whose \`_back\` closure adds the local gradient times \`out.grad\` into each parent's \`grad\` (use \`+=\`: a node can be used many times). The other operators are written for you in terms of these.
2. \`backward()\`: build a topological order of the graph **without recursion** (a test builds a 5,000-node chain), set this node's gradient to 1, and call each node's \`_back\` in reverse topological order.
3. \`numerical_grad(f, x, h=1e-5)\`: central differences for every entry of an array \`x\`.
4. \`linear_backward(X, W, dY)\`: return \`(dX, dW, db)\`.
5. \`softmax_ce(logits, y)\`: mean cross-entropy and its gradient with respect to the logits.

Finally, the tests train a small network on XOR with your \`Value\` class.''',"dl2_sol.py","dl2_test.py",st="dl2_starter.py")+r'''},''')
mods.append(r'''{id:"dl3",title:"Training: losses, stochastic gradients and adaptive optimisers",
brief:md`x`,
'''+reads(
rd(180,"Prince, Understanding Deep Learning, ch. 5–6 (loss functions; fitting models)",UDL,True),
rd(120,"Goodfellow, Bengio and Courville, Deep Learning, ch. 8 (optimization for training deep models)",GBC,True),
rd(45,"Kingma and Ba, Adam: A Method for Stochastic Optimization (2015)","https://arxiv.org/abs/1412.6980",True),
rd(30,"Goh, Why Momentum Really Works (Distill, 2017)","https://distill.pub/2017/momentum/",True),
rd(45,"Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (2017)","https://arxiv.org/abs/1706.02677",False),
rd(60,"Karpathy, A Recipe for Training Neural Networks (2019)","https://karpathy.github.io/2019/04/25/recipe/",False))+r'''ex:[
{t:"num",q:md`Adam with learning rate 0.001 takes its first step on a coordinate whose gradient is 50. How large is the step?`,a:0.001,tol:1e-6,why:md`After bias correction, $\hat m_1 = g$ and $\hat v_1 = g^2$, so the step is $\eta\,g/|g| = \eta$, whatever the gradient's scale.`},
{t:"num",q:md`Heavy-ball momentum with $\beta = 0.9$ sees the same gradient at every step. Once the velocity settles, by what factor is the step larger than plain gradient descent's?`,a:10,tol:1e-9,why:md`The velocity converges to $g/(1 - \beta) = 10g$.`},
{t:"num",q:md`Increasing the minibatch size from 32 to 512 shrinks the standard deviation of the gradient estimate by what factor?`,a:4,tol:1e-9,why:md`The variance scales as $1/B$, so the standard deviation scales as $1/\sqrt B$: $\sqrt{512/32} = 4$.`},
{t:"mc",q:md`Why do transformer training recipes warm the learning rate up from near zero over the first few thousand steps?`,o:["Early in training the curvature is high and Adam's second-moment estimates are unreliable, so large steps can diverge","Warmup reduces the total number of steps needed","Warmup removes the need for weight decay","Small learning rates generalise better, so the final rate should be small"],a:0,why:md`Warmup keeps the first updates small while the optimiser's statistics settle and the network leaves the sharp initial region. Liu et al. (2020, RAdam) traced much of the need to the variance of Adam's adaptive rate early on.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`Softmax followed by cross-entropy has gradient $p - y$ with respect to the logits`,"Mean squared error is the maximum-likelihood loss under Gaussian noise","Adam's bias correction matters most in the first steps of training","Doubling the batch size always halves the number of steps needed","On a quadratic with condition number κ, momentum improves gradient descent's iteration count from about κ to about √κ"],a:[0,1,2,4],why:md`Below the critical batch size (module 7), doubling the batch roughly halves the steps; above it, returns diminish sharply.`},
{t:"proof",q:md`Adam's first moment is $m_0 = 0$, $m_t = \beta_1m_{t-1} + (1 - \beta_1)g_t$. Suppose $\mathbb E[g_t] = \mu$ for all $t$. Prove that $\mathbb E[m_t] = (1 - \beta_1^t)\mu$, which justifies the bias correction $\hat m_t = m_t/(1 - \beta_1^t)$.`,sol:md`Unrolling the recursion from $m_0 = 0$,
$$m_t = (1 - \beta_1)\sum_{i=1}^t\beta_1^{t-i}g_i.$$
By linearity of expectation,
$$\mathbb E[m_t] = (1 - \beta_1)\mu\sum_{i=1}^t\beta_1^{t-i} = (1 - \beta_1)\mu\cdot\frac{1 - \beta_1^t}{1 - \beta_1} = (1 - \beta_1^t)\mu.$$
So $m_t$ underestimates $\mu$ by the factor $1 - \beta_1^t$, which is $0.1$ at $t = 1$ with $\beta_1 = 0.9$, and dividing by it gives an unbiased estimate. The same argument applies to $v_t$ with $\beta_2 = 0.999$, where the bias persists for thousands of steps: without correction, $\hat v$ would be tiny early on and the first steps enormous. ∎`}
],
'''+lab("Lab: momentum, Adam, schedules and a network trained from scratch",r'''1. \`momentum_step(x, g, v, lr, beta)\`: heavy-ball momentum, $v\leftarrow\beta v + g$, $x\leftarrow x - \eta v$. Return \`(x, v)\`.
2. \`adam_step(x, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8)\`: one Adam step at step number \`t\` (starting at 1), with bias correction. Return \`(x, m, v)\` with the uncorrected moments.
3. \`lr_schedule(step, total, peak, warmup)\`: linear warmup to \`peak\` at step \`warmup - 1\` (step 0 gives \`peak / warmup\`), then cosine decay to zero at \`total\`.
4. \`init_mlp(sizes, seed)\`: He-initialised weights, zero biases.
5. \`mlp_loss_grad(params, X, y)\`: a ReLU network with softmax cross-entropy. Return the loss and a list of \`(dW, db)\`, by hand-written backpropagation.
6. \`train(X, y, sizes, steps, peak_lr, warmup, seed)\`: full-batch training with Adam and your schedule. Return \`(params, losses)\`.

The final test trains your network on three interleaved spirals and requires over 97% accuracy.''',"dl3_sol.py","dl3_test.py")+r'''},''')
mods.append(r'''{id:"dl4",title:"Making depth trainable: initialisation, normalisation and residual connections",
brief:md`x`,
'''+reads(
rd(150,"Prince, Understanding Deep Learning, sections 7.5–7.6 and ch. 11 (initialisation; residual networks)",UDL,True),
rd(45,"Glorot and Bengio, Understanding the difficulty of training deep feedforward neural networks (2010)","https://proceedings.mlr.press/v9/glorot10a.html",True),
rd(45,"He, Zhang, Ren and Sun, Deep Residual Learning for Image Recognition (2016)","https://arxiv.org/abs/1512.03385",True),
rd(45,"Ioffe and Szegedy, Batch Normalization (2015)","https://arxiv.org/abs/1502.03167",True),
rd(30,"Ba, Kiros and Hinton, Layer Normalization (2016)","https://arxiv.org/abs/1607.06450",False),
rd(45,"Balduzzi et al., The Shattered Gradients Problem: If resnets are the answer, then what is the question? (2017)","https://arxiv.org/abs/1702.08591",False),
rd(30,"He, Zhang, Ren and Sun, Delving Deep into Rectifiers (2015), section 2.2","https://arxiv.org/abs/1502.01852",False))+r'''ex:[
{t:"num",q:md`What standard deviation does He initialisation give the weights of a ReLU layer with fan-in 512?`,a:0.0625,tol:1e-9,why:md`$\sqrt{2/512} = 1/16$.`},
{t:"num",q:md`A ReLU network is initialised with Xavier variance $1/n$ instead of He's $2/n$. By what factor has the second moment of the activations shrunk after 10 layers? (4 significant figures)`,a:0.0009765625,tol:1e-6,why:md`Each layer halves it: $2^{-10}\approx0.000977$. After 50 layers the factor is about $10^{-15}$.`},
{t:"mc",q:md`What does a batch-normalisation layer use at test time?`,o:["Running averages of the mean and variance accumulated during training","The mean and variance of the test batch","No normalisation","The statistics of the first training batch"],a:0,why:md`Using test-batch statistics would make a prediction depend on the other test examples. The mismatch between training-time batch statistics and test-time running averages is a common source of bugs.`},
{t:"num",q:md`Layer normalisation without a learned scale or shift, and with $\epsilon = 0$, is applied to the vector $(1, 2, 3, 4)$. What is the first output? (4 decimal places)`,a:-1.341641,tol:2e-4,why:md`Mean 2.5, variance 1.25, so $(1 - 2.5)/\sqrt{1.25}\approx-1.3416$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["During training, batch normalisation makes each example's output depend on the other examples in its batch","Transformers use layer normalisation partly because it doesn't depend on batch statistics","A residual connection gives the gradient an identity path through every block","With residual connections, initialisation no longer matters","Pre-LN transformers normalise the input of each attention and MLP block, inside the residual branch"],a:[0,1,2,4],why:md`Initialisation still matters: residual branches are typically scaled down at initialisation (for example by $1/\sqrt{\text{depth}}$ or zero-initialised final layers) so that the sum doesn't grow with depth.`},
{t:"proof",q:md`A layer computes $z_i = \sum_{j=1}^nW_{ij}x_j$, where the $W_{ij}$ are independent with mean 0 and variance $\sigma^2$, independent of the $x_j$, and $\mathbb E[x_j^2] = q$ for every $j$. (a) Prove that $\operatorname{Var}(z_i) = n\sigma^2q$. (b) If $z$ is symmetric about 0 and $x' = \operatorname{relu}(z)$, prove that $\mathbb E[x'^2] = \tfrac12\operatorname{Var}(z)$, and conclude that $\sigma^2 = 2/n$ preserves $q$ from layer to layer.`,sol:md`(a) $\mathbb E[z_i] = \sum_j\mathbb E[W_{ij}]\mathbb E[x_j] = 0$. The terms $W_{ij}x_j$ are uncorrelated across $j$, because for $j\ne k$, $\mathbb E[W_{ij}x_jW_{ik}x_k] = \mathbb E[W_{ij}]\mathbb E[W_{ik}]\mathbb E[x_jx_k] = 0$. So
$$\operatorname{Var}(z_i) = \sum_j\mathbb E[W_{ij}^2]\mathbb E[x_j^2] = n\sigma^2q.$$

(b) $\mathbb E[\operatorname{relu}(z)^2] = \mathbb E[z^2\mathbf 1_{z > 0}]$. By symmetry, $\mathbb E[z^2\mathbf 1_{z > 0}] = \mathbb E[z^2\mathbf 1_{z < 0}]$, and the two sum to $\mathbb E[z^2] = \operatorname{Var}(z)$, so each is $\tfrac12\operatorname{Var}(z)$.

Combining, the next layer's second moment is $q' = \tfrac12n\sigma^2q$, which equals $q$ exactly when $\sigma^2 = 2/n$: He initialisation. With $\sigma^2 = 1/n$ (Xavier), $q$ halves every layer. ∎`}
],
'''+lab("Lab: signal propagation, batch and layer normalisation, and shattered gradients",r'''1. \`activation_stds(depth, width, init, act, seed, n=500)\`: push \`n\` standard normal inputs through \`depth\` square layers without biases, with weights of standard deviation 0.01 (\`"naive"\`), $\sqrt{1/\text{width}}$ (\`"xavier"\`) or $\sqrt{2/\text{width}}$ (\`"he"\`) and activation \`"tanh"\` or \`"relu"\`. Return the standard deviation of the activations after each layer.
2. \`batchnorm_forward(x, gamma, beta, eps=1e-5)\` returning \`(out, cache)\`, and \`batchnorm_backward(dout, cache)\` returning \`(dx, dgamma, dbeta)\`. Derive \`dx\` on paper first; it must pass a finite-difference check.
3. \`layernorm_forward(x, gamma, beta, eps=1e-5)\`: normalise each row.
4. \`input_gradients(depth, residual, seed, width=64, n=128)\`: build the network of the briefing's shattered-gradients section on 128 inputs evenly spaced on $[-2, 2]$: input layer $\mathcal N(0, 1)$ weights and biases; \`depth\` hidden layers with He weights and biases $\mathcal N(0, 0.3^2)$; output weights $\mathcal N(0, 1/\text{width})$. A plain layer computes $h\leftarrow\operatorname{relu}(hW + b)$; a residual layer computes $h\leftarrow h + \frac1{\sqrt{\text{depth}}}(\operatorname{relu}(h)W + b)$. Return $d\,\text{output}/dx$ at each input, by backpropagation.
5. \`neighbour_correlation(g)\`: the correlation between \`g[:-1]\` and \`g[1:]\`.''',"dl4_sol.py","dl4_test.py")+r'''},''')
mods.append(r'''{id:"dl5",title:"Regularisation and generalisation in deep networks",
brief:md`x`,
'''+reads(
rd(150,"Prince, Understanding Deep Learning, ch. 8–9 (measuring performance; regularisation)",UDL,True),
rd(150,"Goodfellow, Bengio and Courville, Deep Learning, ch. 7 (regularization for deep learning)",GBC,True),
rd(45,"Loshchilov and Hutter, Decoupled Weight Decay Regularization (2019)","https://arxiv.org/abs/1711.05101",True),
rd(45,"Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov, Dropout: A Simple Way to Prevent Neural Networks from Overfitting (2014)","https://jmlr.org/papers/v15/srivastava14a.html",True),
rd(30,"Müller, Kornblith and Hinton, When Does Label Smoothing Help? (2019)","https://arxiv.org/abs/1906.02629",False),
rd(30,"Zhang, Cisse, Dauphin and Lopez-Paz, mixup: Beyond Empirical Risk Minimization (2018)","https://arxiv.org/abs/1710.09412",False),
rd(45,"Keskar et al., On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima (2017)","https://arxiv.org/abs/1609.04836",False))+r'''ex:[
{t:"num",q:md`With inverted dropout at drop probability $p = 0.5$, by what factor are the surviving activations multiplied during training?`,a:2,tol:1e-9,why:md`$1/(1 - p) = 2$, so the expected activation equals the undropped one and nothing changes at test time.`},
{t:"num",q:md`With label smoothing $\varepsilon = 0.1$ and 10 classes, what is the target probability for the true class?`,a:0.91,tol:1e-9,why:md`$1 - \varepsilon + \varepsilon/K = 0.9 + 0.01$. Every other class gets $0.01$.`},
{t:"num",q:md`AdamW with learning rate $10^{-3}$ and weight decay $0.1$ runs 1,000 steps on a weight whose loss gradient is always zero. By what factor does the weight shrink? (4 decimal places)`,a:0.904833,tol:2e-4,why:md`Each step multiplies by $1 - \eta\lambda = 0.9999$, and $0.9999^{1000}\approx0.9048\approx e^{-0.1}$.`},
{t:"mc",q:md`Why does AdamW decouple weight decay from the gradient instead of adding $\lambda w$ to it?`,o:[md`In Adam, an added $\lambda w$ is divided by $\sqrt{\hat v}$, so weights with large gradient histories are barely decayed; decoupling decays all weights at the same rate`,"Decoupling makes Adam converge faster on convex problems","Adding the L2 gradient makes Adam unstable","Decoupled decay removes the need for a learning-rate schedule"],a:0,why:md`For SGD the two are equivalent (up to rescaling $\lambda$); for adaptive methods they are not, and decoupled decay generalises better (Loshchilov and Hutter, 2019). The lab shows the difference directly.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Dropout can be viewed as training an ensemble of subnetworks that share weights","For least squares, gradient descent from zero with early stopping behaves much like ridge regression","Data augmentation builds invariances into a model through the data","Weight decay has no effect at all on networks with batch normalisation","Label smoothing makes the optimal logits finite"],a:[0,1,2,4],why:md`With batch normalisation, scaling the preceding weights doesn't change the output, but weight decay still shrinks them, which raises the effective learning rate. Its effect is real, just different from classical regularisation.`},
{t:"proof",q:md`Apply inverted dropout to the inputs of linear regression: the prediction is $\sum_jx_jw_j\delta_j/q$ with independent $\delta_j\sim\text{Bernoulli}(q)$, $q = 1 - p$. Prove that the expected squared error over the dropout noise is $(y - x^\top w)^2 + \frac{p}{1 - p}\sum_jx_j^2w_j^2$, so that dropout acts as a data-dependent ridge penalty.`,sol:md`Let $\hat y = \sum_jx_jw_j\delta_j/q$. Since $\mathbb E[\delta_j] = q$, $\mathbb E[\hat y] = x^\top w$. By independence,
$$\operatorname{Var}(\hat y) = \sum_j\frac{x_j^2w_j^2}{q^2}\operatorname{Var}(\delta_j) = \sum_j\frac{x_j^2w_j^2}{q^2}q(1 - q) = \frac{1 - q}q\sum_jx_j^2w_j^2.$$
Using $\mathbb E[(y - \hat y)^2] = (y - \mathbb E\hat y)^2 + \operatorname{Var}(\hat y)$ and $(1 - q)/q = p/(1 - p)$,
$$\mathbb E[(y - \hat y)^2] = (y - x^\top w)^2 + \frac p{1 - p}\sum_jx_j^2w_j^2.$$
Summing over examples, the penalty on $w_j$ is weighted by $\sum_ix_{ij}^2$: ridge regression on standardised features, in effect (Wager, Wang and Liang, 2013). ∎`}
],
'''+lab("Lab: dropout, decoupled weight decay, label smoothing, early stopping and mixup",r'''1. \`dropout_forward(x, p, rng, train=True)\`: inverted dropout returning \`(out, mask)\`, where \`mask\` already includes the $1/(1 - p)$ factor; at evaluation, return \`x\` and a mask of ones. \`dropout_backward(dout, mask)\`.
2. \`adam_l2_step(w, g, m, v, t, lr, wd, ...)\`: Adam with $\lambda w$ added to the gradient. \`adamw_step(w, g, m, v, t, lr, wd, ...)\`: Adam plus a separate decay term, $w\leftarrow w - \eta(\hat m/(\sqrt{\hat v} + \epsilon) + \lambda w)$. Both return \`(w, m, v)\`.
3. \`label_smoothing_ce(logits, y, eps)\`: the mean cross-entropy against smoothed targets, and its gradient.
4. \`early_stopping(val_losses, patience)\`: return \`(best_epoch, stop_epoch)\`, stopping at the first epoch that is \`patience\` epochs after the best so far.
5. \`mixup(x, y, alpha, rng)\`: draw $\lambda\sim\text{Beta}(\alpha, \alpha)$ and a permutation, and return \`(x_mixed, y_mixed, lam, perm)\`.''',"dl5_sol.py","dl5_test.py")+r'''},''')
mods.append(r'''{id:"dl6",title:"Convolutional networks",
brief:md`x`,
'''+reads(
rd(150,"Prince, Understanding Deep Learning, ch. 10 (convolutional networks)",UDL,True),
rd(90,"Stanford CS231n, Convolutional Neural Networks: Architectures, Convolution / Pooling Layers","https://cs231n.github.io/convolutional-networks/",True),
rd(45,"Dumoulin and Visin, A guide to convolution arithmetic for deep learning (2016)","https://arxiv.org/abs/1603.07285",True),
rd(90,"LeCun, Bottou, Bengio and Haffner, Gradient-Based Learning Applied to Document Recognition (1998), sections I–II","https://doi.org/10.1109/5.726791",False),
rd(45,"Krizhevsky, Sutskever and Hinton, ImageNet Classification with Deep Convolutional Neural Networks (2012)","https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html",False),
rd(150,"Goodfellow, Bengio and Courville, Deep Learning, ch. 9 (convolutional networks)",GBC,False))+r'''ex:[
{t:"num",q:md`A $3\times3$ convolution with stride 2 and padding 1 is applied to a $32\times32$ input. What is the output's height?`,a:16,tol:0,why:md`$\lfloor(32 + 2 - 3)/2\rfloor + 1 = 16$.`},
{t:"num",q:md`How many parameters does a $3\times3$ convolution from 64 to 128 channels have, including biases?`,a:73856,tol:0,why:md`$64\cdot128\cdot9 + 128 = 73{,}856$. A fully connected layer between two $32\times32$ feature maps of these sizes would need about $8.6\times10^{10}$.`},
{t:"num",q:md`What is the receptive field of five stacked $3\times3$ convolutions with stride 1?`,a:11,tol:0,why:md`Each adds 2: $1 + 5\cdot2 = 11$.`},
{t:"mc",q:md`What two assumptions about images does a convolutional layer build in?`,o:["Locality (nearby pixels matter together) and translation equivariance (the same pattern means the same thing anywhere)","Rotation invariance and scale invariance","That pixels are independent","That every pixel interacts with every other"],a:0,why:md`Small kernels encode locality; sharing one kernel across positions encodes translation equivariance. Both slash the parameter count and are good priors for natural images.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A convolution layer is a linear map whose matrix is sparse and has shared entries","Max pooling gives a small amount of invariance to translation","Standard convolutions are equivariant to rotations","Two stacked 3×3 layers have the receptive field of one 5×5 layer, with fewer parameters","A 1×1 convolution mixes channels independently at each position"],a:[0,1,3,4],why:md`Two $3\times3$ layers cost $18C^2$ weights against $25C^2$, and add a nonlinearity. Rotation equivariance requires special constructions (group-equivariant CNNs).`},
{t:"proof",q:md`Let $(x\star w)[i] = \sum_kx[i + k]w[k]$ be one-dimensional cross-correlation on infinite (or circular) signals, and $(T_sx)[i] = x[i - s]$ a shift. Prove that $(T_sx)\star w = T_s(x\star w)$.`,sol:md`For every $i$,
$$\big((T_sx)\star w\big)[i] = \sum_k(T_sx)[i + k]w[k] = \sum_kx[i + k - s]w[k] = (x\star w)[i - s] = \big(T_s(x\star w)\big)[i].$$
So shifting then convolving equals convolving then shifting: convolution is **equivariant** to translation. With stride $r > 1$, this holds only for shifts that are multiples of $r$, which is one reason strided networks are less shift-invariant than often assumed (Zhang, 2019, "Making Convolutional Networks Shift-Invariant Again"). ∎`}
],
'''+lab("Lab: convolution by im2col, its backward pass, and max pooling",r'''Arrays are \`(N, C, H, W)\`; filters are \`(F, C, kh, kw)\`. As in every deep learning library, "convolution" means cross-correlation.

1. \`out_size(n, k, stride, pad)\` and \`im2col(x, kh, kw, stride, pad)\`: an \`(N * Ho * Wo, C * kh * kw)\` matrix whose rows are the flattened patches, ordered by image, then output row, then output column. Loop over the $k_h k_w$ kernel offsets, not over output positions.
2. \`conv2d(x, w, b, stride=1, pad=0)\`: one matrix multiplication on the im2col matrix. Return \`(out, cache)\`.
3. \`conv2d_backward(dout, cache)\`: \`(dx, dw, db)\`. For \`dx\`, scatter the patch gradients back (col2im), adding where patches overlap.
4. \`maxpool2d(x, k)\` with stride \`k\`, returning \`(out, cache)\`, and \`maxpool2d_backward(dout, cache)\`, which sends each gradient to one maximum per window (the first, if there are ties).
5. \`receptive_field(layers)\`: the receptive field of a stack of \`(kernel, stride)\` layers.''',"dl6_sol.py","dl6_test.py")+r'''},''')
mods.append(r'''{id:"dl7",title:"Scale: loss landscapes, batch size and scaling laws",
brief:md`x`,
'''+reads(
rd(60,"Kaplan et al., Scaling Laws for Neural Language Models (2020)","https://arxiv.org/abs/2001.08361",True),
rd(60,"Hoffmann et al., Training Compute-Optimal Large Language Models (2022)","https://arxiv.org/abs/2203.15556",True),
rd(45,"McCandlish, Kaplan, Amodei and the OpenAI Dota Team, An Empirical Model of Large-Batch Training (2018)","https://arxiv.org/abs/1812.06162",True),
rd(30,"Sutton, The Bitter Lesson (2019)","http://www.incompleteideas.net/IncIdeas/BitterLesson.html",True),
rd(45,"Li, Xu, Taylor, Studer and Goldstein, Visualizing the Loss Landscape of Neural Nets (2018)","https://arxiv.org/abs/1712.09913",False),
rd(30,"Besiroglu, Erdil, Barnett and You, Chinchilla Scaling: A replication attempt (2024)","https://arxiv.org/abs/2404.10102",False),
rd(45,"Hestness et al., Deep Learning Scaling is Predictable, Empirically (2017)","https://arxiv.org/abs/1712.00409",False))+r'''ex:[
{t:"num",q:md`Roughly how many floating-point operations does it take to train a 7-billion-parameter transformer on 2 trillion tokens? Give the answer in units of $10^{22}$.`,a:8.4,tol:0.01,why:md`$6ND = 6\times7\times10^9\times2\times10^{12} = 8.4\times10^{22}$.`},
{t:"num",q:md`By Hoffmann et al.'s rule of thumb of about 20 training tokens per parameter, how many tokens (in trillions) should a compute-optimal 70-billion-parameter model see?`,a:1.4,tol:0.01,why:md`$20\times70\times10^9 = 1.4\times10^{12}$, which is exactly what Chinchilla was trained on.`},
{t:"num",q:md`Reducible loss follows $400N^{-0.34}$. By what factor does it shrink when the parameter count grows tenfold? (3 decimal places)`,a:0.457088,tol:1e-3,why:md`$10^{-0.34}\approx0.457$. Each tenfold increase removes a little more than half of what remains, which is why progress needs exponentially growing compute.`},
{t:"mc",q:md`Kaplan et al. (2020) recommended growing parameters much faster than data; Hoffmann et al. (2022) found they should grow roughly equally. What explains most of the difference?`,o:["Kaplan et al. used a fixed learning-rate schedule that undertrained the smaller-data runs, biasing the fits toward large models","Hoffmann et al. used a different architecture","Kaplan et al. measured accuracy instead of loss","The two studies used different tokenisers"],a:0,why:md`Using a cosine schedule matched to each run's length, as Hoffmann et al. did, changes the fitted exponents substantially. Methodology in scaling studies matters enormously, which the 2024 replication attempt underlines.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A straight line on log-log axes indicates a power law","Scaling laws for loss predict when specific downstream abilities will appear","Above the critical batch size, larger batches give sharply diminishing reductions in the number of steps","When inference costs dominate, it can pay to train a smaller model on more tokens than the compute-optimal amount","The irreducible term in a loss scaling law reflects the entropy of the data, which no model can beat"],a:[0,2,3,4],why:md`Loss is smooth and predictable in scale; individual task metrics can jump abruptly, especially discrete ones like exact-match accuracy (Schaeffer et al., 2023, argue many such jumps are artefacts of the metric).`},
{t:"proof",q:md`Minimise $L(N, D) = AN^{-\alpha} + BD^{-\beta}$ subject to $6ND = C$. Prove that the optimum satisfies $\alpha AN^{-\alpha} = \beta BD^{-\beta}$ and that $N_{\text{opt}}\propto C^{\beta/(\alpha + \beta)}$.`,sol:md`Substitute $D = C/(6N)$: $L(N) = AN^{-\alpha} + B(C/6)^{-\beta}N^\beta$. Setting the derivative to zero,
$$-\alpha AN^{-\alpha-1} + \beta B(C/6)^{-\beta}N^{\beta-1} = 0\iff\alpha AN^{-\alpha} = \beta B\Big(\frac C{6N}\Big)^{-\beta} = \beta BD^{-\beta}.$$
(The second derivative is positive, so this is a minimum.) Solving for $N$: $N^{\alpha+\beta} = \frac{\alpha A}{\beta B}(C/6)^\beta$, so
$$N_{\text{opt}} = \Big(\frac{\alpha A}{\beta B}\Big)^{1/(\alpha+\beta)}\Big(\frac C6\Big)^{\beta/(\alpha+\beta)}\propto C^{\beta/(\alpha+\beta)},$$
and $D_{\text{opt}} = C/(6N_{\text{opt}})\propto C^{\alpha/(\alpha+\beta)}$. The optimality condition says the marginal returns to parameters and to data must balance. With $\alpha\approx\beta$, both grow like $\sqrt C$. ∎`}
],
'''+lab("Lab: fitting scaling laws, compute-optimal allocation and the gradient noise scale",r'''1. \`train_flops(N, D)\`: the $6ND$ approximation.
2. \`fit_power_law(x, y)\`: fit $y = ax^{-b}$ by least squares in log-log space. Return \`(a, b)\`.
3. \`fit_with_floor(x, y, E_grid)\`: fit $y = E + ax^{-b}$ by trying each $E$ in \`E_grid\` (skipping any that make $y - E\le0$), fitting the power law to $y - E$, and keeping the $E$ with the smallest squared error in $\log y$. Return \`(E, a, b)\`.
4. \`chinchilla_optimal(C, A, B, alpha, beta)\`: the compute-optimal \`(N, D)\` from the proof exercise.
5. \`gradient_noise_scale(grads)\`: given per-example gradients as rows, return $B_{\text{simple}} = \operatorname{tr}(\Sigma)/\|G\|^2$, with $G$ the mean gradient and $\Sigma$ the per-example covariance (unbiased).''',"dl7_sol.py","dl7_test.py")+r'''},''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`How many parameters does a fully connected network with layer sizes 100, 50, 50 and 1 have, including biases?`,a:7651,tol:0,why:md`$5000 + 50 + 2500 + 50 + 50 + 1 = 7651$.`},
{t:"num",q:md`$f = \operatorname{relu}(wx + b)$ with $w = 2$, $x = -1$ and $b = 3$. What is $\partial f/\partial w$?`,a:-1,tol:1e-9,why:md`The pre-activation is $1 > 0$, so the ReLU passes the gradient, and $\partial f/\partial w = x = -1$.`},
{t:"num",q:md`A $7\times7$ convolution with stride 2 and padding 3 is applied to a $224\times224$ image. What is the output's height?`,a:112,tol:0,why:md`$\lfloor(224 + 6 - 7)/2\rfloor + 1 = 112$: the first layer of a ResNet.`},
{t:"num",q:md`What standard deviation does He initialisation give a layer with fan-in 2048?`,a:0.03125,tol:1e-9,why:md`$\sqrt{2/2048} = 1/32$.`},
{t:"num",q:md`With $A = B$ and $\alpha = \beta$ in the loss $AN^{-\alpha} + BD^{-\beta}$, what is the compute-optimal parameter count for $C = 6\times10^{20}$ FLOPs, in billions?`,a:10,tol:1e-6,why:md`Symmetry gives $N = D$, and $6N^2 = 6\times10^{20}$, so $N = 10^{10}$.`},
{t:"mc",q:md`A transformer trained with Adam at learning rate $3\times10^{-3}$ and no warmup diverges to NaN after a few hundred steps. What should you try first?`,o:["Lower the peak learning rate, add warmup and clip the gradient norm","Increase the learning rate to escape the bad region","Remove the normalisation layers","Switch the loss to mean squared error"],a:0,why:md`Early divergence is almost always an optimisation instability: too large a step for the current curvature. Warmup, a lower peak and gradient clipping are the standard fixes.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Reverse-mode automatic differentiation computes a full gradient at a small constant multiple of the cost of the forward pass","He initialisation preserves the second moment of ReLU activations at initialisation","AdamW and Adam with L2 regularisation are mathematically identical","Convolution layers are translation-equivariant (for shifts that are multiples of the stride)","Dropout should remain active at test time to keep the activations' scale"],a:[0,1,3],why:md`Adam divides the L2 term by $\sqrt{\hat v}$, while AdamW does not. Inverted dropout already corrects the scale during training, so it is switched off at test time.`},
{t:"proof",q:md`Prove that for $p = \operatorname{softmax}(z)$ and $L = -\log p_y$, the gradient is $\partial L/\partial z_k = p_k - \mathbf 1[k = y]$.`,sol:md`$L = -z_y + \log\sum_je^{z_j}$. Differentiating,
$$\frac{\partial L}{\partial z_k} = -\mathbf 1[k = y] + \frac{e^{z_k}}{\sum_je^{z_j}} = p_k - \mathbf 1[k = y].$$
The gradient is bounded (each entry lies in $[-1, 1]$) and vanishes only when $p$ puts all its mass on $y$, which is why the logits of an unregularised classifier keep growing on separable data. ∎`}
]},'''
project=r'''project:{hours:22,title:"A deep learning framework from scratch",
brief:md`Build a small but real deep learning library in NumPy, use it to train convolutional networks, and run a scaling study with it.

**Requirements**

1. **Autodiff.** A \`Tensor\` class with reverse-mode automatic differentiation over NumPy arrays: broadcasting-aware add and multiply, matrix multiplication, reductions, reshaping, indexing, exp, log and the common activations. Every operation gets a finite-difference test.
2. **Layers and optimisers.** Linear, Conv2d (im2col), MaxPool2d, BatchNorm, LayerNorm, Dropout and residual blocks; SGD with momentum, Adam and AdamW; warmup with cosine decay; gradient clipping.
3. **MNIST.** A small CNN reaching at least 99% test accuracy.
4. **CIFAR-10.** A residual network reaching at least 75% test accuracy with data augmentation (random crops and flips). Train the same model in PyTorch with identical settings and explain any difference in accuracy or speed.
5. **Ablations.** Remove, one at a time, He initialisation, normalisation, residual connections and augmentation, and report the effect on training curves and test accuracy, with at least two seeds each.
6. **A scaling study.** Train five widths of your CIFAR model, spanning at least a factor of 16 in parameters, each for the same number of steps. Fit $L(N) = E + aN^{-b}$ and discuss what limits the fit.

**Write-up (four pages):** design decisions in the library, correctness tests, results with error bars, the ablations, the scaling fit, and what surprised you.`,
rubric:["Autodiff engine with broadcasting and finite-difference tests for every operation","Layers and optimisers implemented correctly and tested","MNIST at least 99%; CIFAR-10 at least 75% with an honest PyTorch comparison","Ablations with multiple seeds and clear conclusions","Scaling study with a fitted law and a critical discussion","Clear write-up"]}
});'''
head=r'''DE.course({
id:"dl",code:"DE 401",zone:4,order:1,title:"Deep Learning Foundations",
tagline:"How neural networks represent functions, how backpropagation computes their gradients, and the initialisation, normalisation, optimisation and regularisation that make very deep networks trainable at scale.",
modeled:[["MIT 6.7960 Deep Learning","https://phillipi.github.io/6.7960/"],["Stanford CS231n Deep Learning for Computer Vision","https://cs231n.stanford.edu/"],["Karpathy, Neural Networks: Zero to Hero","https://karpathy.ai/zero-to-hero.html"]],
texts:[["Prince, Understanding Deep Learning (MIT Press, free PDF)","https://udlbook.github.io/udlbook/"],["Goodfellow, Bengio and Courville, Deep Learning (free online)","https://www.deeplearningbook.org/"],["Zhang, Lipton, Li and Smola, Dive into Deep Learning (free online)","https://d2l.ai/"]],
prereq:["ml"],
intro:md`This is where the plunge gets deep. You will build deep learning from the bottom up: what a network of ReLUs can and cannot represent, the reverse-mode automatic differentiation that every framework is built on, the optimisers that train networks, the techniques that made hundred-layer networks trainable, convolutional networks, and the empirical laws that govern training at scale.

Everything is implemented in NumPy, by you, before you are allowed to use a framework. That is how Stanford's CS231n and Karpathy's courses teach it, and it is the only way to debug a large model when it misbehaves. The main text is Simon Prince's *Understanding Deep Learning* (2023), with Goodfellow, Bengio and Courville for depth and the original papers throughout.

**Format.** Seven modules, each with a lab tested against exact answers or finite differences: depth separation with sawtooth networks, an autodiff engine, Adam and a network trained from scratch, batch normalisation's backward pass and shattered gradients, AdamW versus Adam with L2, convolution by im2col, and compute-optimal scaling. The project is a deep learning framework of your own.`,
modules:[
'''
assemble(head,mods,exam,project,'/home/user/deepend/content/4-1-dl.js')
