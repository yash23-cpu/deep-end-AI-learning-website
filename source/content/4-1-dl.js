DE.course({
id:"dl",code:"DE 401",zone:4,order:1,title:"Deep Learning Foundations",
tagline:"How neural networks represent functions, how backpropagation computes their gradients, and the initialisation, normalisation, optimisation and regularisation that make very deep networks trainable at scale.",
modeled:[["MIT 6.7960 Deep Learning","https://phillipi.github.io/6.7960/"],["Stanford CS231n Deep Learning for Computer Vision","https://cs231n.stanford.edu/"],["Karpathy, Neural Networks: Zero to Hero","https://karpathy.ai/zero-to-hero.html"]],
texts:[["Prince, Understanding Deep Learning (MIT Press, free PDF)","https://udlbook.github.io/udlbook/"],["Goodfellow, Bengio and Courville, Deep Learning (free online)","https://www.deeplearningbook.org/"],["Zhang, Lipton, Li and Smola, Dive into Deep Learning (free online)","https://d2l.ai/"]],
prereq:["ml"],
intro:md`This is where the plunge gets deep. You will build deep learning from the bottom up: what a network of ReLUs can and cannot represent, the reverse-mode automatic differentiation that every framework is built on, the optimisers that train networks, the techniques that made hundred-layer networks trainable, convolutional networks, and the empirical laws that govern training at scale.

Everything is implemented in NumPy, by you, before you are allowed to use a framework. That is how Stanford's CS231n and Karpathy's courses teach it, and it is the only way to debug a large model when it misbehaves. The main text is Simon Prince's *Understanding Deep Learning* (2023), with Goodfellow, Bengio and Courville for depth and the original papers throughout.

**Format.** Seven modules, each with a lab tested against exact answers or finite differences: depth separation with sawtooth networks, an autodiff engine, Adam and a network trained from scratch, batch normalisation's backward pass and shattered gradients, AdamW versus Adam with L2, convolution by im2col, and compute-optimal scaling. The project is a deep learning framework of your own.`,
modules:[
{id:"dl1",title:"Neural networks: expressivity, depth and universal approximation",
brief:md`
## From linear models to networks

Every model in DE 303 was linear in some fixed features $\phi(x)$: you chose the features, and the learning was convex. A **neural network** learns the features too. A fully connected network, or **multilayer perceptron**, alternates affine maps and elementwise nonlinearities:
$$h_0 = x,\qquad h_\ell = \sigma(W_\ell h_{\ell-1} + b_\ell)\ \ (\ell = 1, \ldots, L - 1),\qquad f(x) = W_Lh_{L-1} + b_L.$$
The last layer is the linear model of DE 303, applied to the learned representation $h_{L-1}$. The price of learning features is that the loss is no longer convex in the parameters, and every guarantee you relied on is gone. Remarkably, gradient descent works anyway, and understanding why is still an active research question.

The nonlinearity is essential: a composition of affine maps is affine, so without $\sigma$ a hundred-layer network is just a linear model with extra steps. The **rectified linear unit** $\operatorname{relu}(z) = \max(0, z)$ has been the default since about 2011 (Glorot, Bordes and Bengio). It doesn't saturate for positive inputs, so gradients flow, and it is cheap. Transformers mostly use smooth variants such as **GELU**, $z\,\Phi(z)$, and gated forms such as **SwiGLU**.

## ReLU networks are piecewise linear

Each ReLU unit is linear on either side of a hyperplane. So a ReLU network is a **continuous piecewise-linear function**: input space is cut into convex polytopes, the **linear regions**, and on each one the network is exactly affine. This picture, developed beautifully in Prince's chapters 3 and 4, makes expressivity concrete.

With one input and one hidden layer of $m$ units, each unit contributes one breakpoint, so the network has at most $m + 1$ pieces. Depth changes this dramatically. Consider the **tent map** $T(x) = 2\operatorname{relu}(x) - 4\operatorname{relu}(x - \tfrac12)$, which goes up and back down on $[0, 1]$. Composing it with itself doubles the number of pieces each time: $T^{\circ k}$ is a sawtooth with $2^k$ pieces, computed by $k$ layers of 2 units. A one-hidden-layer network needs at least $2^k - 1$ units to match it.

:::check Why does composing the tent map double the number of pieces?
$T$ maps each of its two halves, $[0, \tfrac12]$ and $[\tfrac12, 1]$, onto all of $[0, 1]$. So if $T^{\circ(k-1)}$ has $2^{k-1}$ pieces on $[0, 1]$, then $T^{\circ k} = T^{\circ(k-1)}\circ T$ traces all of them on each half: $2\cdot2^{k-1} = 2^k$ pieces.
:::

**Telgarsky (2016)** turned this into a theorem: there are functions computed by networks of depth $O(k^3)$ and constant width that any network of depth $O(k)$ can approximate only with exponentially many units ($\Omega(2^k)$). Depth buys exponential expressivity for some functions. Montúfar et al. (2014) showed that the maximum number of linear regions grows exponentially with depth in general, though trained networks use far fewer than the maximum.

:::pitfall Expressivity is not learnability
That a deep network *can* represent a sawtooth with $2^{20}$ pieces doesn't mean gradient descent will find it: try training a randomly initialised 20-layer network on that target and it will almost certainly fail. Representational arguments set what is possible; optimisation and data decide what is learned. Keep the two questions apart.
:::

## Universal approximation

The **universal approximation theorem** (Cybenko, 1989; Hornik, Stinchcombe and White, 1989; Leshno et al., 1993 for any non-polynomial activation) says that a network with one hidden layer can approximate any continuous function on a compact set to any accuracy, given enough units.

For ReLU on an interval, the proof is constructive and you will do it in the lab. The piecewise-linear interpolant of $f$ at knots $x_0 < x_1 < \cdots < x_n$ can be written exactly as
$$g(x) = f(x_0) + \sum_{i=0}^{n-1}c_i\operatorname{relu}(x - x_i),$$
where $c_0$ is the first slope and each later $c_i$ is the change in slope at $x_i$. For twice-differentiable $f$ with knot spacing $h$, the error is at most $h^2\max|f''|/8$: halving the spacing quarters the error.

:::example What the theorem doesn't say
In $d$ dimensions, the same grid-based construction needs about $(1/h)^d$ units. Approximating a generic smooth function to accuracy $\varepsilon$ can need a number of units exponential in $d$: the **curse of dimensionality**. Universal approximation tells you the hypothesis class is rich enough; it doesn't tell you it is small enough to learn from data, or that the functions we care about (images, language) are generic. They are not, which is one reason deep learning works.
:::

## Width, depth and parameter counts

A layer from $n$ to $m$ units has $nm + m$ parameters, so parameter counts are dominated by the widest layers. A 784–256–128–10 network for MNIST has about 235,000 parameters; GPT-3 has 175 billion, almost all in matrices of size $12{,}288\times49{,}152$ inside its MLP blocks. Module 7 asks how performance scales with that count.

In practice, depth helps up to a point, after which networks become hard to train: signals and gradients vanish or explode, and the loss landscape turns chaotic. Module 4 covers the techniques (careful initialisation, normalisation and residual connections) that pushed the practical limit from about 10 layers to over 1,000.

## In the lab

You will implement an MLP forward pass, construct the tent map and its $k$-fold composition as explicit ReLU networks, build a constructive universal approximator, and write a robust counter of linear pieces. The tests confirm that $k$ layers of width 2 produce exactly $2^k$ pieces, that random shallow networks of width 8 never exceed 9, and that interpolation error falls like $1/n^2$.
`,
read:[
{min:180,t:"Prince, Understanding Deep Learning, ch. 3–4 (shallow neural networks; deep neural networks)",u:"https://udlbook.github.io/udlbook/",req:true,note:"Free PDF. The clearest modern treatment of ReLU networks as piecewise-linear functions, with excellent figures."},
{min:150,t:"Goodfellow, Bengio and Courville, Deep Learning, ch. 6 (deep feedforward networks)",u:"https://www.deeplearningbook.org/",req:true},
{min:45,t:"Telgarsky, Benefits of depth in neural networks (2016)",u:"https://arxiv.org/abs/1602.04485",req:true},
{min:45,t:"Cybenko, Approximation by Superpositions of a Sigmoidal Function (1989)",u:"https://doi.org/10.1007/BF02551274",req:false},
{min:60,t:"Montúfar, Pascanu, Cho and Bengio, On the Number of Linear Regions of Deep Neural Networks (2014)",u:"https://arxiv.org/abs/1402.1869",req:false}],
ex:[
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
lab:{title:"Lab: what ReLU networks can represent",pkgs:["numpy"],
prompt:md`Parameters are a list of \`(W, b)\` pairs with \`W\` of shape \`(fan_in, fan_out)\`, applied as \`h @ W + b\`.

1. \`relu(x)\` and \`mlp_forward(params, X)\`: ReLU after every layer except the last.
2. \`tent_params()\`: a one-hidden-layer network of width 2 computing the tent map $T(x) = 2x$ on $[0, \tfrac12]$ and $2 - 2x$ on $[\tfrac12, 1]$.
3. \`sawtooth_params(k)\`: a network with \`k\` hidden layers of width 2 computing $T$ composed with itself \`k\` times. Fold each layer's output map into the next layer's input map.
4. \`interp_params(f, n)\`: a one-hidden-layer network with \`n\` units that equals the piecewise-linear interpolant of \`f\` at the \`n + 1\` equally spaced knots of $[0, 1]$, a constructive universal approximation.
5. \`count_pieces(f, a, b, n=16385, tol=1e-6)\`: count the linear pieces of a piecewise-linear function by sampling it on a grid, detecting slope changes, and merging changes at adjacent grid cells into one breakpoint.`,
starter:md`import numpy as np

def relu(x):
    pass

def mlp_forward(params, X):
    pass

def tent_params():
    pass

def sawtooth_params(k):
    pass

def interp_params(f, n):
    pass

def count_pieces(f, a, b, n=16385, tol=1e-6):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
P = [(rng.normal(size=(3, 5)), rng.normal(size=5)), (rng.normal(size=(5, 2)), rng.normal(size=2))]
X = rng.normal(size=(4, 3))
assert np.allclose(mlp_forward(P, X), np.maximum(X @ P[0][0] + P[0][1], 0) @ P[1][0] + P[1][1]), "ReLU between layers, none after the last"
net = lambda p: (lambda x: mlp_forward(p, np.asarray(x, float).reshape(-1, 1))[:, 0])
tent = net(tent_params())
assert np.allclose(tent([0, 0.25, 0.5, 0.75, 1]), [0, 0.5, 1, 0.5, 0]), "the tent map on [0, 1]"
x = np.linspace(0, 1, 1001)
y = x.copy()
for _ in range(3): y = tent(y)
assert np.allclose(net(sawtooth_params(3))(x), y), "sawtooth_params(3) must equal three tents composed"
for k in range(1, 9):
    p = sawtooth_params(k)
    assert len(p) == k + 1 and all(W.shape[1] <= 2 for W, _ in p[:-1]), "k hidden layers of width 2"
    assert count_pieces(net(p), 0, 1) == 2 ** k, f"depth {k} should give {2 ** k} linear pieces"
for s in range(5):
    r = np.random.default_rng(s)
    q = [(r.normal(size=(1, 8)), r.normal(size=8)), (r.normal(size=(8, 1)), r.normal(size=1))]
    assert count_pieces(net(q), -3, 3) <= 9, "a width-8 shallow ReLU network has at most 9 pieces on the line"
assert count_pieces(lambda x: np.abs(x - 0.3) + np.abs(x - 0.7), 0, 1) == 3
f = lambda x: np.sin(2 * np.pi * x)
e = {}
for n in (25, 50, 100):
    p = interp_params(f, n)
    assert p[0][0].shape == (1, n), "one hidden layer with n units"
    xs = np.linspace(0, 1, 4001)
    e[n] = np.max(np.abs(net(p)(xs) - f(xs)))
assert e[50] < 0.003, f"interpolation error with 50 knots: {e[50]}"
assert 3 < e[50] / e[100] < 5, f"the error of piecewise-linear interpolation should fall like 1/n^2: {e}"
print("all good")
`,
solution:md`import numpy as np

def relu(x):
    return np.maximum(x, 0)

def mlp_forward(params, X):
    h = np.asarray(X, float)
    for i, (W, b) in enumerate(params):
        h = h @ W + b
        if i < len(params) - 1:
            h = relu(h)
    return h

def tent_params():
    return [(np.array([[1.0, 1.0]]), np.array([0.0, -0.5])), (np.array([[2.0], [-4.0]]), np.array([0.0]))]

def sawtooth_params(k):
    (W1, b1), (W2, b2) = tent_params()
    params = [(W1, b1)]
    for _ in range(k - 1):
        params.append((W2 @ W1, b2 @ W1 + b1))
    params.append((W2, b2))
    return params

def interp_params(f, n):
    xs = np.linspace(0, 1, n + 1)
    ys = f(xs)
    slopes = np.diff(ys) / np.diff(xs)
    c = np.r_[slopes[0], np.diff(slopes)]
    W1 = np.ones((1, n)); b1 = -xs[:-1]
    W2 = c[:, None]; b2 = np.array([ys[0]])
    return [(W1, b1), (W2, b2)]

def count_pieces(f, a, b, n=16385, tol=1e-6):
    x = np.linspace(a, b, n)
    y = np.asarray(f(x), float).ravel()
    s = np.diff(y) / np.diff(x)
    ch = np.flatnonzero(np.abs(np.diff(s)) > tol * max(1.0, np.abs(s).max()))
    if len(ch) == 0:
        return 1
    groups = 1 + int(np.sum(np.diff(ch) > 1))
    return groups + 1
`}},
{id:"dl2",title:"Backpropagation and automatic differentiation",
brief:md`
## Gradients are the whole game

Training a network means minimising a loss over millions or billions of parameters by gradient descent, so everything depends on computing the gradient $\nabla_\theta L$ exactly and cheaply. There are three ways to differentiate a program:

- **Symbolic differentiation** manipulates expressions and suffers from expression swell: the derivative of a deep composition, written out, is exponentially large.
- **Numerical differentiation** by finite differences costs one or two evaluations per parameter and loses half the significant digits to cancellation. Useless for training, invaluable for checking.
- **Automatic differentiation** (AD) applies the chain rule to the actual sequence of elementary operations the program performs, giving exact derivatives (up to floating point) at a cost proportional to evaluating the program.

## The computational graph and the chain rule

Any computation built from elementary operations forms a directed acyclic graph: inputs at the leaves, each node a primitive such as $+$, $\times$, $\exp$ or matrix multiplication. Each primitive knows its **local derivatives**. For a scalar output $L$, define the **adjoint** of each node $v$ as $\bar v = \partial L/\partial v$. The multivariate chain rule says
$$\bar v = \sum_{u\in\text{children}(v)}\bar u\,\frac{\partial u}{\partial v},$$
so adjoints can be computed from the output backwards: $\bar L = 1$, then each node, in reverse topological order, passes $\bar u\cdot\partial u/\partial v$ to each parent. When a value feeds several children, the contributions **add**. This is **reverse-mode AD**, and backpropagation (Rumelhart, Hinton and Williams, 1986, with roots in Linnainmaa's 1970 thesis) is reverse-mode AD applied to a loss.

:::check In $f = (xy + z)^2$ with $x = 2$, $y = 3$, $z = -4$, trace the adjoints.
Let $a = xy = 6$, $s = a + z = 2$, $f = s^2 = 4$. Backwards: $\bar f = 1$; $\bar s = 2s = 4$; $\bar a = \bar z = \bar s = 4$ (addition routes the gradient unchanged); $\bar x = \bar a\cdot y = 12$ and $\bar y = \bar a\cdot x = 8$ (multiplication swaps the inputs).
:::

## Forward versus reverse mode

**Forward mode** propagates derivatives alongside values from inputs to outputs, computing one directional derivative (a Jacobian–vector product) per pass. **Reverse mode** computes one row of the Jacobian (a vector–Jacobian product) per pass. For $f:\mathbb R^n\to\mathbb R^m$, forward mode needs $n$ passes for the full Jacobian and reverse mode needs $m$. A loss has $m = 1$ and $n$ in the billions, so reverse mode wins by a factor of $n$: the **cheap gradient principle** says that the full gradient costs a small constant multiple (at most about 4 to 5) of one function evaluation, however many parameters there are.

The price is **memory**. The backward pass needs the intermediate values of the forward pass, so reverse mode stores every activation. For a large transformer, activations, not parameters, often dominate memory during training. **Gradient checkpointing** (Chen et al., 2016) stores only some activations and recomputes the rest during the backward pass, cutting memory from $O(L)$ to $O(\sqrt L)$ layers at the cost of roughly one extra forward pass.

:::pitfall Accumulate, don't assign
In a scalar autodiff engine, a node that is used twice, as in $u\cdot u$ or a weight shared across time steps, must **add** each incoming contribution to its gradient. Writing \`grad = ...\` instead of \`grad += ...\` gives silently wrong gradients that still often decrease the loss. Likewise, every gradient must be reset to zero before each backward pass, which is why every framework has a \`zero_grad\`.
:::

## Vectorised backpropagation

Scalar graphs are for learning; real frameworks operate on tensors. Each layer implements a forward function and a backward function that maps the upstream gradient to gradients for its inputs and parameters. For a linear layer $Y = XW + b$ on a batch,
$$\frac{\partial L}{\partial X} = GW^\top,\qquad\frac{\partial L}{\partial W} = X^\top G,\qquad\frac{\partial L}{\partial b} = \textstyle\sum_iG_{i,:},$$
where $G = \partial L/\partial Y$. A reliable trick: each gradient has the shape of its variable, and there is usually only one way to multiply the available matrices to get that shape. For an elementwise nonlinearity, the backward pass multiplies elementwise by the derivative; for ReLU that is a mask of where the input was positive.

For **softmax followed by cross-entropy**, the composite gradient with respect to the logits is beautifully simple: $p - y$, the predicted probabilities minus the one-hot label (divided by the batch size for a mean). Frameworks fuse the two operations both for this simplicity and for numerical stability.

:::example Gradient checking
Before trusting any hand-written backward pass, compare it with central differences, $(L(\theta + he_i) - L(\theta - he_i))/2h$, at a few random coordinates. In double precision with $h\approx10^{-5}$, the relative error should be about $10^{-7}$ or better. Kinks (ReLU at exactly 0, max pooling with ties) can cause spurious mismatches, so test at random points. Every lab in this course from here on includes such a check.
:::

## Autodiff today

PyTorch builds the graph dynamically as Python executes (define-by-run), which is what your \`Value\` class does. JAX traces a function into an intermediate representation and transforms it, offering \`grad\`, \`jvp\`, \`vjp\` and \`vmap\` as composable function transformations and compiling the result with XLA. Both support higher-order derivatives: Hessian–vector products cost about two gradient evaluations, which makes second-order methods and influence functions practical.

## In the lab

You will build \`micrograd\`-style scalar reverse-mode AD with an iterative topological sort, a numerical gradient checker, and the vectorised backward passes of a linear layer and softmax cross-entropy. The tests check derivatives of compound expressions, a 5,000-node chain, gradient accumulation, and finally train a small network on XOR using nothing but your engine.
`,
read:[
{min:120,t:"Prince, Understanding Deep Learning, ch. 7 (gradients and initialisation), sections 7.1–7.4",u:"https://udlbook.github.io/udlbook/",req:true},
{min:60,t:"Baydin, Pearlmutter, Radul and Siskind, Automatic Differentiation in Machine Learning: a Survey (2018), sections 1–3",u:"https://arxiv.org/abs/1502.05767",req:true},
{min:150,t:"Karpathy, The spelled-out intro to neural networks and backpropagation: building micrograd (video)",u:"https://www.youtube.com/watch?v=VMj-3S1tku0",req:true,note:"Two and a half hours of building a scalar autodiff engine live. Watch it with the lab open."},
{min:30,t:"Rumelhart, Hinton and Williams, Learning representations by back-propagating errors (1986)",u:"https://doi.org/10.1038/323533a0",req:false},
{min:60,t:"Stanford CS231n, Backpropagation, intuitions and Derivatives, backpropagation, and vectorization",u:"https://cs231n.github.io/optimization-2/",req:false}],
ex:[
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
lab:{title:"Lab: a scalar autodiff engine and vectorised gradients",pkgs:["numpy"],
prompt:md`1. Complete the \`Value\` class: \`__add__\`, \`__mul__\`, \`__pow__\` (constant exponent), \`tanh\`, \`exp\`, \`log\` and \`relu\`. Each creates a new \`Value\` whose \`_parents\` are its inputs and whose \`_back\` closure adds the local gradient times \`out.grad\` into each parent's \`grad\` (use \`+=\`: a node can be used many times). The other operators are written for you in terms of these.
2. \`backward()\`: build a topological order of the graph **without recursion** (a test builds a 5,000-node chain), set this node's gradient to 1, and call each node's \`_back\` in reverse topological order.
3. \`numerical_grad(f, x, h=1e-5)\`: central differences for every entry of an array \`x\`.
4. \`linear_backward(X, W, dY)\`: return \`(dX, dW, db)\`.
5. \`softmax_ce(logits, y)\`: mean cross-entropy and its gradient with respect to the logits.

Finally, the tests train a small network on XOR with your \`Value\` class.`,
starter:md`import math
import numpy as np

class Value:
    def __init__(self, data, parents=(), back=None):
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._back = back

    def __add__(self, other):
        pass

    def __mul__(self, other):
        pass

    def __pow__(self, k):
        pass

    def tanh(self):
        pass

    def exp(self):
        pass

    def log(self):
        pass

    def relu(self):
        pass

    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return (-self) + other
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * (other ** -1 if isinstance(other, Value) else 1.0 / other)
    def __rtruediv__(self, other): return Value(other) * self ** -1

    def backward(self):
        pass

def numerical_grad(f, x, h=1e-5):
    pass

def linear_backward(X, W, dY):
    pass

def softmax_ce(logits, y):
    pass
`,
tests:md`import math, random
import numpy as np
a, b = Value(2.0), Value(-3.0)
c = a * b + a ** 2 - b / a
c.backward()
assert abs(c.data - (-6 + 4 + 1.5)) < 1e-12
assert abs(a.grad - (b.data + 2 * a.data + b.data / a.data ** 2)) < 1e-12 and abs(b.grad - (a.data - 1 / a.data)) < 1e-12, "gradients of a*b + a^2 - b/a"
x = Value(0.7)
y = (x * x).tanh() + x.exp() * x.log() + (x - 1).relu() + (2 - x).relu()
y.backward()
t = math.tanh(0.49)
assert abs(x.grad - ((1 - t * t) * 1.4 + math.exp(0.7) * (math.log(0.7) + 1 / 0.7) - 1)) < 1e-10, "tanh, exp, log, relu and constants on either side"
s = Value(1.0); z = s
for _ in range(5000): z = z * 1.0001 + 0.0
z.backward()
assert abs(s.grad - 1.0001 ** 5000) < 1e-6, "backward must handle a 5,000-node chain (no recursion)"
u = Value(3.0); w = u * u + u * u
w.backward()
assert abs(u.grad - 12) < 1e-12, "gradients must accumulate when a node is used more than once"
f = lambda v: np.sin(v[0]) * v[1] ** 2
assert np.allclose(numerical_grad(f, [0.3, 2.0]), [np.cos(0.3) * 4, 2 * np.sin(0.3) * 2], atol=1e-8)
rng = np.random.default_rng(1)
X = rng.normal(size=(5, 4)); W = rng.normal(size=(4, 3)); bb = rng.normal(size=3); G = rng.normal(size=(5, 3))
dX, dW, db = linear_backward(X, W, G)
L = lambda X_, W_, b_: np.sum((X_ @ W_ + b_) * G)
assert np.allclose(dX, numerical_grad(lambda v: L(v, W, bb), X), atol=1e-6), "dX"
assert np.allclose(dW, numerical_grad(lambda v: L(X, v, bb), W), atol=1e-6), "dW"
assert np.allclose(db, numerical_grad(lambda v: L(X, W, v), bb), atol=1e-6), "db"
logits = rng.normal(size=(6, 4)); yy = rng.integers(0, 4, 6)
loss, dl = softmax_ce(logits, yy)
assert np.allclose(dl, numerical_grad(lambda v: softmax_ce(v, yy)[0], logits), atol=1e-7), "softmax cross-entropy gradient"
assert np.isfinite(softmax_ce(1e4 * logits, yy)[0]), "use the log-sum-exp trick"
random.seed(0)
data = [((0, 0), -1), ((0, 1), 1), ((1, 0), 1), ((1, 1), -1)]
w1 = [[Value(random.uniform(-1, 1)) for _ in range(2)] for _ in range(4)]
b1 = [Value(0.0) for _ in range(4)]
w2 = [Value(random.uniform(-1, 1)) for _ in range(4)]
ps = [p for row in w1 for p in row] + b1 + w2
for step in range(300):
    loss = Value(0.0)
    for (x1, x2), t in data:
        h = [(w1[j][0] * x1 + w1[j][1] * x2 + b1[j]).tanh() for j in range(4)]
        out = sum((w2[j] * h[j] for j in range(4)), Value(0.0)).tanh()
        loss = loss + (out - t) ** 2
    for p in ps: p.grad = 0.0
    loss.backward()
    for p in ps: p.data -= 0.1 * p.grad
assert loss.data < 0.05, f"a 2-4-1 network trained with your Value class should learn XOR: loss {loss.data}"
print("all good")
`,
solution:md`import math
import numpy as np

class Value:
    def __init__(self, data, parents=(), back=None):
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._back = back

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))
        def back():
            self.grad += out.grad
            other.grad += out.grad
        out._back = back
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))
        def back():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._back = back
        return out

    def __pow__(self, k):
        out = Value(self.data ** k, (self,))
        def back():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._back = back
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))
        def back():
            self.grad += (1 - t * t) * out.grad
        out._back = back
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,))
        def back():
            self.grad += e * out.grad
        out._back = back
        return out

    def log(self):
        out = Value(math.log(self.data), (self,))
        def back():
            self.grad += out.grad / self.data
        out._back = back
        return out

    def relu(self):
        out = Value(max(self.data, 0.0), (self,))
        def back():
            self.grad += (self.data > 0) * out.grad
        out._back = back
        return out

    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return (-self) + other
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * (other ** -1 if isinstance(other, Value) else 1.0 / other)
    def __rtruediv__(self, other): return Value(other) * self ** -1

    def backward(self):
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in seen:
                    stack.append((p, False))
        self.grad = 1.0
        for node in reversed(order):
            if node._back:
                node._back()

def numerical_grad(f, x, h=1e-5):
    x = np.array(x, float)
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + h; fp = f(x)
        x[i] = old - h; fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * h)
    return g

def linear_backward(X, W, dY):
    return dY @ W.T, X.T @ dY, dY.sum(axis=0)

def softmax_ce(logits, y):
    Z = logits - logits.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    n = len(y)
    loss = -logP[np.arange(n), y].mean()
    d = np.exp(logP)
    d[np.arange(n), y] -= 1
    return float(loss), d / n
`}},
{id:"dl3",title:"Training: losses, stochastic gradients and adaptive optimisers",
brief:md`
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
`,
read:[
{min:180,t:"Prince, Understanding Deep Learning, ch. 5–6 (loss functions; fitting models)",u:"https://udlbook.github.io/udlbook/",req:true},
{min:120,t:"Goodfellow, Bengio and Courville, Deep Learning, ch. 8 (optimization for training deep models)",u:"https://www.deeplearningbook.org/",req:true},
{min:45,t:"Kingma and Ba, Adam: A Method for Stochastic Optimization (2015)",u:"https://arxiv.org/abs/1412.6980",req:true},
{min:30,t:"Goh, Why Momentum Really Works (Distill, 2017)",u:"https://distill.pub/2017/momentum/",req:true},
{min:45,t:"Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (2017)",u:"https://arxiv.org/abs/1706.02677",req:false},
{min:60,t:"Karpathy, A Recipe for Training Neural Networks (2019)",u:"https://karpathy.github.io/2019/04/25/recipe/",req:false}],
ex:[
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
lab:{title:"Lab: momentum, Adam, schedules and a network trained from scratch",pkgs:["numpy"],
prompt:md`1. \`momentum_step(x, g, v, lr, beta)\`: heavy-ball momentum, $v\leftarrow\beta v + g$, $x\leftarrow x - \eta v$. Return \`(x, v)\`.
2. \`adam_step(x, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8)\`: one Adam step at step number \`t\` (starting at 1), with bias correction. Return \`(x, m, v)\` with the uncorrected moments.
3. \`lr_schedule(step, total, peak, warmup)\`: linear warmup to \`peak\` at step \`warmup - 1\` (step 0 gives \`peak / warmup\`), then cosine decay to zero at \`total\`.
4. \`init_mlp(sizes, seed)\`: He-initialised weights, zero biases.
5. \`mlp_loss_grad(params, X, y)\`: a ReLU network with softmax cross-entropy. Return the loss and a list of \`(dW, db)\`, by hand-written backpropagation.
6. \`train(X, y, sizes, steps, peak_lr, warmup, seed)\`: full-batch training with Adam and your schedule. Return \`(params, losses)\`.

The final test trains your network on three interleaved spirals and requires over 97% accuracy.`,
starter:md`import numpy as np

def momentum_step(x, g, v, lr, beta):
    pass

def adam_step(x, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    pass

def lr_schedule(step, total, peak, warmup):
    pass

def init_mlp(sizes, seed):
    pass

def mlp_loss_grad(params, X, y):
    pass

def train(X, y, sizes, steps, peak_lr, warmup, seed):
    pass
`,
tests:md`import numpy as np
A = np.array([1.0, 100.0])
f = lambda x: 0.5 * np.sum(A * x * x)
def run(beta, steps=200):
    x, v = np.array([1.0, 1.0]), np.zeros(2)
    for _ in range(steps): x, v = momentum_step(x, A * x, v, 0.009, beta)
    return f(x)
assert run(0.9) < 1e-3 * run(0.0), f"momentum should beat plain gradient descent on an ill-conditioned quadratic: {run(0.9)} vs {run(0.0)}"
x, m, v = adam_step(np.zeros(3), np.array([1e-4, -5.0, 300.0]), np.zeros(3), np.zeros(3), 1, 0.01)
assert np.allclose(x, [-0.01, 0.01, -0.01], rtol=1e-3), "with bias correction, Adam's first step has size lr in every coordinate, whatever the gradient's scale"
assert np.allclose(m, [1e-5, -0.5, 30.0]) and np.allclose(v, 0.001 * np.array([1e-8, 25.0, 9e4])), "raw (uncorrected) moments are what you carry forward"
lrs = [lr_schedule(s, 1000, 0.1, 100) for s in range(1000)]
assert abs(lrs[0] - 0.001) < 1e-12 and abs(lrs[99] - 0.1) < 1e-12, "linear warmup reaching the peak at the end of warmup"
assert all(a >= b for a, b in zip(lrs[99:], lrs[100:])) and lrs[-1] < 1e-5, "cosine decay to zero after warmup"
p = init_mlp([1000, 500, 10], 0)
assert abs(p[0][0].std() - np.sqrt(2 / 1000)) < 0.002 and np.all(p[0][1] == 0), "He initialisation: std sqrt(2 / fan_in), zero biases"
rng = np.random.default_rng(1)
Xs = rng.normal(size=(7, 3)); ys = rng.integers(0, 4, 7)
ps = init_mlp([3, 5, 6, 4], 2)
L, G = mlp_loss_grad(ps, Xs, ys)
for i in range(3):
    W, b = ps[i]
    for (r, c) in [(0, 0), (1, 2)]:
        E = np.zeros_like(W); E[r, c] = 1e-6
        q1 = [(W + E, b) if j == i else pp for j, pp in enumerate(ps)]
        q2 = [(W - E, b) if j == i else pp for j, pp in enumerate(ps)]
        num = (mlp_loss_grad(q1, Xs, ys)[0] - mlp_loss_grad(q2, Xs, ys)[0]) / 2e-6
        assert abs(num - G[i][0][r, c]) < 1e-6, f"layer {i} weight gradient fails the finite-difference check"
    e = np.zeros_like(b); e[0] = 1e-6
    num = (mlp_loss_grad([(W, b + e) if j == i else pp for j, pp in enumerate(ps)], Xs, ys)[0] - mlp_loss_grad([(W, b - e) if j == i else pp for j, pp in enumerate(ps)], Xs, ys)[0]) / 2e-6
    assert abs(num - G[i][1][0]) < 1e-6, f"layer {i} bias gradient fails the finite-difference check"
n = 100
t = np.linspace(0, 1, n)
X = np.vstack([np.c_[t * np.sin(4 * t * np.pi + 2 * np.pi * k / 3), t * np.cos(4 * t * np.pi + 2 * np.pi * k / 3)] for k in range(3)])
X += 0.02 * rng.normal(size=X.shape)
y = np.repeat(np.arange(3), n)
params, losses = train(X, y, [2, 64, 64, 3], 1500, 0.01, 100, 0)
h = X
for i, (W, b) in enumerate(params):
    h = h @ W + b
    if i < 2: h = np.maximum(h, 0)
acc = np.mean(h.argmax(axis=1) == y)
assert acc > 0.97, f"the network should fit three interleaved spirals: accuracy {acc}"
assert losses[-1] < 0.1 * losses[0]
print("all good")
`,
solution:md`import numpy as np

def momentum_step(x, g, v, lr, beta):
    v = beta * v + g
    return x - lr * v, v

def adam_step(x, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    mh = m / (1 - b1 ** t)
    vh = v / (1 - b2 ** t)
    return x - lr * mh / (np.sqrt(vh) + eps), m, v

def lr_schedule(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * peak * (1 + np.cos(np.pi * min(p, 1.0)))

def init_mlp(sizes, seed):
    rng = np.random.default_rng(seed)
    return [(rng.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)) for a, b in zip(sizes, sizes[1:])]

def mlp_loss_grad(params, X, y):
    hs = [X]
    h = X
    for i, (W, b) in enumerate(params):
        h = h @ W + b
        if i < len(params) - 1:
            h = np.maximum(h, 0)
        hs.append(h)
    Z = h - h.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    n = len(y)
    loss = -logP[np.arange(n), y].mean()
    d = np.exp(logP)
    d[np.arange(n), y] -= 1
    d /= n
    grads = [None] * len(params)
    for i in range(len(params) - 1, -1, -1):
        W, b = params[i]
        grads[i] = (hs[i].T @ d, d.sum(axis=0))
        if i > 0:
            d = (d @ W.T) * (hs[i] > 0)
    return float(loss), grads

def train(X, y, sizes, steps, peak_lr, warmup, seed):
    params = init_mlp(sizes, seed)
    ms = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
    vs = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
    losses = []
    for t in range(1, steps + 1):
        loss, grads = mlp_loss_grad(params, X, y)
        losses.append(loss)
        lr = lr_schedule(t - 1, steps, peak_lr, warmup)
        new = []
        for i, ((W, b), (gW, gb)) in enumerate(zip(params, grads)):
            W, mW, vW = adam_step(W, gW, ms[i][0], vs[i][0], t, lr)
            b, mb, vb = adam_step(b, gb, ms[i][1], vs[i][1], t, lr)
            new.append((W, b)); ms[i] = (mW, mb); vs[i] = (vW, vb)
        params = new
    return params, losses
`}},
{id:"dl4",title:"Making depth trainable: initialisation, normalisation and residual connections",
brief:md`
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
`,
read:[
{min:150,t:"Prince, Understanding Deep Learning, sections 7.5–7.6 and ch. 11 (initialisation; residual networks)",u:"https://udlbook.github.io/udlbook/",req:true},
{min:45,t:"Glorot and Bengio, Understanding the difficulty of training deep feedforward neural networks (2010)",u:"https://proceedings.mlr.press/v9/glorot10a.html",req:true},
{min:45,t:"He, Zhang, Ren and Sun, Deep Residual Learning for Image Recognition (2016)",u:"https://arxiv.org/abs/1512.03385",req:true},
{min:45,t:"Ioffe and Szegedy, Batch Normalization (2015)",u:"https://arxiv.org/abs/1502.03167",req:true},
{min:30,t:"Ba, Kiros and Hinton, Layer Normalization (2016)",u:"https://arxiv.org/abs/1607.06450",req:false},
{min:45,t:"Balduzzi et al., The Shattered Gradients Problem: If resnets are the answer, then what is the question? (2017)",u:"https://arxiv.org/abs/1702.08591",req:false},
{min:30,t:"He, Zhang, Ren and Sun, Delving Deep into Rectifiers (2015), section 2.2",u:"https://arxiv.org/abs/1502.01852",req:false}],
ex:[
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
lab:{title:"Lab: signal propagation, batch and layer normalisation, and shattered gradients",pkgs:["numpy"],
prompt:md`1. \`activation_stds(depth, width, init, act, seed, n=500)\`: push \`n\` standard normal inputs through \`depth\` square layers without biases, with weights of standard deviation 0.01 (\`"naive"\`), $\sqrt{1/\text{width}}$ (\`"xavier"\`) or $\sqrt{2/\text{width}}$ (\`"he"\`) and activation \`"tanh"\` or \`"relu"\`. Return the standard deviation of the activations after each layer.
2. \`batchnorm_forward(x, gamma, beta, eps=1e-5)\` returning \`(out, cache)\`, and \`batchnorm_backward(dout, cache)\` returning \`(dx, dgamma, dbeta)\`. Derive \`dx\` on paper first; it must pass a finite-difference check.
3. \`layernorm_forward(x, gamma, beta, eps=1e-5)\`: normalise each row.
4. \`input_gradients(depth, residual, seed, width=64, n=128)\`: build the network of the briefing's shattered-gradients section on 128 inputs evenly spaced on $[-2, 2]$: input layer $\mathcal N(0, 1)$ weights and biases; \`depth\` hidden layers with He weights and biases $\mathcal N(0, 0.3^2)$; output weights $\mathcal N(0, 1/\text{width})$. A plain layer computes $h\leftarrow\operatorname{relu}(hW + b)$; a residual layer computes $h\leftarrow h + \frac1{\sqrt{\text{depth}}}(\operatorname{relu}(h)W + b)$. Return $d\,\text{output}/dx$ at each input, by backpropagation.
5. \`neighbour_correlation(g)\`: the correlation between \`g[:-1]\` and \`g[1:]\`.`,
starter:md`import numpy as np

def activation_stds(depth, width, init, act, seed, n=500):
    pass

def batchnorm_forward(x, gamma, beta, eps=1e-5):
    pass

def batchnorm_backward(dout, cache):
    pass

def layernorm_forward(x, gamma, beta, eps=1e-5):
    pass

def input_gradients(depth, residual, seed, width=64, n=128):
    pass

def neighbour_correlation(g):
    pass
`,
tests:md`import numpy as np
s = activation_stds(30, 256, "naive", "tanh", 0)
assert s[-1] < 1e-10, f"small random weights make tanh activations vanish: {s[-1]}"
s = activation_stds(30, 256, "xavier", "tanh", 0)
assert 0.05 < s[-1] < 1, f"Xavier keeps tanh activations alive: {s[-1]}"
r_x = activation_stds(30, 256, "xavier", "relu", 0)
r_h = activation_stds(30, 256, "he", "relu", 0)
assert r_x[-1] < 1e-3 * r_x[0], f"with ReLU, Xavier halves the second moment each layer: {r_x[0]} to {r_x[-1]}"
assert 0.2 < r_h[-1] / r_h[0] < 5, f"He initialisation preserves the ReLU signal: {r_h[0]} to {r_h[-1]}"
rng = np.random.default_rng(1)
x = 3 + 2 * rng.normal(size=(16, 5)); gamma = rng.normal(size=5); beta = rng.normal(size=5)
out, cache = batchnorm_forward(x, gamma, beta)
assert np.allclose(((out - beta) / gamma).mean(axis=0), 0, atol=1e-10) and np.allclose(((out - beta) / gamma).std(axis=0), 1, atol=1e-3), "batchnorm standardises each feature over the batch"
G = rng.normal(size=out.shape)
dx, dg, db = batchnorm_backward(G, cache)
def num(f, a, h=1e-6):
    g = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        e = np.zeros_like(a); e[i] = h
        g[i] = (f(a + e) - f(a - e)) / (2 * h)
    return g
assert np.allclose(dx, num(lambda v: np.sum(batchnorm_forward(v, gamma, beta)[0] * G), x), atol=1e-6), "batchnorm dx fails the finite-difference check"
assert np.allclose(dg, num(lambda v: np.sum(batchnorm_forward(x, v, beta)[0] * G), gamma), atol=1e-6), "dgamma"
assert np.allclose(db, G.sum(axis=0)), "dbeta"
assert np.allclose(dx.sum(axis=0), 0, atol=1e-10), "batchnorm's input gradient sums to zero over the batch: shifting the batch changes nothing"
y = layernorm_forward(x, np.ones(5), np.zeros(5))
assert np.allclose(y.mean(axis=1), 0, atol=1e-10) and np.allclose(y.std(axis=1), 1, atol=1e-3), "layernorm standardises each example over its features"
assert np.allclose(layernorm_forward(x[:1], np.ones(5), np.zeros(5)), y[:1]), "layernorm does not depend on the rest of the batch"
gp = input_gradients(3, False, 0)
assert gp.shape == (128,)
plain = np.mean([neighbour_correlation(input_gradients(100, False, s)) for s in range(6)])
res = np.mean([neighbour_correlation(input_gradients(100, True, s)) for s in range(6)])
assert plain < 0.7, f"at depth 100 the plain network's input gradients should look like noise (shattered): correlation {plain}"
assert res > 0.9, f"the residual network's gradients should stay smooth: correlation {res}"
print("all good")
`,
solution:md`import numpy as np

def activation_stds(depth, width, init, act, seed, n=500):
    rng = np.random.default_rng(seed)
    std = {"naive": 0.01, "xavier": np.sqrt(1 / width), "he": np.sqrt(2 / width)}[init]
    f = np.tanh if act == "tanh" else (lambda z: np.maximum(z, 0))
    h = rng.normal(size=(n, width))
    out = []
    for _ in range(depth):
        h = f(h @ rng.normal(0, std, (width, width)))
        out.append(float(h.std()))
    return out

def batchnorm_forward(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=0)
    var = x.var(axis=0)
    inv = 1 / np.sqrt(var + eps)
    xh = (x - mu) * inv
    return gamma * xh + beta, (xh, inv, gamma)

def batchnorm_backward(dout, cache):
    xh, inv, gamma = cache
    n = len(dout)
    dxh = dout * gamma
    dx = inv / n * (n * dxh - dxh.sum(axis=0) - xh * (dxh * xh).sum(axis=0))
    return dx, (dout * xh).sum(axis=0), dout.sum(axis=0)

def layernorm_forward(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta

def input_gradients(depth, residual, seed, width=64, n=128):
    rng = np.random.default_rng(seed)
    x = np.linspace(-2, 2, n)[:, None]
    Win = rng.normal(0, 1, (1, width)); b0 = rng.normal(0, 1, width)
    Ws = [rng.normal(0, np.sqrt(2 / width), (width, width)) for _ in range(depth)]
    bs = [rng.normal(0, 0.3, width) for _ in range(depth)]
    wout = rng.normal(0, np.sqrt(1 / width), (width, 1))
    a = 1 / np.sqrt(depth)
    h = x @ Win + b0
    masks = []
    for W, b in zip(Ws, bs):
        if residual:
            masks.append(h > 0)
            h = h + a * (np.maximum(h, 0) @ W + b)
        else:
            z = h @ W + b
            masks.append(z > 0)
            h = np.maximum(z, 0)
    g = np.ones((n, 1)) @ wout.T
    for W, m in zip(reversed(Ws), reversed(masks)):
        if residual:
            g = g + a * ((g @ W.T) * m)
        else:
            g = (g * m) @ W.T
    return (g @ Win.T)[:, 0]

def neighbour_correlation(g):
    return float(np.corrcoef(g[:-1], g[1:])[0, 1])
`}},
{id:"dl5",title:"Regularisation and generalisation in deep networks",
brief:md`
## The generalisation puzzle, revisited

A ResNet-50 has 25 million parameters and is trained on 1.3 million images until it classifies nearly all of them correctly. DE 303's theory says this should overfit badly, and Zhang et al. (2017) showed that such networks *can*: they fit random labels perfectly. Yet on real labels they generalise. Regularisation in deep learning is therefore less about restricting capacity than about steering training toward the solutions that generalise, from among the many that fit. Some regularisers are explicit (penalties, noise, augmented data); others are implicit in the optimiser itself.

## Weight decay, and why AdamW exists

The oldest regulariser is the $\ell_2$ penalty $\frac\lambda2\|\theta\|^2$ of ridge regression. With plain SGD, adding it to the loss is the same as shrinking the weights by a factor $(1 - \eta\lambda)$ before each gradient step, which is why it is called **weight decay**.

With Adam the two are not the same. An $\ell_2$ term added to the loss enters the gradient, and Adam divides the gradient by $\sqrt{\hat v}$: weights that have seen large gradients get *less* decay, and weights with tiny gradients get decayed by about $\eta$ per step whatever $\lambda$ is. Loshchilov and Hutter (2019) proposed **decoupled** weight decay:
$$\theta\leftarrow\theta - \eta\Big(\frac{\hat m}{\sqrt{\hat v} + \epsilon} + \lambda\theta\Big).$$
**AdamW** generalises better and makes $\lambda$ and $\eta$ easier to tune independently. It is the default optimiser for transformers, typically with $\lambda$ around 0.1, and with biases and normalisation parameters exempted.

:::check In the lab, a weight's loss gradient is always zero. What do AdamW and Adam-with-L2 do to it over 100 steps with $\eta = 10^{-3}$?
AdamW multiplies it by $(1 - \eta\lambda)^{100}$, a tiny shrinkage for $\lambda = 0.01$. Adam with L2 sees a gradient of $\lambda w$, normalises it to about $\pm1$, and moves the weight by about $\eta$ per step, 0.1 in total, whether $\lambda$ is $10^{-2}$ or $10^{-4}$. The penalty's strength has been normalised away.
:::

## Dropout

**Dropout** (Srivastava et al., 2014) sets each unit to zero with probability $p$ during training. In the "inverted" form every library uses, survivors are scaled by $1/(1 - p)$ so that expected activations are unchanged and nothing needs to change at test time. Dropout prevents units from **co-adapting**, relying on specific other units being present, and it approximately trains an exponentially large ensemble of subnetworks with shared weights, averaged at test time. For linear regression, dropout on the inputs is exactly a ridge penalty weighted by each feature's scale, as the proof exercise shows.

Dropout was essential for AlexNet's fully connected layers. It is less used now: large models trained for one epoch on huge datasets rarely overfit in the classical sense, and many recent LLMs use no dropout at all.

## Data augmentation

The most effective regulariser for vision is **data augmentation**: train on random crops, flips, colour jitter and so on, label unchanged. It encodes invariances you know the task has, multiplying the effective dataset. Stronger variants mix examples: **mixup** (Zhang et al., 2018) trains on convex combinations $\lambda x_i + (1 - \lambda)x_j$ with labels mixed in the same proportion, and **CutMix** pastes a patch of one image into another. In language modelling the analogous lever is simply more, and more diverse, data.

## Label smoothing

Cross-entropy with one-hot targets is minimised only as the true-class logit goes to infinity, so the network is pushed toward ever more extreme, overconfident outputs. **Label smoothing** (Szegedy et al., 2016) replaces the target by $(1 - \varepsilon)$ on the true class plus $\varepsilon/K$ spread uniformly. The optimal logits become finite, calibration usually improves, and representations of different classes become more tightly clustered (Müller et al., 2019). It is a small, cheap change used in many vision and translation models.

:::pitfall Label smoothing and distillation don't mix
Müller et al. found that teachers trained with label smoothing make worse teachers for knowledge distillation: the smoothing erases the information about which wrong classes are similar to the right one, which is exactly what distillation transfers (DE 404 and the Hadal zone return to distillation).
:::

## Early stopping and implicit regularisation

**Early stopping** monitors validation loss and keeps the best checkpoint. For least squares trained by gradient descent from zero, stopping after $t$ steps behaves much like ridge with $\lambda\approx1/(\eta t)$: the large-singular-value directions are fitted first, and the small ones, where noise lives, later.

More broadly, the optimiser is itself a regulariser. Gradient descent on an underdetermined linear problem converges to the **minimum-norm** solution (DE 303's double descent lab); on separable logistic regression it converges in direction to the **maximum-margin** separator (Soudry et al., 2018). Small batches and large learning rates bias SGD toward **flat** regions of the loss, and flat minima are associated with better generalisation (Keskar et al., 2017), though "flatness" depends on how you parameterise the network, and the link is debated.

:::example A regularisation checklist for a new problem
In roughly the order to try them: more data or augmentation; AdamW with weight decay around 0.05 to 0.1; early stopping on a validation set; dropout of 0.1 to 0.3 in the widest layers; label smoothing of 0.1 for classification. Change one at a time, with two seeds, and keep a log of what helped.
:::

## In the lab

You will implement inverted dropout with its backward pass, Adam with L2 and AdamW side by side (and test the difference the check above describes), label-smoothed cross-entropy with its gradient and finite optimum, patience-based early stopping, and mixup.
`,
read:[
{min:150,t:"Prince, Understanding Deep Learning, ch. 8–9 (measuring performance; regularisation)",u:"https://udlbook.github.io/udlbook/",req:true},
{min:150,t:"Goodfellow, Bengio and Courville, Deep Learning, ch. 7 (regularization for deep learning)",u:"https://www.deeplearningbook.org/",req:true},
{min:45,t:"Loshchilov and Hutter, Decoupled Weight Decay Regularization (2019)",u:"https://arxiv.org/abs/1711.05101",req:true},
{min:45,t:"Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov, Dropout: A Simple Way to Prevent Neural Networks from Overfitting (2014)",u:"https://jmlr.org/papers/v15/srivastava14a.html",req:true},
{min:30,t:"Müller, Kornblith and Hinton, When Does Label Smoothing Help? (2019)",u:"https://arxiv.org/abs/1906.02629",req:false},
{min:30,t:"Zhang, Cisse, Dauphin and Lopez-Paz, mixup: Beyond Empirical Risk Minimization (2018)",u:"https://arxiv.org/abs/1710.09412",req:false},
{min:45,t:"Keskar et al., On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima (2017)",u:"https://arxiv.org/abs/1609.04836",req:false}],
ex:[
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
lab:{title:"Lab: dropout, decoupled weight decay, label smoothing, early stopping and mixup",pkgs:["numpy"],
prompt:md`1. \`dropout_forward(x, p, rng, train=True)\`: inverted dropout returning \`(out, mask)\`, where \`mask\` already includes the $1/(1 - p)$ factor; at evaluation, return \`x\` and a mask of ones. \`dropout_backward(dout, mask)\`.
2. \`adam_l2_step(w, g, m, v, t, lr, wd, ...)\`: Adam with $\lambda w$ added to the gradient. \`adamw_step(w, g, m, v, t, lr, wd, ...)\`: Adam plus a separate decay term, $w\leftarrow w - \eta(\hat m/(\sqrt{\hat v} + \epsilon) + \lambda w)$. Both return \`(w, m, v)\`.
3. \`label_smoothing_ce(logits, y, eps)\`: the mean cross-entropy against smoothed targets, and its gradient.
4. \`early_stopping(val_losses, patience)\`: return \`(best_epoch, stop_epoch)\`, stopping at the first epoch that is \`patience\` epochs after the best so far.
5. \`mixup(x, y, alpha, rng)\`: draw $\lambda\sim\text{Beta}(\alpha, \alpha)$ and a permutation, and return \`(x_mixed, y_mixed, lam, perm)\`.`,
starter:md`import numpy as np

def dropout_forward(x, p, rng, train=True):
    pass

def dropout_backward(dout, mask):
    pass

def adam_l2_step(w, g, m, v, t, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
    pass

def adamw_step(w, g, m, v, t, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
    pass

def label_smoothing_ce(logits, y, eps):
    pass

def early_stopping(val_losses, patience):
    pass

def mixup(x, y, alpha, rng):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
x = np.ones((2000, 50))
out, mask = dropout_forward(x, 0.3, rng)
assert abs(np.mean(out == 0) - 0.3) < 0.01, "drop each unit with probability p"
assert abs(out.mean() - 1) < 0.02, "inverted dropout rescales by 1/(1-p), so the expected activation is unchanged"
assert np.array_equal(dropout_forward(x, 0.3, rng, train=False)[0], x), "no dropout at evaluation time"
G = rng.normal(size=x.shape)
assert np.array_equal(dropout_backward(G, mask), G * mask)
def decay(step, wd):
    w, m, v = np.array([1.0, -2.0]), np.zeros(2), np.zeros(2)
    for t in range(1, 101): w, m, v = step(w, np.zeros(2), m, v, t, 0.001, wd)
    return w
w = decay(adamw_step, 0.01)
assert np.allclose(w, np.array([1.0, -2.0]) * (1 - 0.001 * 0.01) ** 100), "AdamW: with zero loss gradient, weights shrink by exactly (1 - lr*wd) per step"
a, b = decay(adam_l2_step, 0.01), decay(adam_l2_step, 1e-4)
assert np.allclose(a, b, atol=1e-4) and np.allclose(np.abs(np.array([1.0, -2.0]) - a), 0.1, atol=0.002), "Adam + L2: the decay term is normalised away, so every weight moves about lr per step whatever wd is"
logits = rng.normal(size=(5, 4)); y = rng.integers(0, 4, 5)
L, g = label_smoothing_ce(logits, y, 0.1)
num = np.zeros_like(logits)
for i in np.ndindex(logits.shape):
    e = np.zeros_like(logits); e[i] = 1e-6
    num[i] = (label_smoothing_ce(logits + e, y, 0.1)[0] - label_smoothing_ce(logits - e, y, 0.1)[0]) / 2e-6
assert np.allclose(g, num, atol=1e-8), "label smoothing gradient"
q = 1 - 0.1 + 0.1 / 4; r = 0.1 / 4
opt = np.log(np.array([[q, r, r, r]]))
assert np.allclose(label_smoothing_ce(opt, np.array([0]), 0.1)[1], 0, atol=1e-12), "with smoothing, the optimal logits are finite: p = 1 - eps + eps/K on the true class"
assert abs(label_smoothing_ce(logits, y, 0.0)[0] - (-np.mean(np.log(np.exp(logits - logits.max(1, keepdims=True))[np.arange(5), y] / np.exp(logits - logits.max(1, keepdims=True)).sum(1))))) < 1e-12, "eps = 0 is ordinary cross-entropy"
assert early_stopping([5, 4, 3, 3.5, 3.2, 3.1, 3.3, 2.9], 3) == (2, 5), "stop once patience epochs pass without improvement"
assert early_stopping([5, 4, 3], 3) == (2, 2)
X = rng.normal(size=(8, 3)); Y = np.eye(4)[rng.integers(0, 4, 8)]
xm, ym, lam, perm = mixup(X, Y, 0.4, np.random.default_rng(1))
assert 0 <= lam <= 1 and np.allclose(xm, lam * X + (1 - lam) * X[perm]) and np.allclose(ym.sum(axis=1), 1), "mixup mixes inputs and labels with the same lambda"
print("all good")
`,
solution:md`import numpy as np

def dropout_forward(x, p, rng, train=True):
    if not train or p == 0:
        return x, np.ones_like(x)
    mask = (rng.random(x.shape) >= p) / (1 - p)
    return x * mask, mask

def dropout_backward(dout, mask):
    return dout * mask

def adam_l2_step(w, g, m, v, t, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
    g = g + wd * w
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    return w - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps), m, v

def adamw_step(w, g, m, v, t, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    return w - lr * ((m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps) + wd * w), m, v

def label_smoothing_ce(logits, y, eps):
    n, K = logits.shape
    T = np.full((n, K), eps / K)
    T[np.arange(n), y] += 1 - eps
    Z = logits - logits.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    return float(-(T * logP).sum() / n), (np.exp(logP) - T) / n

def early_stopping(val_losses, patience):
    best, best_i = np.inf, -1
    for i, l in enumerate(val_losses):
        if l < best:
            best, best_i = l, i
        elif i - best_i >= patience:
            return best_i, i
    return best_i, len(val_losses) - 1

def mixup(x, y, alpha, rng):
    lam = rng.beta(alpha, alpha)
    perm = rng.permutation(len(x))
    return lam * x + (1 - lam) * x[perm], lam * y + (1 - lam) * y[perm], lam, perm
`}},
{id:"dl6",title:"Convolutional networks",
brief:md`
## Why fully connected layers fail on images

A $224\times224$ colour image has 150,528 numbers. A fully connected layer to just 1,000 hidden units would need 150 million weights, and it would have to learn separately that an edge in the top-left corner means the same thing as an edge in the bottom-right. Images have structure that such a layer ignores:

- **Locality**: nearby pixels are strongly related, distant ones much less so.
- **Translation equivariance**: a cat is a cat wherever it appears, so the same feature detector should be applied everywhere.

A **convolutional layer** builds both in. Each output unit looks only at a small window of the input, the **kernel** (typically $3\times3$), and the same kernel weights are used at every position. The layer is still linear: its matrix is sparse (locality) with heavily repeated entries (weight sharing). Parameters drop from millions to $C_{\text{in}}C_{\text{out}}k^2$, independent of image size.

## The operation

For input $x$ with $C$ channels and a filter bank $w$ of shape $F\times C\times k\times k$,
$$y[f, i, j] = b_f + \sum_{c=0}^{C-1}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1}w[f, c, u, v]\;x[c, si + u - p, sj + v - p],$$
with stride $s$ and zero padding $p$. (Strictly this is cross-correlation; deep learning calls it convolution, and since the kernels are learned, the flip doesn't matter.) The output size along each axis is
$$\Big\lfloor\frac{n + 2p - k}s\Big\rfloor + 1.$$
"Same" padding $p = (k - 1)/2$ with stride 1 preserves the size; stride 2 halves it.

:::check A $3\times3$ convolution with stride 2 and padding 1 meets a $32\times32$ input. What size is the output, and how many parameters does it have if it maps 64 channels to 128?
$\lfloor(32 + 2 - 3)/2\rfloor + 1 = 16$, so $16\times16$. Parameters: $64\cdot128\cdot9 + 128 = 73{,}856$, the same whatever the image size.
:::

## im2col: convolution as matrix multiplication

Looping over output positions in Python is hopelessly slow. The standard trick, **im2col**, copies every input patch into a row of a matrix of shape $(N\cdot H_o\cdot W_o)\times(C\cdot k^2)$. The convolution then becomes a single matrix multiplication with the $F\times(Ck^2)$ reshaped filters, which BLAS libraries and GPUs execute at near-peak speed. The cost is memory: each input value is copied up to $k^2$ times. Production libraries also use FFT-based and Winograd algorithms, and cuDNN picks among them per layer.

The backward pass mirrors the forward. The filter gradient is $G^\top\cdot\text{cols}$, a single matrix product with the upstream gradient $G$; the input gradient multiplies $G$ by the filters to get patch gradients, then scatters each one back to the input positions it came from, **adding** where patches overlap (**col2im**). The input gradient is itself a convolution, with the kernel flipped: the "transposed convolution" that generative models use to upsample.

## Pooling and receptive fields

**Max pooling** takes the maximum over each $k\times k$ window, typically $2\times2$ with stride 2. It halves the resolution, keeps the strongest response, and makes the output slightly invariant to small shifts. Its gradient goes only to the position that achieved the maximum. Many modern networks replace pooling with strided convolutions and end with **global average pooling** over the whole map.

The **receptive field** of a unit is the region of the input that can affect it. Each $k\times k$ layer adds $(k - 1)\times$ the current **jump** (the product of all earlier strides). Two stacked $3\times3$ layers see $5\times5$ with $18C^2$ weights instead of $25C^2$, and three see $7\times7$; VGG (Simonyan and Zisserman, 2015) built entire networks from $3\times3$ layers on this principle. Strides and pooling grow the receptive field geometrically, so deep layers see the whole image.

:::pitfall Theoretical versus effective receptive field
The receptive field computed from kernel sizes is an upper bound. Luo et al. (2016) showed that the influence within it is roughly Gaussian and concentrated near the centre, so the **effective** receptive field is much smaller than the theoretical one. If your task needs global context, check that the network actually uses it.
:::

## Equivariance and invariance

Convolution commutes with translation (the proof exercise): shift the input and the feature maps shift the same way. That is **equivariance**. Pooling and global averaging then build **invariance**: the final prediction ignores where the object was. With strides, equivariance holds only for shifts by multiples of the stride, and small shifts can change a CNN's output surprisingly (Azulay and Weiss, 2019; Zhang, 2019). Other symmetries, such as rotation, are not built in at all; group-equivariant CNNs (Cohen and Welling, 2016) extend the idea to them.

:::example A short history in four networks
**LeNet-5** (LeCun et al., 1998) read cheques with two convolutional layers. **AlexNet** (Krizhevsky, Sutskever and Hinton, 2012) won ImageNet by a wide margin with five convolutional layers, ReLUs, dropout and two GPUs, and started the deep learning era. **VGG** (2014) went to 19 layers of $3\times3$ convolutions. **ResNet** (2015) went to 152 layers with residual connections and surpassed reported human-level top-5 error on ImageNet classification. DE 402 continues the story through vision transformers, which drop convolution's built-in assumptions and learn them from data instead.
:::

## In the lab

You will implement im2col, convolution as one matrix product, its full backward pass by col2im (checked against finite differences), max pooling with correct tie-breaking, and receptive-field arithmetic. The tests compare your convolution with a direct quadruple loop for several strides and paddings, and confirm translation equivariance.
`,
read:[
{min:150,t:"Prince, Understanding Deep Learning, ch. 10 (convolutional networks)",u:"https://udlbook.github.io/udlbook/",req:true},
{min:90,t:"Stanford CS231n, Convolutional Neural Networks: Architectures, Convolution / Pooling Layers",u:"https://cs231n.github.io/convolutional-networks/",req:true},
{min:45,t:"Dumoulin and Visin, A guide to convolution arithmetic for deep learning (2016)",u:"https://arxiv.org/abs/1603.07285",req:true},
{min:90,t:"LeCun, Bottou, Bengio and Haffner, Gradient-Based Learning Applied to Document Recognition (1998), sections I–II",u:"https://doi.org/10.1109/5.726791",req:false},
{min:45,t:"Krizhevsky, Sutskever and Hinton, ImageNet Classification with Deep Convolutional Neural Networks (2012)",u:"https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html",req:false},
{min:150,t:"Goodfellow, Bengio and Courville, Deep Learning, ch. 9 (convolutional networks)",u:"https://www.deeplearningbook.org/",req:false}],
ex:[
{t:"num",q:md`A $3\times3$ convolution with stride 2 and padding 1 is applied to a $32\times32$ input. What is the output's height?`,a:16,tol:0,why:md`$\lfloor(32 + 2 - 3)/2\rfloor + 1 = 16$.`},
{t:"num",q:md`How many parameters does a $3\times3$ convolution from 64 to 128 channels have, including biases?`,a:73856,tol:0,why:md`$64\cdot128\cdot9 + 128 = 73{,}856$. A fully connected layer between two $32\times32$ feature maps of these sizes would need about $8.6\times10^{10}$.`},
{t:"num",q:md`What is the receptive field of five stacked $3\times3$ convolutions with stride 1?`,a:11,tol:0,why:md`Each adds 2: $1 + 5\cdot2 = 11$.`},
{t:"mc",q:md`What two assumptions about images does a convolutional layer build in?`,o:["Locality (nearby pixels matter together) and translation equivariance (the same pattern means the same thing anywhere)","Rotation invariance and scale invariance","That pixels are independent","That every pixel interacts with every other"],a:0,why:md`Small kernels encode locality; sharing one kernel across positions encodes translation equivariance. Both slash the parameter count and are good priors for natural images.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A convolution layer is a linear map whose matrix is sparse and has shared entries","Max pooling gives a small amount of invariance to translation","Standard convolutions are equivariant to rotations","Two stacked 3×3 layers have the receptive field of one 5×5 layer, with fewer parameters","A 1×1 convolution mixes channels independently at each position"],a:[0,1,3,4],why:md`Two $3\times3$ layers cost $18C^2$ weights against $25C^2$, and add a nonlinearity. Rotation equivariance requires special constructions (group-equivariant CNNs).`},
{t:"proof",q:md`Let $(x\star w)[i] = \sum_kx[i + k]w[k]$ be one-dimensional cross-correlation on infinite (or circular) signals, and $(T_sx)[i] = x[i - s]$ a shift. Prove that $(T_sx)\star w = T_s(x\star w)$.`,sol:md`For every $i$,
$$\big((T_sx)\star w\big)[i] = \sum_k(T_sx)[i + k]w[k] = \sum_kx[i + k - s]w[k] = (x\star w)[i - s] = \big(T_s(x\star w)\big)[i].$$
So shifting then convolving equals convolving then shifting: convolution is **equivariant** to translation. With stride $r > 1$, this holds only for shifts that are multiples of $r$, which is one reason strided networks are less shift-invariant than often assumed (Zhang, 2019, "Making Convolutional Networks Shift-Invariant Again"). ∎`}
],
lab:{title:"Lab: convolution by im2col, its backward pass, and max pooling",pkgs:["numpy"],
prompt:md`Arrays are \`(N, C, H, W)\`; filters are \`(F, C, kh, kw)\`. As in every deep learning library, "convolution" means cross-correlation.

1. \`out_size(n, k, stride, pad)\` and \`im2col(x, kh, kw, stride, pad)\`: an \`(N * Ho * Wo, C * kh * kw)\` matrix whose rows are the flattened patches, ordered by image, then output row, then output column. Loop over the $k_h k_w$ kernel offsets, not over output positions.
2. \`conv2d(x, w, b, stride=1, pad=0)\`: one matrix multiplication on the im2col matrix. Return \`(out, cache)\`.
3. \`conv2d_backward(dout, cache)\`: \`(dx, dw, db)\`. For \`dx\`, scatter the patch gradients back (col2im), adding where patches overlap.
4. \`maxpool2d(x, k)\` with stride \`k\`, returning \`(out, cache)\`, and \`maxpool2d_backward(dout, cache)\`, which sends each gradient to one maximum per window (the first, if there are ties).
5. \`receptive_field(layers)\`: the receptive field of a stack of \`(kernel, stride)\` layers.`,
starter:md`import numpy as np

def out_size(n, k, stride, pad):
    pass

def im2col(x, kh, kw, stride, pad):
    pass

def conv2d(x, w, b, stride=1, pad=0):
    pass

def conv2d_backward(dout, cache):
    pass

def maxpool2d(x, k):
    pass

def maxpool2d_backward(dout, cache):
    pass

def receptive_field(layers):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
def ref(x, w, b, s, p):
    N, C, H, W = x.shape; F, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    Ho, Wo = (H + 2 * p - kh) // s + 1, (W + 2 * p - kw) // s + 1
    o = np.zeros((N, F, Ho, Wo))
    for n in range(N):
        for f in range(F):
            for i in range(Ho):
                for j in range(Wo):
                    o[n, f, i, j] = np.sum(xp[n, :, i * s:i * s + kh, j * s:j * s + kw] * w[f]) + b[f]
    return o
for (s, p) in [(1, 0), (1, 1), (2, 1), (2, 0)]:
    x = rng.normal(size=(2, 3, 7, 6)); w = rng.normal(size=(4, 3, 3, 3)); b = rng.normal(size=4)
    assert np.allclose(conv2d(x, w, b, s, p)[0], ref(x, w, b, s, p)), f"conv2d with stride {s} and padding {p}"
assert im2col(np.arange(16.0).reshape(1, 1, 4, 4), 2, 2, 2, 0).tolist() == [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]], "im2col row order: positions row by row, each row holding (channel, kh, kw)"
x = rng.normal(size=(2, 2, 5, 5)); w = rng.normal(size=(3, 2, 3, 3)); b = rng.normal(size=3)
out, cache = conv2d(x, w, b, 2, 1)
G = rng.normal(size=out.shape)
dx, dw, db = conv2d_backward(G, cache)
def num(f, a, h=1e-6):
    g = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        e = np.zeros_like(a); e[i] = h
        g[i] = (f(a + e) - f(a - e)) / (2 * h)
    return g
assert np.allclose(dx, num(lambda v: np.sum(conv2d(v, w, b, 2, 1)[0] * G), x), atol=1e-6), "conv dx"
assert np.allclose(dw, num(lambda v: np.sum(conv2d(x, v, b, 2, 1)[0] * G), w), atol=1e-6), "conv dw"
assert np.allclose(db, G.sum(axis=(0, 2, 3))), "conv db"
img = np.zeros((1, 1, 12, 12)); img[0, 0, 3:6, 2:5] = rng.normal(size=(3, 3))
sh = np.roll(img, (2, 3), axis=(2, 3))
k = rng.normal(size=(2, 1, 3, 3))
o1, o2 = conv2d(img, k, np.zeros(2), 1, 1)[0], conv2d(sh, k, np.zeros(2), 1, 1)[0]
assert np.allclose(np.roll(o1, (2, 3), axis=(2, 3)), o2), "convolution is translation-equivariant: shift the input, the output shifts the same way"
x = rng.normal(size=(2, 3, 6, 6))
o, c = maxpool2d(x, 2)
assert o.shape == (2, 3, 3, 3) and o[1, 2, 1, 2] == x[1, 2, 2:4, 4:6].max()
G = rng.normal(size=o.shape)
assert np.allclose(maxpool2d_backward(G, c), num(lambda v: np.sum(maxpool2d(v, 2)[0] * G), x), atol=1e-6), "maxpool backward routes the gradient to the max"
t = np.zeros((1, 1, 2, 2)); t[0, 0] = [[1, 1], [0, 0]]
dt = maxpool2d_backward(np.ones((1, 1, 1, 1)), maxpool2d(t, 2)[1])
assert dt.sum() == 1, "with ties, send the gradient to one maximum only"
assert receptive_field([(3, 1)] * 3) == 7, "three 3x3 convolutions see 7x7, like one 7x7 with fewer parameters"
assert receptive_field([(3, 1), (3, 1), (2, 2), (3, 1), (3, 1), (2, 2)]) == 16
assert receptive_field([(7, 2), (3, 2)] + [(3, 1)] * 4) == 43
print("all good")
`,
solution:md`import numpy as np

def out_size(n, k, stride, pad):
    return (n + 2 * pad - k) // stride + 1

def im2col(x, kh, kw, stride, pad):
    N, C, H, W = x.shape
    Ho, Wo = out_size(H, kh, stride, pad), out_size(W, kw, stride, pad)
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols = np.empty((N, Ho, Wo, C, kh, kw))
    for i in range(kh):
        for j in range(kw):
            cols[:, :, :, :, i, j] = xp[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride].transpose(0, 2, 3, 1)
    return cols.reshape(N * Ho * Wo, C * kh * kw)

def conv2d(x, w, b, stride=1, pad=0):
    N, C, H, W = x.shape
    F, _, kh, kw = w.shape
    Ho, Wo = out_size(H, kh, stride, pad), out_size(W, kw, stride, pad)
    cols = im2col(x, kh, kw, stride, pad)
    out = (cols @ w.reshape(F, -1).T + b).reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)
    return out, (x.shape, cols, w, stride, pad)

def conv2d_backward(dout, cache):
    (N, C, H, W), cols, w, stride, pad = cache
    F, _, kh, kw = w.shape
    Ho, Wo = dout.shape[2], dout.shape[3]
    d = dout.transpose(0, 2, 3, 1).reshape(-1, F)
    dw = (d.T @ cols).reshape(w.shape)
    db = d.sum(axis=0)
    dcols = (d @ w.reshape(F, -1)).reshape(N, Ho, Wo, C, kh, kw)
    dxp = np.zeros((N, C, H + 2 * pad, W + 2 * pad))
    for i in range(kh):
        for j in range(kw):
            dxp[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, pad:pad + H, pad:pad + W], dw, db

def maxpool2d(x, k):
    N, C, H, W = x.shape
    r = x[:, :, :H - H % k, :W - W % k].reshape(N, C, H // k, k, W // k, k)
    out = r.max(axis=(3, 5))
    return out, (x.shape, r, out, k)

def maxpool2d_backward(dout, cache):
    shape, r, out, k = cache
    N, C, H, W = shape
    m = (r == out[:, :, :, None, :, None])
    first = m.reshape(N, C, H // k, k, W // k, k).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H // k, W // k, k * k)
    first = (np.cumsum(first, axis=-1) == 1) & first
    first = first.reshape(N, C, H // k, W // k, k, k).transpose(0, 1, 2, 4, 3, 5)
    dx = np.zeros(shape)
    dx[:, :, :H - H % k, :W - W % k] = (first * dout[:, :, :, None, :, None]).reshape(N, C, H - H % k, W - W % k)
    return dx

def receptive_field(layers):
    rf, jump = 1, 1
    for k, s in layers:
        rf += (k - 1) * jump
        jump *= s
    return rf
`}},
{id:"dl7",title:"Scale: loss landscapes, batch size and scaling laws",
brief:md`
## The bitter lesson

Sutton's 2019 essay "The Bitter Lesson" draws a conclusion from seventy years of AI research: methods that exploit ever more computation, chiefly search and learning, eventually beat methods that encode human knowledge, and by a large margin. Chess, Go, speech recognition and computer vision all followed this pattern. The last decade of deep learning made it quantitative. Loss falls **predictably** as models, data and compute grow, following power laws over many orders of magnitude. That predictability is why organisations spend hundreds of millions of dollars on a single training run: they can forecast the result from small experiments.

## Counting compute

For a dense transformer with $N$ parameters trained on $D$ tokens, training costs about
$$C\approx6ND\ \text{floating-point operations}.$$
The forward pass costs about $2N$ per token (one multiply and one add per parameter), and the backward pass about twice that, since it computes gradients with respect to both activations and weights. Training a 70-billion-parameter model on 1.4 trillion tokens takes about $5.9\times10^{23}$ FLOPs. A modern accelerator sustains perhaps $4\times10^{14}$ useful FLOP/s, so that is about 47 accelerator-years: spread over a few thousand chips, a matter of weeks once communication and failures are accounted for. (This approximation ignores attention's cost, which matters for long contexts.)

## Scaling laws

**Kaplan et al. (2020)** trained hundreds of language models and found that test loss follows power laws in each resource when the others are not limiting:
$$L(N)\approx\Big(\frac{N_c}N\Big)^{\alpha_N},\qquad L(D)\approx\Big(\frac{D_c}D\Big)^{\alpha_D},\qquad L(C)\approx\Big(\frac{C_c}C\Big)^{\alpha_C},$$
with small exponents (around 0.05 to 0.1 for $N$ and $D$ in their parameterisation). Architecture details such as depth versus width mattered little at fixed $N$. Hestness et al. (2017) had seen similar power laws across translation, speech and vision.

**Hoffmann et al. (2022)**, the "Chinchilla" paper, fitted a joint form with an irreducible term,
$$L(N, D) = E + \frac A{N^\alpha} + \frac B{D^\beta},$$
and asked: for a fixed compute budget $C = 6ND$, how should it be split? The proof exercise shows the optimum balances the marginal returns, giving $N_{\text{opt}}\propto C^{\beta/(\alpha+\beta)}$. With their estimates ($\alpha\approx0.34$, $\beta\approx0.28$), and two other fitting methods, they concluded that parameters and tokens should grow roughly **equally**, about **20 tokens per parameter**. Many earlier models were badly undertrained: the 280-billion-parameter Gopher was beaten by the 70-billion-parameter Chinchilla trained on four times as many tokens with the same compute.

:::check Why does $E$ matter when fitting a scaling law?
$E$ estimates the entropy of the data itself: the loss of a perfect model, which no scale can beat. Fitting a pure power law to losses that are approaching $E$ makes the curve look flatter than it is, so the fitted exponent is badly underestimated. The lab demonstrates this, then fits $E$ explicitly.
:::

:::pitfall Scaling-law fits are fragile
Kaplan et al.'s recommendation to grow parameters much faster than data came largely from using one learning-rate schedule length for every run, which undertrained the runs with more data. Besiroglu et al. (2024) tried to replicate Chinchilla's third fitting method from its published data and found the reported parameters inconsistent with it, though their corrected fit supports the 20-tokens rule. Exponents depend on data, architecture, tokenizer and fitting procedure. Treat any published constants as estimates with wide error bars.
:::

## Beyond compute-optimal

Compute-optimal training minimises the cost of *training* to a given loss. But a model that will serve billions of requests should be cheaper to *run*, which means smaller. Llama 3's 8-billion-parameter model was trained on about 15 trillion tokens, roughly 1,900 tokens per parameter, nearly a hundred times past the Chinchilla ratio, and kept improving. Data, not compute, is increasingly the binding constraint: estimates of the stock of high-quality public text suggest it may be exhausted within a few years at current growth rates, which drives work on data filtering, synthetic data and repeated epochs (Muennighoff et al., 2023, found up to about four epochs are nearly as good as fresh data).

## Batch size and the gradient noise scale

How large can the batch be before it stops helping? McCandlish et al. (2018) modelled each SGD step as making progress proportional to the true gradient minus a noise penalty. The key quantity is the **gradient noise scale**
$$B_{\text{simple}} = \frac{\operatorname{tr}(\Sigma)}{\|G\|^2},$$
where $G$ is the true gradient and $\Sigma$ the covariance of per-example gradients. Below roughly $B_{\text{simple}}$, doubling the batch nearly halves the number of steps; well above it, larger batches waste compute. The noise scale grows as the loss falls (gradients shrink while noise doesn't), which is why large runs often increase the batch size during training.

## The loss landscape

What do these optimisation problems look like? Li et al. (2018) plotted loss along random, filter-normalised directions: residual networks have smooth, nearly convex-looking basins, while deep plain networks are chaotic. Full-batch gradient descent on neural networks shows the **edge of stability** phenomenon (Cohen et al., 2021): the sharpness of the loss rises until it reaches $2/\eta$, the stability limit of gradient descent, and then hovers there, while the loss still decreases. Classical optimisation theory, which assumes a step well below that limit, doesn't describe what actually happens.

:::example Predicting a big run from small ones
GPT-4's technical report (OpenAI, 2023) showed the final loss of the full model predicted accurately by a power law fitted to runs using up to 10,000 times less compute. Predicting specific *capabilities* is harder. Benchmark scores can jump abruptly with scale, although Schaeffer et al. (2023) argue that many apparent "emergent" jumps are artefacts of discontinuous metrics such as exact-match accuracy, and vanish under smoother ones.
:::

## In the lab

You will compute training FLOPs, fit power laws in log-log space with and without an irreducible floor, derive compute-optimal model and data sizes and check them numerically, and estimate the gradient noise scale from per-example gradients.
`,
read:[
{min:60,t:"Kaplan et al., Scaling Laws for Neural Language Models (2020)",u:"https://arxiv.org/abs/2001.08361",req:true},
{min:60,t:"Hoffmann et al., Training Compute-Optimal Large Language Models (2022)",u:"https://arxiv.org/abs/2203.15556",req:true},
{min:45,t:"McCandlish, Kaplan, Amodei and the OpenAI Dota Team, An Empirical Model of Large-Batch Training (2018)",u:"https://arxiv.org/abs/1812.06162",req:true},
{min:30,t:"Sutton, The Bitter Lesson (2019)",u:"http://www.incompleteideas.net/IncIdeas/BitterLesson.html",req:true},
{min:45,t:"Li, Xu, Taylor, Studer and Goldstein, Visualizing the Loss Landscape of Neural Nets (2018)",u:"https://arxiv.org/abs/1712.09913",req:false},
{min:30,t:"Besiroglu, Erdil, Barnett and You, Chinchilla Scaling: A replication attempt (2024)",u:"https://arxiv.org/abs/2404.10102",req:false},
{min:45,t:"Hestness et al., Deep Learning Scaling is Predictable, Empirically (2017)",u:"https://arxiv.org/abs/1712.00409",req:false}],
ex:[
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
lab:{title:"Lab: fitting scaling laws, compute-optimal allocation and the gradient noise scale",pkgs:["numpy"],
prompt:md`1. \`train_flops(N, D)\`: the $6ND$ approximation.
2. \`fit_power_law(x, y)\`: fit $y = ax^{-b}$ by least squares in log-log space. Return \`(a, b)\`.
3. \`fit_with_floor(x, y, E_grid)\`: fit $y = E + ax^{-b}$ by trying each $E$ in \`E_grid\` (skipping any that make $y - E\le0$), fitting the power law to $y - E$, and keeping the $E$ with the smallest squared error in $\log y$. Return \`(E, a, b)\`.
4. \`chinchilla_optimal(C, A, B, alpha, beta)\`: the compute-optimal \`(N, D)\` from the proof exercise.
5. \`gradient_noise_scale(grads)\`: given per-example gradients as rows, return $B_{\text{simple}} = \operatorname{tr}(\Sigma)/\|G\|^2$, with $G$ the mean gradient and $\Sigma$ the per-example covariance (unbiased).`,
starter:md`import numpy as np

def train_flops(N, D):
    pass

def fit_power_law(x, y):
    pass

def fit_with_floor(x, y, E_grid):
    pass

def chinchilla_optimal(C, A, B, alpha, beta):
    pass

def gradient_noise_scale(grads):
    pass
`,
tests:md`import numpy as np
assert abs(train_flops(70e9, 1.4e12) - 5.88e23) < 1e15, "about 6 FLOPs per parameter per token: 2 forward, 4 backward"
x = np.logspace(6, 10, 20)
a, b = fit_power_law(x, 3e3 * x ** -0.3)
assert abs(a - 3e3) < 1e-6 * 3e3 and abs(b - 0.3) < 1e-9, "fit a straight line in log-log space"
rng = np.random.default_rng(0)
y = 1.7 + 400 * x ** -0.34
y = y * np.exp(0.005 * rng.normal(size=len(x)))
E, a2, b2 = fit_with_floor(x, y, np.linspace(0, 1.9, 191))
assert abs(E - 1.7) < 0.1 and abs(b2 - 0.34) < 0.05, f"recover the irreducible loss and the exponent: {E}, {b2}"
a3, b3 = fit_power_law(x, y)
assert b3 < 0.2, "ignoring the floor badly underestimates the exponent"
A, B, al, be = 406.4, 410.7, 0.34, 0.28
C = 5.76e23
N, D = chinchilla_optimal(C, A, B, al, be)
assert abs(6 * N * D - C) < 1e-6 * C, "spend exactly the compute budget"
L = lambda n: A / n ** al + B / (C / (6 * n)) ** be
assert L(N) <= min(L(0.8 * N), L(1.25 * N)), "the returned N should minimise the loss at fixed compute"
N2, D2 = chinchilla_optimal(100 * C, A, B, al, be)
assert abs(np.log(N2 / N) / np.log(100) - be / (al + be)) < 1e-9, "optimal N grows like C^(beta / (alpha + beta))"
Ns, Ds = chinchilla_optimal(1e22, 1.0, 1.0, 0.3, 0.3)
assert abs(Ns - Ds) < 1e-6 * Ns, "with symmetric exponents and constants, parameters and tokens grow equally"
d = 50
G = rng.normal(size=d); G *= 1 / np.linalg.norm(G)
g = G + 2.0 * rng.normal(size=(20000, d))
B_s = gradient_noise_scale(g)
assert abs(B_s - d * 4.0) / (d * 4.0) < 0.1, f"tr(Sigma)/|G|^2 should be about d*sigma^2/|G|^2 = 200: {B_s}"
print("all good")
`,
solution:md`import numpy as np

def train_flops(N, D):
    return 6.0 * N * D

def fit_power_law(x, y):
    A = np.c_[np.ones(len(x)), np.log(x)]
    c, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    return float(np.exp(c[0])), float(-c[1])

def fit_with_floor(x, y, E_grid):
    best = None
    for E in E_grid:
        r = y - E
        if np.any(r <= 0):
            continue
        a, b = fit_power_law(x, r)
        err = np.sum((np.log(E + a * x ** (-b)) - np.log(y)) ** 2)
        if best is None or err < best[0]:
            best = (err, float(E), a, b)
    return best[1:]

def chinchilla_optimal(C, A, B, alpha, beta):
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N = G * (C / 6) ** (beta / (alpha + beta))
    return float(N), float(C / (6 * N))

def gradient_noise_scale(grads):
    G = grads.mean(axis=0)
    tr = np.sum(grads.var(axis=0, ddof=1))
    return float(tr / (G @ G))
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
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
]},
project:{hours:22,title:"A deep learning framework from scratch",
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
});
