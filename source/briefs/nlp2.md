## Sequences need memory

Language, speech, music, sensor streams and DNA are **sequences**: their meaning depends on order, and their length varies. A feed-forward network takes a fixed-size input. A window of the last $k$ tokens (the neural $n$-gram model of module 5) helps, but no fixed $k$ is enough for "The keys to the cabinet in the hall *are* on the table", where the verb agrees with a noun six words back.

A **recurrent neural network** reads one element at a time and carries a hidden state forward:
$$h_t = \tanh(x_tW_x + h_{t-1}W_h + b).$$
The same weights are used at every step, so the network handles any length, and $h_t$ can in principle summarise everything seen so far. Outputs can be read at every step (tagging, language modelling) or only at the end (classification). Unrolled over $T$ steps, an RNN is a $T$-layer feed-forward network with shared weights, and that view explains both how to train it and why that is hard.

## Backpropagation through time

Training an unrolled RNN is ordinary backpropagation on the unrolled graph, called **backpropagation through time** (BPTT). Going backwards from the last step, the gradient reaching $h_t$ has two sources: the loss at step $t$ directly, and the gradient flowing back from $h_{t+1}$. Because the weights are shared, their gradient is the **sum** of contributions from every time step. Memory grows with $T$, since all hidden states must be stored, so long sequences are trained with **truncated BPTT**: forward through the whole stream, but backpropagate only through windows of, say, 100 steps.

:::check In BPTT, why is $\partial L/\partial W_h$ a sum over time steps?
$W_h$ is used at every step. By the multivariable chain rule, the total derivative sums the contribution of each use, exactly as a node used twice in an autodiff graph accumulates its gradient (DE 401 module 2).
:::

## Vanishing and exploding gradients

The gradient from step $T$ back to step $t$ passes through the product of Jacobians
$$\frac{\partial h_T}{\partial h_t} = \prod_{s=t+1}^T\operatorname{diag}\big(1 - h_s^2\big)W_h^\top.$$
For a linear RNN this is just a power of $W_h$ (the proof exercise). If the largest singular value is below 1, the product shrinks exponentially: **vanishing gradients**, and the network cannot learn dependencies more than a few dozen steps long. If it is above 1, the product can grow exponentially: **exploding gradients**, and one bad step destroys training. Bengio, Simard and Frasconi (1994) identified the problem; Pascanu et al. (2013) analysed it geometrically.

Exploding gradients have a simple fix: **gradient clipping**. If the global gradient norm exceeds a threshold, rescale the whole gradient to that norm, preserving its direction. Every large model is trained with it to this day. Vanishing gradients need an architectural fix.

## LSTMs: a protected memory

The **long short-term memory** (Hochreiter and Schmidhuber, 1997, with the forget gate added by Gers et al., 2000) adds a **cell state** $c_t$ alongside $h_t$, updated additively and controlled by three sigmoid **gates**:
$$\begin{aligned}
i_t, f_t, o_t &= \sigma(\cdot),\ \sigma(\cdot),\ \sigma(\cdot)\quad\text{(input, forget, output gates)},\qquad g_t = \tanh(\cdot),\\
c_t &= f_t\odot c_{t-1} + i_t\odot g_t,\qquad h_t = o_t\odot\tanh(c_t),
\end{aligned}$$
where each $(\cdot)$ is an affine function of $[x_t, h_{t-1}]$. Along the cell path, $\partial c_t/\partial c_{t-1} = \operatorname{diag}(f_t)$, with no weight matrix and no squashing. When the forget gate is near 1 and the input gate near 0, the cell carries information unchanged for hundreds of steps: the "constant error carousel". Initialising the forget-gate bias to about 1 or 2 is a standard trick to start in that regime.

The **GRU** (Cho et al., 2014) merges the cell and hidden state and uses two gates, update and reset, with similar performance and fewer parameters.

:::pitfall Gates are not magic
LSTMs extend the usable memory from tens to hundreds of steps, not to thousands. Gradients still decay when gates are below 1, and in practice LSTM language models make little use of context beyond about 200 tokens (Khandelwal et al., 2018). The architecture that removed the limit, by letting every position read every other directly, is the transformer.
:::

## What recurrent networks did

From about 2014 to 2018, LSTMs were the state of the art in almost every sequence task: speech recognition, handwriting recognition, machine translation (module 3) and language modelling. Karpathy's essay shows a character-level LSTM learning to write plausible Shakespeare, LaTeX and C code, and finding individual cells that track quotes or line length. Linzen et al. (2016) showed LSTMs could learn subject–verb agreement across intervening nouns, evidence that they learn some syntax without being told.

Their weakness was speed: step $t$ cannot be computed before step $t - 1$, so training on a GPU cannot parallelise across time. Transformers (DE 404) parallelise over the whole sequence. Recently, **state-space models** and linear recurrences such as Mamba and RWKV have brought recurrence back, designed so that training *can* parallelise (with a scan) while inference keeps the RNN's constant memory per step.

:::example Bidirectional and stacked RNNs
For tasks where the whole input is available, such as tagging or encoding a sentence for translation, run one RNN left to right and another right to left, and concatenate their states, so each position sees both its past and future context. Stack two to four such layers, each reading the previous layer's states. ELMo (module 5) was a two-layer bidirectional LSTM language model whose states served as contextual word vectors.
:::

## In the lab

You will implement an RNN's forward pass and full backpropagation through time (checked by finite differences for every parameter and the initial state), use it to watch gradients vanish over 60 steps, implement an LSTM cell and verify that it can hold a value for 100 steps, and write global-norm gradient clipping.
