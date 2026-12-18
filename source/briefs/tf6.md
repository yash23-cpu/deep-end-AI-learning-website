## Two ways to break the dense transformer's bargain

A dense transformer spends the same compute on every token, using every parameter, and its attention costs grow quadratically with context. This module covers the two most important departures. **Mixture-of-experts** models decouple parameter count from compute per token. **Linear-time sequence models** replace attention's growing cache with a fixed-size recurrent state that can still be trained in parallel.

## Mixture of experts

The idea is old (Jacobs, Jordan, Nowlan and Hinton, 1991): many specialist networks plus a **gating** network that decides which to use. Shazeer et al. (2017) made it work at scale by making the gate *sparse*. In a transformer MoE layer, the MLP is replaced by $E$ expert MLPs and a **router** $W_g$. For each token, the router computes logits $xW_g$, selects the top $k$ experts, and the output is their weighted sum:
$$y = \sum_{i\in\operatorname{TopK}(x)}g_i(x)\,\operatorname{Expert}_i(x),$$
with weights $g_i$ from a softmax over the selected logits (Mixtral) or over all of them (Switch). Parameters grow with $E$, but each token pays only for $k$ experts. Mixtral 8x7B has about 47 billion parameters but about 13 billion active per token; DeepSeek-V3 has 671 billion with 37 billion active.

The **Switch Transformer** (Fedus, Zoph and Shazeer, 2022) showed that $k = 1$ works, simplifying routing and communication, and that at a fixed compute budget, sparse models reach a given loss several times faster than dense ones.

## Keeping the experts busy

Routing is learned, and left alone it collapses: experts that happen to be chosen early get more gradient, improve, and get chosen more, while others starve. Switch adds an **auxiliary load-balancing loss**
$$\mathcal L_{\text{aux}} = E\sum_{i=1}^Ef_iP_i,$$
where $f_i$ is the fraction of tokens routed to expert $i$ and $P_i$ the mean router probability for it. It equals 1 under perfectly uniform routing and grows as routing concentrates. Because $f_i$ is not differentiable, the gradient flows through $P_i$, nudging the router toward balance.

Hardware adds a constraint. Experts live on different devices and process fixed-size buffers, so each expert has a **capacity** of $c\cdot N/E$ tokens for capacity factor $c$ (typically 1 to 1.25). Tokens routed to a full expert are **dropped**: they skip the MLP and pass through on the residual connection only.

DeepSeek-V3 replaced most of the auxiliary loss with a per-expert **bias** added to the routing scores for selection only, adjusted after each step to push load toward balance. This avoids the auxiliary loss distorting the main objective. It also uses many small **fine-grained** experts plus a **shared** expert that every token uses, so common knowledge need not be duplicated across experts.

:::check Why is an MoE model cheap to compute but expensive to serve?
Compute per token scales with the active parameters, but every expert must be held in memory, and at small batch sizes each step may touch most of them. MoE trades memory capacity and communication for FLOPs.
:::

## Recurrence that trains in parallel

An RNN carries a fixed-size state, so generation costs the same per token however long the context: no growing cache. Its problem, as DE 403 showed, is training: $h_t$ depends on $h_{t-1}$ through a nonlinearity, so the sequence must be processed step by step.

**Linear** recurrences escape this. Consider $h_t = a_th_{t-1} + b_t$. Each step is the affine map $h\mapsto a_th + b_t$, and composing affine maps gives another affine map:
$$(a_1, b_1)\circ(a_2, b_2) = (a_1a_2,\ a_2b_1 + b_2).$$
This operator is associative, so all prefixes $h_1, \ldots, h_T$ can be computed by a **parallel prefix scan** in $O(\log T)$ rounds (Blelloch, 1990). The Hillis–Steele version in the lab combines each element with the one $2^r$ positions back in round $r$: simple, and $O(T\log T)$ work. Blelloch's work-efficient version does $O(T)$ work in two sweeps.

## Linear attention and state-space models

Katharopoulos et al. (2020) noticed that removing the softmax from attention, $o_t = \sum_{s\le t}(\phi(q_t)^\top\phi(k_s))v_s$, lets the sum be carried as a $d\times d$ matrix state $S_t = S_{t-1} + \phi(k_t)v_t^\top$, a linear recurrence. **Transformers are RNNs**, in their title's words. Quality lagged softmax attention, mainly because a fixed-size state cannot store everything, and nothing is ever forgotten.

**Structured state-space models** came from signal processing. S4 (Gu, Goel and Ré, 2022) discretised a continuous linear system $\dot h = Ah + Bx$, $y = Ch$ with a carefully structured $A$, and handled very long sequences. But its dynamics were **time-invariant**: the same $A$ and $B$ at every step, so it could not decide, based on content, what to remember. **Mamba** (Gu and Dao, 2023) made $B$, $C$ and the step size functions of the input (a **selective** SSM), so the model can choose to forget or retain. That breaks the convolution trick S4 used for training, and Mamba instead uses a hardware-aware parallel scan. Mamba-2 (Dao and Gu, 2024) showed that a restricted selective SSM is equivalent to a form of masked linear attention, unifying the two lines.

:::example Hybrids
Pure linear-time models still trail transformers on tasks that need precise retrieval from a long context, such as copying, because a fixed state must compress what attention can look up exactly. Several production models therefore interleave a few attention layers with many Mamba or linear-attention layers, keeping most of the memory savings and most of the retrieval ability. Jamba and several 2025 open models follow this pattern.
:::

:::pitfall Associativity is the whole game
A parallel scan is correct only if the combining operator is associative. An LSTM step, with its sigmoid gates applied to the previous state, has no such operator, and no clever kernel can parallelise it exactly over time.
:::

## What the lab builds

You implement top-$k$ routing with renormalised weights, the Switch load-balancing loss, capacity-limited dispatch with dropping, and a full MoE forward pass. Then you write the sequential linear recurrence and a Hillis–Steele parallel scan that matches it in $\lceil\log_2T\rceil$ rounds.
