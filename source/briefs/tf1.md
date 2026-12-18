## From attention-as-add-on to attention-only

DE 403 ended with recurrent encoders and decoders that used attention to look back at the source. Vaswani et al. (2017) asked what happens if the recurrence is removed entirely and attention does all the work. The answer, the **transformer**, trained far faster because every position in a sequence is processed in parallel, and it scaled better than anything before it. Almost every frontier model since, for language, images, audio, proteins and code, is a transformer or a close variant. This module specifies the modern decoder-only block precisely enough that you could implement it from memory, which the lab then asks you to do.

## Scaled dot-product attention

Each token's vector $x_t\in\mathbb R^d$ is projected three ways: a **query** $q_t = W_Q^\top x_t$, a **key** $k_t = W_K^\top x_t$ and a **value** $v_t = W_V^\top x_t$. Stacking tokens as rows of $X$:
$$\operatorname{Attn}(X) = \operatorname{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}} + M\Big)V,$$
where the softmax runs along each row and $M$ is the **causal mask**: 0 on and below the diagonal, $-\infty$ above it, so position $t$ only mixes information from positions $\le t$. The output for token $t$ is a weighted average of value vectors, with weights given by how well $q_t$ matches each $k_s$. The $\sqrt{d_k}$ keeps the logits' variance near 1 when entries of $q$ and $k$ have unit variance, so the softmax does not saturate.

Attention is a *content-addressable memory* (a store retrieved by similarity rather than by address), the same idea as a Hopfield network or a key–value database with soft lookup. Unlike a convolution, which mixes a fixed local neighbourhood with fixed weights, attention's mixing weights are computed from the data itself.

:::check What does the causal mask buy during training?
A whole sequence of $T$ tokens yields $T$ next-token prediction problems in one forward pass, each seeing only its own past. An RNN would need $T$ sequential steps to do the same.
:::

## Many heads

One attention pattern is a single weighted average per position. **Multi-head attention** splits the width $d$ into $h$ heads of size $d_h = d/h$, runs attention independently in each, concatenates the results and mixes them with an output projection $W_O$. Different heads learn different relations: one might track the previous token, another the subject of the sentence, another matching brackets. The parameter count stays $4d^2$ regardless of $h$.

## The rest of the block

A transformer block alternates two sublayers, each wrapped in a residual connection:
$$h = x + \operatorname{Attn}(\operatorname{Norm}(x)),\qquad y = h + \operatorname{MLP}(\operatorname{Norm}(h)).$$
The **MLP** acts on each position separately and holds about two-thirds of the parameters. The original used ReLU with hidden size $4d$; GPT-2 used GELU; Llama-style models use **SwiGLU**, $(\operatorname{silu}(xW_1)\odot xW_3)W_2$, a gated unit that Shazeer (2020) found consistently better. To keep parameters equal, its hidden size shrinks to about $\tfrac83d$.

The **residual stream** is the central object. Each sublayer reads from it and adds a small update back, so the network is a sum of contributions rather than a deep composition. This is why gradients flow through 100-layer transformers, and it is the basis of the interpretability work in DE 505, which treats the stream as a shared communication channel between components.

## Where the normalisation goes

The original transformer normalised *after* the residual addition (**post-norm**): $\operatorname{Norm}(x + F(x))$. Deep post-norm models are hard to train and need careful learning-rate warmup. Xiong et al. (2020) showed why: at initialisation, the gradients near the output are large, and moving the normalisation inside the branch (**pre-norm**) keeps the residual path an exact identity map and the gradients well scaled. Nearly all large models since GPT-2 are pre-norm, with a final normalisation before the output layer.

**RMSNorm** (Zhang and Sennrich, 2019) drops LayerNorm's mean subtraction and bias, rescaling by the root mean square alone:
$$\operatorname{RMSNorm}(x) = g\odot\frac{x}{\sqrt{\frac1d\sum_ix_i^2 + \epsilon}}.$$
It is cheaper and works as well, which is why Llama, Mistral and most successors use it.

:::pitfall Normalising the wrong axis
Both LayerNorm and RMSNorm normalise over the feature dimension of each token separately, never over the batch or the sequence. Normalising over the sequence would leak information from future tokens into the past.
:::

## The backward pass through attention

Autodiff frameworks handle this for you, but deriving it once is how you learn what attention costs and where it can go numerically wrong. With $S = QK^\top/\sqrt{d_k}$, $P = \operatorname{softmax}(S)$ and $O = PV$:
$$dV = P^\top dO,\quad dP = dO\,V^\top,\quad dS = P\odot\big(dP - \operatorname{rowsum}(dP\odot P)\big),$$
and then $dQ = dS\,K/\sqrt{d_k}$ and $dK = dS^\top Q/\sqrt{d_k}$ (the lab folds the scale into $dS$). The softmax line is the Jacobian of softmax applied row by row: for one row, $\partial P_i/\partial S_j = P_i(\delta_{ij} - P_j)$. Notice that the backward pass needs $P$, a $T\times T$ matrix per head. Storing it is what makes naive attention's memory quadratic, and module 5 shows how FlashAttention avoids it by recomputing $P$ in tiles.

:::example Counting a GPT
GPT-2 small has 12 layers, $d = 768$, a 50,257-token vocabulary and 1,024 positions. Blocks: $12\times12\times768^2\approx85$ million. Embeddings: $50{,}257\times768\approx38.6$ million, shared with the output layer (**weight tying**), plus $1024\times768\approx0.8$ million for positions. Total about 124 million, the published figure. The same arithmetic, with $d = 12{,}288$ and 96 layers, gives GPT-3's 175 billion.
:::

## Decoder-only, encoder-only, encoder–decoder

The original transformer was an encoder–decoder for translation: a bidirectional encoder, and a causal decoder that also cross-attends to the encoder's output. BERT (DE 403) kept only the encoder. GPT kept only the causal decoder and showed that next-token prediction on enough text produces a general-purpose model. Decoder-only is now dominant because one architecture and one objective cover every task that can be phrased as text continuation, and because its training signal uses every token.

## What the lab builds

You implement both normalisations, GELU, SiLU and SwiGLU, multi-head causal attention, its full backward pass checked against finite differences, and a pre-norm block. One test zeroes the output projections and confirms the block becomes the identity map, which is exactly the residual-stream view: every sublayer only ever adds to the stream.
