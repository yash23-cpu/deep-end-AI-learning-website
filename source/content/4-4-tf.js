DE.course({
id:"tf",code:"DE 404",zone:4,order:4,title:"Transformers and Large Language Models",
tagline:"The transformer block in exact detail, positional encodings and context extension, training at scale, efficient inference, FlashAttention, mixture-of-experts and state-space models, and how in-context learning works.",
modeled:[["Stanford CS336 Language Modeling from Scratch","https://stanford-cs336.github.io/spring2025/"],["Stanford CS25 Transformers United","https://web.stanford.edu/class/cs25/"],["Princeton COS 597G Understanding Large Language Models","https://www.cs.princeton.edu/courses/archive/fall22/cos597G/"]],
texts:[["Phuong and Hutter, Formal Algorithms for Transformers (free)","https://arxiv.org/abs/2207.09238"],["Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, chapters on transformers and large language models (free)","https://web.stanford.edu/~jurafsky/slp3/"],["Austin et al., How to Scale Your Model (free)","https://jax-ml.github.io/scaling-book/"]],
prereq:["nlp"],
intro:md`The transformer is the architecture of the current era of AI, and this course takes it apart completely. You will derive the attention gradient by hand, implement the positional schemes used by Llama and its successors, learn why training runs pack documents and keep fp32 master weights, see why decoding is limited by memory bandwidth rather than arithmetic, rebuild FlashAttention's online softmax, route tokens through a mixture of experts, run a linear recurrence as a parallel scan, and finally construct the circuits that let a frozen model learn from its context.

It follows Stanford's CS336, with the original papers as primary sources. DE 405 then turns to generative models of images and other continuous data, and the Hadal zone covers post-training, reasoning, systems at scale and interpretability.

**Format.** Seven modules, each with a lab tested against references, finite differences or exact identities, and a capstone in which you train and serve your own GPT.`,
modules:[
{id:"tf1",title:"The transformer block, exactly",
brief:md`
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
`,
read:[
{min:60,t:"Vaswani et al., Attention Is All You Need (2017)",u:"https://arxiv.org/abs/1706.03762",req:true},
{min:60,t:"Phuong and Hutter, Formal Algorithms for Transformers (2022)",u:"https://arxiv.org/abs/2207.09238",req:true},
{min:30,t:"Xiong et al., On Layer Normalization in the Transformer Architecture (2020)",u:"https://arxiv.org/abs/2002.04745",req:true},
{min:15,t:"Shazeer, GLU Variants Improve Transformer (2020)",u:"https://arxiv.org/abs/2002.05202",req:false},
{min:20,t:"Zhang and Sennrich, Root Mean Square Layer Normalization (2019)",u:"https://arxiv.org/abs/1910.07467",req:false},
{min:120,t:"Karpathy, nanoGPT (code) and the accompanying lecture Let's build GPT",u:"https://github.com/karpathy/nanoGPT",req:false}],
ex:[
{t:"num",q:md`Ignoring biases and normalisation parameters, how many parameters does one transformer block with $d = 768$ and an MLP hidden size of $4d$ have?`,a:7077888,tol:0,why:md`Attention has four $d\times d$ matrices ($4d^2$) and the MLP two $d\times4d$ matrices ($8d^2$): $12d^2 = 7{,}077{,}888$. The $12d^2$ rule of thumb times the number of layers gives most of a GPT's non-embedding parameter count.`},
{t:"num",q:md`Llama 2 7B has $d = 4096$ and a SwiGLU MLP with hidden size 11,008 (three matrices). How many parameters are in one layer's MLP?`,a:135266304,tol:0,why:md`$3\times4096\times11{,}008 = 135{,}266{,}304$. Three matrices with hidden size about $\tfrac83d$ match the parameter count of a two-matrix MLP with hidden size $4d$.`},
{t:"num",q:md`One attention layer has 12 heads and a context of 1,024 tokens. How many attention-score entries does it compute per sequence?`,a:12582912,tol:0,why:md`$12\times1024^2$. Doubling the context quadruples this, which is the quadratic cost that modules 4 to 6 work around.`},
{t:"mc",q:md`Why are attention scores divided by $\sqrt{d_k}$?`,o:[md`If query and key entries are independent with unit variance, $q^\top k$ has variance $d_k$; without rescaling, large $d_k$ pushes the softmax into saturation, where its gradients vanish`,"To make attention weights sum to one","To make the computation cheaper","To normalise the values"],a:0,why:md`Vaswani et al. give exactly this argument. Some later models instead normalise queries and keys (QK-norm) to keep logits bounded.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Without positional information, self-attention is permutation-equivariant","Pre-norm transformers put the normalisation inside the residual branch, which keeps the residual path an identity map","Multi-head attention with h heads has h times the parameters of single-head attention with the same model width","A causal mask lets a whole training sequence be processed in parallel while each position sees only its past","RMSNorm subtracts the mean before rescaling"],a:[0,1,3],why:md`Splitting width $d$ into $h$ heads of size $d/h$ leaves the parameter count at $4d^2$. RMSNorm deliberately skips mean-centring; it only rescales by the root mean square.`},
{t:"proof",q:md`Let $\operatorname{Attn}(X) = \operatorname{softmax}\!\big(XW_QW_K^\top X^\top/\sqrt{d_k}\big)XW_V$, with the softmax applied row by row, and let $P$ be a permutation matrix. Prove that $\operatorname{Attn}(PX) = P\operatorname{Attn}(X)$, and explain what this implies about the need for positional information.`,sol:md`Write $S(X) = XW_QW_K^\top X^\top/\sqrt{d_k}$. Then $S(PX) = PS(X)P^\top$: its $(i, j)$ entry is the score between the tokens now at positions $i$ and $j$.

A row-wise softmax commutes with permuting rows, and permuting columns permutes the entries within each row, so $\operatorname{softmax}(PSP^\top) = P\operatorname{softmax}(S)P^\top$.

Therefore $\operatorname{Attn}(PX) = P\operatorname{softmax}(S)P^\top PXW_V = P\operatorname{softmax}(S)XW_V = P\operatorname{Attn}(X)$, using $P^\top P = I$.

The MLP and normalisations act on each position separately, so they are equivariant too, and so is the whole stack. A transformer without positional information therefore treats its input as a bag of tokens: "dog bites man" and "man bites dog" produce the same multiset of outputs. A causal mask breaks this symmetry partly, which is why decoder-only models without explicit positions (NoPE) can still work, but explicit encodings are the norm (module 2). ∎`}
],
lab:{title:"Lab: a pre-norm transformer block with hand-derived attention gradients",pkgs:["numpy"],
prompt:md`1. \`layer_norm(x, g, b, eps=1e-5)\` and \`rms_norm(x, g, eps=1e-6)\` over the last axis.
2. \`gelu(x)\` (the tanh approximation), \`silu(x)\` and \`swiglu(x, W1, W3, W2)\` $= (\operatorname{silu}(xW_1)\odot xW_3)W_2$.
3. \`causal_attention(x, Wq, Wk, Wv, Wo, heads)\`: multi-head causal self-attention for one sequence \`x\` of shape \`(T, d)\`. Head $h$ uses columns $h\,d_h$ to $(h + 1)d_h - 1$ of the projections, where $d_h = d/\text{heads}$. Return \`(out, cache)\`, where \`cache\` holds whatever your backward pass needs.
4. \`attention_backward(dout, cache)\`: return \`(dx, dWq, dWk, dWv, dWo)\`. Derive the softmax backward yourself: $dS = P\odot(dP - \operatorname{rowsum}(dP\odot P))$.
5. \`block_forward(x, p, heads)\`: $h = x + \operatorname{Attn}(\operatorname{RMSNorm}(x))$ then $h + \operatorname{SwiGLU}(\operatorname{RMSNorm}(h))$, with parameters in the dictionary \`p\` under keys \`g1, Wq, Wk, Wv, Wo, g2, W1, W3, W2\`.

The tests compare with a reference, check causality, check all five gradients against finite differences, and confirm that a block with zeroed output projections is the identity map.`,
starter:md`import numpy as np

def layer_norm(x, g, b, eps=1e-5):
    pass

def rms_norm(x, g, eps=1e-6):
    pass

def gelu(x):
    pass

def silu(x):
    pass

def swiglu(x, W1, W3, W2):
    pass

def causal_attention(x, Wq, Wk, Wv, Wo, heads):
    pass

def attention_backward(dout, cache):
    pass

def block_forward(x, p, heads):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=(5, 8)) * 3 + 1
y = layer_norm(x, np.ones(8), np.zeros(8))
assert np.allclose(y.mean(-1), 0, atol=1e-10) and np.allclose(y.var(-1), 1, atol=1e-4)
r = rms_norm(x, np.ones(8))
assert np.allclose(np.mean(r * r, -1), 1, atol=1e-5) and not np.allclose(r.mean(-1), 0), "RMSNorm rescales without centring"
assert abs(gelu(np.array([1.0]))[0] - 0.841192) < 1e-5 and abs(gelu(np.array([-3.0]))[0]) < 0.01, "GPT-2's tanh approximation to GELU"
T, d, H = 6, 8, 2
Wq, Wk, Wv, Wo = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(4))
xa = rng.normal(size=(T, d))
out, cache = causal_attention(xa, Wq, Wk, Wv, Wo, H)
q = xa @ Wq; k = xa @ Wk; v = xa @ Wv
o = []
for h in range(H):
    sl = slice(4 * h, 4 * h + 4)
    S = q[:, sl] @ k[:, sl].T / 2.0
    S[np.triu_indices(T, 1)] = -np.inf
    Pm = np.exp(S - S.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
    o.append(Pm @ v[:, sl])
assert np.allclose(out, np.concatenate(o, 1) @ Wo), "multi-head causal attention"
x2 = xa.copy(); x2[4:] += 10
assert np.allclose(causal_attention(x2, Wq, Wk, Wv, Wo, H)[0][:4], out[:4]), "causality: changing later tokens must not affect earlier outputs"
G = rng.normal(size=out.shape)
grads = attention_backward(G, cache)
def num(f, a, h=1e-6):
    g = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        e = np.zeros_like(a); e[i] = h; g[i] = (f(a + e) - f(a - e)) / (2 * h)
    return g
L = lambda X, A, B, C, D: np.sum(causal_attention(X, A, B, C, D, H)[0] * G)
names = ["dx", "dWq", "dWk", "dWv", "dWo"]
args = [xa, Wq, Wk, Wv, Wo]
for i, nm in enumerate(names):
    f = lambda z, i=i: L(*[z if j == i else args[j] for j in range(5)])
    assert np.allclose(grads[i], num(f, args[i]), atol=1e-6), f"{nm} fails the finite-difference check"
W1, W3 = rng.normal(size=(d, 12)), rng.normal(size=(d, 12)); W2 = rng.normal(size=(12, d))
sw = swiglu(xa, W1, W3, W2)
a = xa @ W1
assert np.allclose(sw, (a / (1 + np.exp(-a)) * (xa @ W3)) @ W2), "SwiGLU = (SiLU(x W1) * x W3) W2"
p = {"g1": np.ones(d), "g2": np.ones(d), "Wq": Wq, "Wk": Wk, "Wv": Wv, "Wo": Wo, "W1": W1, "W3": W3, "W2": W2}
bo = block_forward(xa, p, H)
h1 = xa + causal_attention(rms_norm(xa, np.ones(d)), Wq, Wk, Wv, Wo, H)[0]
assert np.allclose(bo, h1 + swiglu(rms_norm(h1, np.ones(d)), W1, W3, W2)), "pre-norm block: x + attn(norm(x)), then + mlp(norm(h))"
z = {k: (np.zeros_like(v) if k in ("Wo", "W2") else v) for k, v in p.items()}
assert np.allclose(block_forward(xa, z, H), xa), "with zero output projections the block is the identity"
print("all good")
`,
solution:md`import numpy as np

def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

def rms_norm(x, g, eps=1e-6):
    return g * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

def silu(x):
    return x / (1 + np.exp(-x))

def swiglu(x, W1, W3, W2):
    return (silu(x @ W1) * (x @ W3)) @ W2

def causal_attention(x, Wq, Wk, Wv, Wo, heads):
    T, d = x.shape
    dh = d // heads
    split = lambda M: M.reshape(T, heads, dh).transpose(1, 0, 2)
    Q, K, V = split(x @ Wq), split(x @ Wk), split(x @ Wv)
    S = Q @ K.transpose(0, 2, 1) / np.sqrt(dh)
    S = np.where(np.tril(np.ones((T, T), bool)), S, -np.inf)
    S = S - S.max(axis=-1, keepdims=True)
    P = np.exp(S); P /= P.sum(axis=-1, keepdims=True)
    O = (P @ V).transpose(1, 0, 2).reshape(T, d)
    return O @ Wo, (x, Q, K, V, P, O, Wq, Wk, Wv, Wo, heads)

def attention_backward(dout, cache):
    x, Q, K, V, P, O, Wq, Wk, Wv, Wo, heads = cache
    T, d = x.shape
    dh = d // heads
    dWo = O.T @ dout
    dO = (dout @ Wo.T).reshape(T, heads, dh).transpose(1, 0, 2)
    dP = dO @ V.transpose(0, 2, 1)
    dV = P.transpose(0, 2, 1) @ dO
    dS = P * (dP - np.sum(dP * P, axis=-1, keepdims=True)) / np.sqrt(dh)
    dQ = dS @ K
    dK = dS.transpose(0, 2, 1) @ Q
    merge = lambda M: M.transpose(1, 0, 2).reshape(T, d)
    dQ, dK, dV = merge(dQ), merge(dK), merge(dV)
    dx = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T
    return dx, x.T @ dQ, x.T @ dK, x.T @ dV, dWo

def block_forward(x, p, heads):
    h = x + causal_attention(rms_norm(x, p["g1"]), p["Wq"], p["Wk"], p["Wv"], p["Wo"], heads)[0]
    return h + swiglu(rms_norm(h, p["g2"]), p["W1"], p["W3"], p["W2"])
`}},
{id:"tf2",title:"Position: sinusoids, RoPE, ALiBi and context extension",
brief:md`
## Why position must be injected

The previous module proved that self-attention, on its own, is **permutation-equivariant**: shuffle the input tokens and the outputs shuffle the same way. Word order carries meaning, so the model must be told where each token is. How that information is supplied turns out to govern something important beyond grammar: whether a model trained on 4,000-token documents can read 100,000-token ones.

## Absolute encodings

Vaswani et al. added a fixed **sinusoidal** vector to each input embedding: dimension pair $i$ at position $p$ gets $(\sin(p\omega_i), \cos(p\omega_i))$ with $\omega_i = 10000^{-2i/d}$. The frequencies form a geometric ladder, so the encoding works like a clock with many hands, the fast ones resolving nearby positions and the slow ones distinguishing distant ones. GPT-2 and BERT instead **learned** an embedding vector per position. Learned embeddings are simple and work well within the trained range, but position 4,097 simply has no vector if training stopped at 4,096.

Both are **absolute**: they label positions, and any notion of relative distance must be learned from those labels. Yet language mostly cares about relative position ("the word two to the left"), and that should not depend on where in the document the pair falls.

## RoPE: rotate queries and keys

**Rotary position embedding** (Su et al., 2021) encodes position by rotating, not adding. Split each query and key into $d/2$ pairs of coordinates and treat each pair as a point in the plane. At position $m$, rotate pair $i$ by angle $m\theta_i$, with $\theta_i = b^{-2i/d}$ and base $b = 10{,}000$ by default. Because rotations compose and $R(\alpha)^\top = R(-\alpha)$,
$$\langle R(m\theta)q, R(n\theta)k\rangle = q^\top R((n - m)\theta)k.$$
The score depends on positions *only* through their difference, exactly the relative property we wanted, while the implementation is a cheap elementwise operation on $Q$ and $K$ that leaves the attention kernel untouched. Rotations also preserve norms, so RoPE never distorts the magnitude of a query or key. Values are not rotated, because position should affect *which* tokens are attended to, not what is read from them.

Su et al. also show a mild built-in decay: an upper bound on the score shrinks as the distance between the tokens grows. It is used in Llama, Mistral, Qwen, DeepSeek, Gemma and most open models.

:::check Why does RoPE have to be applied after the query and key projections, not to the input embedding?
The relative property needs the rotation applied directly to the vectors whose dot product forms the score. A rotation applied before a learned projection would be scrambled by $W_Q$ and $W_K$, which do not commute with it.
:::

## ALiBi: a distance penalty

**ALiBi** (Press, Smith and Lewis, 2022) uses no position vectors at all. It adds $-m_h\,(i - j)$ to the attention score between query $i$ and key $j$, a penalty growing linearly with distance, with a different slope $m_h$ for each head: $2^{-8/H}, 2^{-16/H}, \ldots, 2^{-8}$. Steep-slope heads focus locally, gentle ones look far back. Its selling point was the paper's title, *Train Short, Test Long*: models trained on 1,024 tokens kept their perplexity on much longer inputs, where sinusoidal and learned encodings fell apart.

## Extending context

Training on long sequences is expensive, because attention cost grows quadratically. The standard recipe is to pre-train at a moderate length and then extend. With RoPE, naively running on longer sequences (**extrapolation**) fails: the slowest-rotating pairs reach angles they never saw during training, and attention scores can become arbitrarily large.

**Position interpolation** (Chen et al., 2023) instead divides every position by the extension factor $s$, squeezing $sL$ positions into the trained range $[0, L)$. Every angle is now one the model has seen, merely at finer spacing, and about 1,000 fine-tuning steps adapt it. The drawback is that high-frequency pairs, which resolve neighbouring tokens, are compressed too, blurring local order.

**NTK-aware scaling** addresses this by raising the base instead: $b' = b\,s^{d/(d-2)}$. This leaves the fastest pair unchanged and slows the slowest by exactly $s$, interpolating smoothly between. **YaRN** (Peng et al., 2023) refines the idea, treating each frequency band differently and adding a temperature correction to the attention logits, and it is what many open long-context models use. Llama 3.1 used a related per-frequency rescaling to reach 128,000 tokens.

:::example Wavelengths tell you what extends
With $d = 128$ and $b = 10{,}000$, the fastest pair has wavelength $2\pi\approx6$ tokens and the slowest about 54,000 tokens. A model trained on 4,096 tokens has seen the fast pairs rotate hundreds of times, so their behaviour at any position is familiar; the slow pairs have covered only a small fraction of a turn. Those slow pairs are the ones that break under extrapolation, and the ones every extension method rescales.
:::

:::pitfall Long context is not long-context ability
A model can accept 128,000 tokens without using them well. **Needle-in-a-haystack** tests (retrieve one planted fact) are now nearly saturated, but benchmarks that require combining information scattered across a long input, such as RULER, show steep drops well before the advertised limit. Evaluate on the task, not the context length.
:::

## No positional encoding at all

Kazemnejad et al. (2023) found that decoder-only transformers with **no** explicit positional encoding (NoPE) can still learn positions, because the causal mask itself breaks the symmetry: position $t$ attends over exactly $t$ tokens, so, for example, attending uniformly to everything yields an average whose behaviour depends on $t$. On some synthetic length-generalisation tasks NoPE even beat RoPE and ALiBi. Some recent models interleave NoPE layers with RoPE layers to get the best of both.

## What the lab builds

You implement RoPE with optional interpolation, verify its relative-position and norm-preserving properties numerically, build ALiBi's slope schedule and bias tensor, and confirm that NTK-aware scaling leaves the highest frequency fixed while stretching the lowest by exactly the extension factor.
`,
read:[
{min:45,t:"Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding (2021)",u:"https://arxiv.org/abs/2104.09864",req:true},
{min:40,t:"Press, Smith and Lewis, Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (2022)",u:"https://arxiv.org/abs/2108.12409",req:true},
{min:40,t:"Chen, Wong, Chen and Tian, Extending Context Window of Large Language Models via Positional Interpolation (2023)",u:"https://arxiv.org/abs/2306.15595",req:true},
{min:40,t:"Peng, Quesnelle, Fan and Shippole, YaRN: Efficient Context Window Extension of Large Language Models (2023)",u:"https://arxiv.org/abs/2309.00071",req:false},
{min:40,t:"Kazemnejad et al., The Impact of Positional Encoding on Length Generalization in Transformers (2023)",u:"https://arxiv.org/abs/2305.19466",req:false}],
ex:[
{t:"num",q:md`With RoPE, head dimension 128 and base 10,000, what is the wavelength in tokens of the slowest-rotating pair (index $i = 63$)? (nearest whole number)`,a:54410,tol:1,why:md`$2\pi\cdot10000^{126/128}\approx54{,}410$. Pairs rotate with wavelengths from $2\pi$ up to this, a geometric ladder of frequencies like the hands of a many-handed clock.`},
{t:"num",q:md`In ALiBi with 8 heads, the first head's slope is $\tfrac12$. What bias is added to its score between a query and a key 10 positions earlier?`,a:-5,tol:1e-9,why:md`$-\tfrac12\times10 = -5$. The penalty grows linearly with distance, a recency prior that differs in strength across heads.`},
{t:"num",q:md`NTK-aware scaling extends RoPE by a factor $s$ by changing the base to $b' = b\,s^{d/(d - 2)}$. What is $b'$ for $b = 10{,}000$, $d = 128$ and $s = 4$? (nearest whole number)`,a:40890,tol:1,why:md`$10000\times4^{128/126}\approx40{,}890$. This leaves the fastest pair unchanged and slows the slowest by exactly $s$, interpolating in between.`},
{t:"mc",q:md`Why does position interpolation (dividing positions by $s$) extend context more reliably than simply running RoPE on longer sequences?`,o:["Extrapolation feeds the low-frequency pairs rotation angles never seen in training, which can produce arbitrarily large attention scores; interpolation keeps every angle inside the trained range","Interpolation makes attention cheaper","Interpolation removes the need for positional information","Extrapolation changes the vocabulary"],a:0,why:md`Chen et al. bound the interpolated scores and show extrapolated ones can blow up. A short fine-tune (about 1,000 steps in their experiments) then adapts the model to the denser positions.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["RoPE makes the query-key score depend on positions only through their difference","RoPE is applied to the values as well as the queries and keys","ALiBi adds no learned parameters","Learned absolute position embeddings cannot represent positions beyond the trained maximum","Sinusoidal encodings are added to the token embeddings at the input"],a:[0,2,3,4],why:md`RoPE rotates only queries and keys. ALiBi's slopes are fixed by a formula, not learned.`},
{t:"proof",q:md`Let $R(\phi)$ be the $2\times2$ rotation by angle $\phi$. RoPE maps a query $q$ at position $m$ to $R(m\theta)q$ and a key $k$ at position $n$ to $R(n\theta)k$ (for one pair of dimensions). Prove that their dot product equals $q^\top R((n - m)\theta)k$, and deduce that the score is unchanged when both positions shift by the same amount.`,sol:md`Rotations satisfy $R(\alpha)^\top = R(-\alpha)$ and $R(\alpha)R(\beta) = R(\alpha + \beta)$. So
$$(R(m\theta)q)^\top(R(n\theta)k) = q^\top R(-m\theta)R(n\theta)k = q^\top R((n - m)\theta)k.$$
Replacing $m, n$ by $m + c, n + c$ leaves $n - m$ unchanged, so the score is unchanged. With $d/2$ pairs, each with its own $\theta_i$, the full score is a sum of such terms and has the same property. Because rotations preserve norms, RoPE also never changes $\|q\|$ or $\|k\|$; position enters only through relative angle. ∎`}
],
lab:{title:"Lab: RoPE, ALiBi and context extension",pkgs:["numpy"],
prompt:md`1. \`rope_angles(positions, d, base=10000.0, scale=1.0)\`: a \`(len(positions), d/2)\` array of angles $(p/s)\,b^{-2i/d}$.
2. \`apply_rope(x, positions, base=10000.0, scale=1.0)\`: rotate each pair of dimensions $(0, 1), (2, 3), \ldots$ of every row of \`x\` counter-clockwise by its angle.
3. \`rope_scores(q, k, base=10000.0, scale=1.0)\`: the \`(T, T)\` matrix of rotated query-key dot products, with row $t$ at position $t$.
4. \`alibi_slopes(heads)\`: the geometric sequence $2^{-8i/\text{heads}}$ for $i = 1, \ldots, \text{heads}$.
5. \`alibi_bias(T, heads)\`: a \`(heads, T, T)\` array with $-m_h(i - j)$ for $j\le i$ and $-\infty$ above the diagonal.
6. \`ntk_base(base, d, s)\` and \`rope_wavelengths(d, base=10000.0)\` $= 2\pi b^{2i/d}$.`,
starter:md`import numpy as np

def rope_angles(positions, d, base=10000.0, scale=1.0):
    pass

def apply_rope(x, positions, base=10000.0, scale=1.0):
    pass

def rope_scores(q, k, base=10000.0, scale=1.0):
    pass

def alibi_slopes(heads):
    pass

def alibi_bias(T, heads):
    pass

def ntk_base(base, d, s):
    pass

def rope_wavelengths(d, base=10000.0):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
d = 16
a = rope_angles([0, 1, 3], d)
assert a.shape == (3, 8) and np.allclose(a[0], 0) and np.isclose(a[1, 0], 1.0) and np.isclose(a[2, 0], 3.0)
assert np.isclose(a[1, -1], 10000.0 ** (-14 / 16)), "frequency i is base^(-2i/d)"
x = rng.normal(size=(5, d))
r = apply_rope(x, np.arange(5))
assert np.allclose(r[0], x[0]), "position 0 is unrotated"
assert np.allclose(np.linalg.norm(r, axis=1), np.linalg.norm(x, axis=1)), "RoPE is a rotation, so norms are preserved"
x2 = x[:1]; r2 = apply_rope(x2, [1])
assert np.isclose(r2[0, 0], x2[0, 0] * np.cos(1) - x2[0, 1] * np.sin(1)) and np.isclose(r2[0, 1], x2[0, 0] * np.sin(1) + x2[0, 1] * np.cos(1)), "pairs are (0,1), (2,3), ... rotated counter-clockwise"
q, k = rng.normal(size=d), rng.normal(size=d)
def dot(m, n): return apply_rope(q[None], [m])[0] @ apply_rope(k[None], [n])[0]
for (m, n, c) in [(7, 3, 11), (2, 9, 40), (0, 0, 123)]:
    assert np.isclose(dot(m, n), dot(m + c, n + c)), "scores must depend only on the offset m - n"
assert not np.isclose(dot(7, 3), dot(3, 7)), "the score is not symmetric in the offset"
Q, K = rng.normal(size=(6, d)), rng.normal(size=(6, d))
S = rope_scores(Q, K)
assert S.shape == (6, 6) and np.isclose(S[4, 1], apply_rope(Q[4:5], [4])[0] @ apply_rope(K[1:2], [1])[0])
p = apply_rope(x2, [4000], scale=4.0); assert np.allclose(p, apply_rope(x2, [1000])), "position interpolation divides positions by the scale"
s = alibi_slopes(8)
assert np.allclose(s, [1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 1/128, 1/256])
assert np.isclose(alibi_slopes(4)[0], 0.25)
B = alibi_bias(5, 8)
assert B.shape == (8, 5, 5) and np.isneginf(B[0, 1, 2]) and B[0, 3, 3] == 0 and np.isclose(B[0, 4, 1], -1.5) and np.isclose(B[2, 4, 0], -0.5)
b2 = ntk_base(10000.0, 64, 8.0)
w0, w1 = rope_wavelengths(64), rope_wavelengths(64, b2)
assert np.isclose(w0[0], w1[0]), "NTK scaling leaves the highest frequency alone"
assert np.isclose(w1[-1] / w0[-1], 8.0), "and stretches the lowest frequency by exactly s"
assert np.isclose(rope_wavelengths(64)[0], 2 * np.pi)
print("all good")
`,
solution:md`import numpy as np

def rope_angles(positions, d, base=10000.0, scale=1.0):
    inv = base ** (-np.arange(0, d, 2) / d)
    return np.outer(np.asarray(positions, float) / scale, inv)

def apply_rope(x, positions, base=10000.0, scale=1.0):
    ang = rope_angles(positions, x.shape[-1], base, scale)
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x, dtype=float)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out

def rope_scores(q, k, base=10000.0, scale=1.0):
    T = q.shape[0]
    pos = np.arange(T)
    return apply_rope(q, pos, base, scale) @ apply_rope(k, pos, base, scale).T

def alibi_slopes(heads):
    return 2.0 ** (-8.0 * np.arange(1, heads + 1) / heads)

def alibi_bias(T, heads):
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    dist = (i - j).astype(float)
    b = -alibi_slopes(heads)[:, None, None] * dist[None]
    return np.where(j <= i, b, -np.inf)

def ntk_base(base, d, s):
    return base * s ** (d / (d - 2))

def rope_wavelengths(d, base=10000.0):
    return 2 * np.pi * base ** (np.arange(0, d, 2) / d)
`}},
{id:"tf3",title:"Training a language model: data, losses, precision and compute",
brief:md`
## The recipe in one sentence

Pre-training a language model means minimising next-token cross-entropy over trillions of tokens of text. That sentence hides most of the engineering. Which text, cut how, with which loss positions counted, in which number format, averaged over which batch, at what compute budget: each decision is cheap to get wrong and expensive to discover, because a mistake may only show up weeks into a run. This module covers the parts that are pure arithmetic and logic, the parts you can and should get exactly right.

## Data

GPT-2 was trained on WebText, about 40 GB of pages linked from Reddit posts with at least 3 karma, a crude but effective quality filter. GPT-3 used a filtered Common Crawl plus books, Wikipedia and WebText, upweighting the high-quality sources so they were seen more than once. Llama 3 trained on about 15 trillion tokens with aggressive filtering: deduplication at URL, document and line level, heuristic quality filters, model-based classifiers for quality and for code and reasoning content, and a tuned mixture (roughly half general knowledge, a quarter maths and reasoning, 17% code, 8% multilingual in their reported mix). The consistent lesson of the last five years is that data quality and mixture matter as much as architecture, and that filtering a web crawl well is a research problem in itself.

## Packing and masking

Documents vary from a few tokens to hundreds of thousands, while training wants fixed-size rows. Padding every document to the context length wastes most of the compute on short documents, so pre-training **packs**: concatenate documents separated by an end-of-sequence token and slice the stream into rows. A row can then contain the end of one document and the start of another.

By default the attention mask is only causal, so the first tokens of a new document attend to the unrelated previous one. Many runs accept this; the model learns that the EOS token marks a boundary. The cleaner option is a **document mask**, causal and block-diagonal by document, so each document sees only itself. Llama 3 used this and found it mattered for very long sequences. Positions should also restart at each document boundary if the mask is used.

The **loss mask** is a separate idea: it selects which positions contribute to the loss. In pre-training it covers every real token. In fine-tuning on conversations (DE 502) it typically covers only the assistant's tokens, so the model learns to produce answers rather than to imitate users.

:::check A row is packed from three documents and uses a document mask. Does the first token of the third document receive any gradient signal from the other two?
No. It attends only to itself, and its prediction loss depends only on tokens of its own document. The documents are independent training examples that happen to share a row.
:::

## Averaging correctly

The loss is the mean over loss tokens in the batch. Large batches rarely fit in memory, so they are split into micro-batches whose gradients are summed before one optimiser step (**gradient accumulation**). If each micro-batch computes its own mean, the micro-batch gradients must be weighted by their token counts, $\nabla L = \sum_j\frac{n_j}N\nabla L_j$. Averaging them equally gives tokens in small micro-batches too much weight. With packed pre-training data the counts are nearly equal, so the error is small; in fine-tuning with loss masks the counts vary wildly, and this exact bug was found and fixed in widely used training libraries in 2024.

## Number formats

**float32** has 8 exponent bits and 23 stored mantissa bits. **float16** has 5 exponent bits and 10 mantissa bits: precise, but its range tops out at 65,504 and small gradients underflow to zero, which is why fp16 training needs **loss scaling**. **bfloat16** keeps float32's 8-bit exponent and so its range, with only 7 stored mantissa bits, giving a relative precision of $2^{-8}\approx0.4\%$. It needs no loss scaling and is the standard training format on modern accelerators.

Low precision has a trap. A weight of 1.0 updated by $-10^{-3}$ in bfloat16 does not move at all, because the gap between bfloat16 numbers near 1 is $2^{-7}\approx0.0078$, and the update is below half of it. Every step rounds back. This is **stagnation**. **Mixed-precision training** (Micikevicius et al., 2018) avoids it by keeping an fp32 **master copy** of the weights for the update, and doing the expensive matrix multiplications in low precision. With Adam that costs about 16 bytes per parameter (bf16 weights and gradients, fp32 master weights and two fp32 moments), so a 7-billion-parameter model needs 112 GB before activations, already more than one GPU. Sharding this state across devices is a topic of the Hadal zone.

:::pitfall Rounding is not truncation
Converting fp32 to bf16 by dropping the low 16 bits (truncation) biases every value toward zero. Correct conversion rounds to nearest, with ties to even, so errors average out. The lab implements this with integer arithmetic on the bit pattern.
:::

## Compute

A forward pass costs about $2N$ FLOPs per token for a model with $N$ parameters (one multiply and one add per weight), and the backward pass about twice that, so training costs $C\approx6ND$ FLOPs for $D$ tokens. Attention adds a term proportional to context length, small for typical settings. With Chinchilla's rule of thumb of about 20 tokens per parameter (DE 401), the compute-optimal model for a budget follows directly. In practice, models meant to be served cheaply are trained far longer than this: Llama 3 8B saw about 15 trillion tokens, nearly 2,000 per parameter, because a smaller model trained longer is cheaper to run.

:::example A sanity check before launch
A 1-billion-parameter model on 20 billion tokens needs $6\times10^9\times2\times10^{10} = 1.2\times10^{20}$ FLOPs. A GPU sustaining 400 TFLOP/s at 40% utilisation delivers $1.6\times10^{14}$ per second, so the run takes about $7.5\times10^5$ seconds, roughly 9 GPU-days. If your run is going much slower, measure utilisation before you change anything else.
:::

## What the lab builds

You pack documents and build document masks, write a masked cross-entropy with its gradient, prove numerically that token-weighted accumulation reproduces the full-batch gradient while naive averaging does not, implement round-to-nearest-even bfloat16 conversion from the bits up, and watch a bfloat16 weight refuse to move.
`,
read:[
{min:60,t:"Radford et al., Language Models are Unsupervised Multitask Learners (GPT-2, 2019)",u:"https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf",req:true},
{min:60,t:"Brown et al., Language Models are Few-Shot Learners (GPT-3, 2020)",u:"https://arxiv.org/abs/2005.14165",req:true},
{min:30,t:"Micikevicius et al., Mixed Precision Training (2018)",u:"https://arxiv.org/abs/1710.03740",req:true},
{min:90,t:"Grattafiori et al., The Llama 3 Herd of Models (2024), sections on pre-training data, scaling and infrastructure",u:"https://arxiv.org/abs/2407.21783",req:true},
{min:20,t:"Kalamkar et al., A Study of BFLOAT16 for Deep Learning Training (2019)",u:"https://arxiv.org/abs/1905.12322",req:false},
{min:30,t:"Krell et al., Efficient Sequence Packing without Cross-contamination (2021)",u:"https://arxiv.org/abs/2107.02027",req:false},
{min:180,t:"Stanford CS336 Language Modeling from Scratch (lectures and assignments)",u:"https://stanford-cs336.github.io/spring2025/",req:false}],
ex:[
{t:"num",q:md`Using the $6ND$ approximation, how many FLOPs does it take to train a 7-billion-parameter model on 2 trillion tokens?`,a:8.4e22,tol:1e20,why:md`$6\times7\times10^9\times2\times10^{12} = 8.4\times10^{22}$: 2 FLOPs per parameter per token for the forward pass and 4 for the backward.`},
{t:"num",q:md`Documents of 300 tokens are each padded to a 2,048-token context instead of packed. What fraction of the computed tokens is real data? (4 decimal places)`,a:0.146484,tol:2e-4,why:md`$300/2048\approx0.146$: 85% of the compute would be spent on padding, which is why pre-training packs documents.`},
{t:"num",q:md`What is the gap between consecutive bfloat16 numbers in $[256, 512)$?`,a:2,tol:0,why:md`bfloat16 has 8 bits of precision (7 stored), so in $[2^8, 2^9)$ the spacing is $2^{8-7} = 2$. Adding 1 to 256 in bfloat16 rounds back to 256.`},
{t:"num",q:md`Mixed-precision training with Adam stores bf16 weights and gradients plus fp32 master weights and two fp32 moments. How many gigabytes (10⁹ bytes) does this take for 7 billion parameters, before activations?`,a:112,tol:0,why:md`$2 + 2 + 4 + 4 + 4 = 16$ bytes per parameter, so 112 GB: more than one 80 GB GPU, which is why ZeRO-style sharding (DE 503) exists.`},
{t:"mc",q:md`When documents are packed into one training row, what does a document-aware attention mask prevent?`,o:["Tokens attending to an unrelated preceding document, which the model would otherwise learn to condition on","The loss from being computed at padding positions","Gradient explosion","Tokens attending to the future"],a:0,why:md`Without it, a document's first tokens are conditioned on the tail of an unrelated one. Many large runs accept this cross-contamination for simplicity, but Llama 3 masks across documents, which they found mattered for long contexts.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["bfloat16 has the same exponent range as float32","Repeatedly adding small updates to a bfloat16 weight can leave it unchanged forever","When micro-batches contain different numbers of loss tokens, averaging their mean losses equally gives the same gradient as one large batch","Cross-entropy in nats divided by ln 2 gives bits","float16 training usually needs loss scaling to stop small gradients underflowing"],a:[0,1,3,4],why:md`Equal averaging overweights tokens in small micro-batches; the lab shows the correct token-count weighting.`},
{t:"proof",q:md`A batch is split into micro-batches $B_1, \ldots, B_m$ with $n_j$ loss tokens each. Let $L_j = \frac1{n_j}\sum_{t\in B_j}\ell_t$ and $L = \frac1N\sum_t\ell_t$ with $N = \sum_jn_j$. Prove that $\nabla L = \sum_j\frac{n_j}N\nabla L_j$, and show by example that $\frac1m\sum_j\nabla L_j$ can differ.`,sol:md`By linearity of the gradient,
$$\nabla L = \frac1N\sum_j\sum_{t\in B_j}\nabla\ell_t = \sum_j\frac{n_j}N\cdot\frac1{n_j}\sum_{t\in B_j}\nabla\ell_t = \sum_j\frac{n_j}N\nabla L_j.$$
For the counterexample take two micro-batches, one with a single token whose gradient is $g_1$ and one with three tokens whose gradients are all $g_2$. Then $\nabla L = \tfrac14g_1 + \tfrac34g_2$, while the plain average is $\tfrac12g_1 + \tfrac12g_2$. These differ whenever $g_1\ne g_2$: the plain average gives the lone token three times its share. ∎`}
],
lab:{title:"Lab: sequence packing, masked losses, gradient accumulation and bfloat16",pkgs:["numpy"],
prompt:md`1. \`pack_sequences(docs, ctx, eos)\`: append \`eos\` to each document, concatenate, and cut into rows of length \`ctx\`, dropping the incomplete final row. Return \`(tokens, doc_ids)\`, both \`(rows, ctx)\` integer arrays; each \`eos\` belongs to the document it ends.
2. \`document_mask(doc_ids)\`: for one row, the \`(T, T)\` boolean mask that is causal and allows attention only within a document.
3. \`masked_xent(logits, targets, mask)\`: mean cross-entropy over positions where \`mask\` is 1, returning \`(loss, dlogits)\`.
4. \`combine_microbatch_grads(grads, ntokens)\`: combine micro-batch gradients of mean losses into the gradient of the full batch's mean loss.
5. \`bf16_round(x)\`: round float32 values to the nearest bfloat16 (round half to even), returned as float32. Work on the bits: view as \`uint32\`, add \`0x7FFF\` plus the lowest kept bit, and clear the low 16 bits.
6. \`bf16_accumulate(x0, delta, n)\`: start from \`bf16_round(x0)\` and add \`delta\` \`n\` times, rounding to bfloat16 after each addition. Return a Python float.
7. \`train_flops(n_params, n_tokens)\` $= 6ND$.`,
starter:md`import numpy as np

def pack_sequences(docs, ctx, eos):
    pass

def document_mask(doc_ids):
    pass

def masked_xent(logits, targets, mask):
    pass

def combine_microbatch_grads(grads, ntokens):
    pass

def bf16_round(x):
    pass

def bf16_accumulate(x0, delta, n):
    pass

def train_flops(n_params, n_tokens):
    pass
`,
tests:md`import numpy as np
docs = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10]]
T, I = pack_sequences(docs, 4, 0)
assert T.tolist() == [[1, 2, 3, 0], [4, 5, 0, 6], [7, 8, 9, 0]], "documents are joined with EOS and chopped into rows; the remainder is dropped"
assert I.tolist() == [[0, 0, 0, 0], [1, 1, 1, 2], [2, 2, 2, 2]], "each EOS belongs to the document it ends"
M = document_mask(I[1])
assert M.dtype == bool and M.tolist() == [[True, False, False, False], [True, True, False, False], [True, True, True, False], [False, False, False, True]]
rng = np.random.default_rng(1)
L = rng.normal(size=(6, 5)); t = rng.integers(0, 5, 6); m = np.array([1, 1, 0, 1, 0, 1], float)
loss, g = masked_xent(L, t, m)
lp = L - np.log(np.exp(L).sum(1, keepdims=True))
assert np.isclose(loss, -(lp[[0, 1, 3, 5], t[[0, 1, 3, 5]]]).mean()), "average only over unmasked positions"
assert np.allclose(g[2], 0) and np.allclose(g[4], 0)
num = np.zeros_like(L); e = 1e-6
for i in range(6):
    for j in range(5):
        Lp = L.copy(); Lp[i, j] += e; Lm = L.copy(); Lm[i, j] -= e
        num[i, j] = (masked_xent(Lp, t, m)[0] - masked_xent(Lm, t, m)[0]) / (2 * e)
assert np.allclose(g, num, atol=1e-6), "gradient checks against finite differences"
# gradient accumulation with uneven micro-batches (padding/masks make token counts differ)
W = rng.normal(size=(4, 5)) * 0.1
X = rng.normal(size=(30, 4)); Y = rng.integers(0, 5, 30); MK = (rng.random(30) < 0.7).astype(float)
def grad(Xb, Yb, Mb):
    _, gl = masked_xent(Xb @ W, Yb, Mb); return Xb.T @ gl
full = grad(X, Y, MK)
parts = [(0, 7), (7, 20), (20, 30)]
gs = [grad(X[a:b], Y[a:b], MK[a:b]) for a, b in parts]; ns = [MK[a:b].sum() for a, b in parts]
assert np.allclose(combine_microbatch_grads(gs, ns), full), "weighting by token count reproduces the full-batch gradient"
assert not np.allclose(sum(gs) / 3, full), "a plain average of micro-batch gradients is biased"
# bfloat16
assert bf16_round(np.float32(1.0)) == 1.0 and bf16_round(np.float32(3.0)) == 3.0
assert bf16_round(np.float32(1 + 2 ** -8)) == 1.0, "exact ties round to even"
assert bf16_round(np.float32(1 + 3 * 2 ** -8)) == np.float32(1 + 2 ** -6)
assert bf16_round(np.float32(1 + 2 ** -8 + 2 ** -12)) == np.float32(1 + 2 ** -7), "above the tie rounds up"
assert bf16_round(np.float32(-1 - 3 * 2 ** -8)) == np.float32(-1 - 2 ** -6)
v = rng.normal(size=1000).astype(np.float32); r = bf16_round(v)
assert r.dtype == np.float32 and np.all(np.abs(r - v) <= np.abs(v) * 2 ** -8 + 1e-30), "relative error at most 2^-8"
assert bf16_accumulate(1.0, 0.001, 1000) == 1.0, "small updates vanish entirely in bf16: weight stagnation"
assert abs(bf16_accumulate(0.0, 0.001, 100) - 0.1) < 0.01
assert train_flops(1e9, 2e10) == 1.2e20
print("all good")
`,
solution:md`import numpy as np

def pack_sequences(docs, ctx, eos):
    toks, ids = [], []
    for i, doc in enumerate(docs):
        toks += list(doc) + [eos]
        ids += [i] * (len(doc) + 1)
    n = len(toks) // ctx
    return (np.array(toks[:n * ctx]).reshape(n, ctx), np.array(ids[:n * ctx]).reshape(n, ctx))

def document_mask(doc_ids):
    T = len(doc_ids)
    causal = np.tril(np.ones((T, T), bool))
    return causal & (doc_ids[:, None] == doc_ids[None, :])

def masked_xent(logits, targets, mask):
    z = logits - logits.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    n = mask.sum()
    nll = -logp[np.arange(len(targets)), targets]
    loss = float((nll * mask).sum() / n)
    g = np.exp(logp)
    g[np.arange(len(targets)), targets] -= 1
    return loss, g * (mask[:, None] / n)

def combine_microbatch_grads(grads, ntokens):
    w = np.asarray(ntokens, float)
    return sum(wi * g for wi, g in zip(w, grads)) / w.sum()

def bf16_round(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    bias = 0x7FFF + ((u >> 16) & 1)
    r = ((u + bias) >> 16) << 16
    return r.astype(np.uint32).view(np.float32)

def bf16_accumulate(x0, delta, n):
    x = bf16_round(np.float32(x0))
    for _ in range(n):
        x = bf16_round(np.float32(x) + np.float32(delta))
    return float(x)

def train_flops(n_params, n_tokens):
    return 6.0 * n_params * n_tokens
`}},
{id:"tf4",title:"Efficient inference: KV caches, grouped queries, quantisation and speculative decoding",
brief:md`
## Two phases with opposite bottlenecks

Serving a language model has two phases. **Prefill** processes the prompt: all its tokens go through the network at once, as in training, with large matrix multiplications that keep the arithmetic units busy. **Decode** then generates one token at a time, each requiring a full pass through the network for a single position. During decoding, every weight must be read from memory to do just two FLOPs with it (a multiply and an add). Modern accelerators can do hundreds of FLOPs in the time it takes to read one byte, so decoding at small batch sizes leaves the arithmetic units almost idle. It is **memory-bandwidth-bound**.

The **roofline model** makes this precise. An operation's **arithmetic intensity** is FLOPs per byte moved. If it is below the hardware's ratio of peak FLOP/s to memory bandwidth (the "ridge point", roughly 300 FLOP/byte for an H100 in bf16), the operation is limited by memory; above it, by compute. A matrix–vector product with bf16 weights has intensity about 1. Batching $B$ sequences together turns it into a matrix–matrix product with intensity about $B$, which is why serving systems batch aggressively. Nearly every technique in this module is a way to move fewer bytes per generated token.

## The KV cache

Generating token $t + 1$ needs the keys and values of all earlier tokens in every layer. With a causal mask these never change once computed (the exam asks you to prove this), so they are stored in a **KV cache**, and each step computes the query, key and value only for the new position. This turns the per-step cost from quadratic to linear in context length, and is exact.

The price is memory: $2\times\text{layers}\times\text{kv heads}\times d_h\times T\times B$ numbers. For Llama 2 7B, one 4,096-token sequence needs 2 GiB in bf16. At long contexts and large batches the cache, not the weights, dominates memory and therefore bandwidth.

## Fewer key/value heads

**Multi-query attention** (Shazeer, 2019) keeps many query heads but a single key/value head shared by all of them, cutting the cache by the number of heads. Quality dropped slightly. **Grouped-query attention** (Ainslie et al., 2023) interpolates: query heads are split into $G$ groups, each sharing one key/value head. Llama 3 8B uses 32 query heads and 8 key/value heads, a fourfold saving with negligible quality loss. Ainslie et al. also showed that an existing multi-head checkpoint can be converted by mean-pooling its key/value heads within each group and training briefly.

DeepSeek-V2 went further with **multi-head latent attention**, caching a low-rank compressed latent from which keys and values are reconstructed, shrinking the cache further still.

:::check Why does GQA reduce decode time and not just memory?
Decoding is bandwidth-bound, and at long contexts reading the KV cache is a large share of the bytes moved per step. A fourfold smaller cache means fourfold fewer bytes read for attention.
:::

## Paging the cache

Sequences in a serving batch have different and unknown final lengths. Reserving the maximum length for each wastes most of the memory. **PagedAttention** (Kwon et al., 2023), the core of vLLM, borrows the operating system's idea of virtual memory: the cache is stored in fixed-size blocks allocated on demand, with a per-sequence block table, so fragmentation nearly disappears and sequences sharing a prompt can share its blocks. Together with **continuous batching** (adding and removing sequences from the batch at every step rather than waiting for a whole batch to finish), this raised serving throughput several-fold.

## Quantisation

Storing weights in 8 or 4 bits instead of 16 halves or quarters the bytes per token. **Symmetric absmax quantisation** maps each slice's largest magnitude to 127 and rounds everything else: $q = \operatorname{round}(w/s)$ with $s = \max|w|/127$, so the error per weight is at most $s/2$. Per-channel scales beat one scale per tensor because channels differ in magnitude.

Large models complicate this. Dettmers et al. (2022) found that beyond about 6.7 billion parameters, a few hidden dimensions carry **outlier** activations up to 20 times larger than the rest, and quantising them with everything else destroys accuracy. LLM.int8() keeps those dimensions in 16 bits. **GPTQ** (Frantar et al., 2023) quantises weights to 3 or 4 bits one column at a time, adjusting the remaining columns to compensate for each rounding error using second-order information, an idea descended from the 1990s pruning method Optimal Brain Surgeon.

:::pitfall Weight-only quantisation does not speed up prefill
Prefill is compute-bound, so reading fewer weight bytes barely helps it, and dequantising costs some arithmetic. Weight-only quantisation mainly speeds up small-batch decoding. Quantising activations too (for example to FP8) is what speeds up compute-bound phases.
:::

## Speculative decoding

If decoding wastes arithmetic, use it. A small **draft** model proposes $\gamma$ tokens; the large target model scores all of them in one forward pass, just as in prefill. Each draft token $x$ is accepted with probability $\min(1, p(x)/q(x))$, where $p$ and $q$ are the target and draft probabilities; at the first rejection, a replacement is drawn from the normalised residual $\max(0, p - q)$ and the rest are discarded. Leviathan et al. and Chen et al. (both 2023) proved that the output has *exactly* the target's distribution, so this is a free speed-up, not an approximation.

Each token is accepted with probability $1 - \operatorname{TV}(p, q)$. With per-token acceptance $\alpha$, the expected tokens per target call is $(1 - \alpha^{\gamma+1})/(1 - \alpha)$. Typical speed-ups are two to three times. Variants replace the draft model with extra prediction heads on the target itself (Medusa, EAGLE) or with retrieval from the prompt.

:::example Reading a speed-up claim
With $\alpha = 0.8$ and $\gamma = 4$, the expected yield is 3.36 tokens per target call. If a draft pass costs 5% of a target pass, each round costs $1 + 4\times0.05 = 1.2$ target-pass equivalents, so the speed-up is about $3.36/1.2\approx2.8$ times. Halve $\alpha$ to 0.4 and it falls to about 1.4 times.
:::

## What the lab builds

You implement grouped-query attention and check it reduces to multi-head and multi-query attention at the extremes, build a KV cache and verify it reproduces full attention, write per-channel int8 quantisation with its error bound, and implement speculative sampling, confirming by simulation that it reproduces the target distribution.
`,
read:[
{min:60,t:"Pope et al., Efficiently Scaling Transformer Inference (2022)",u:"https://arxiv.org/abs/2211.05102",req:true},
{min:30,t:"Ainslie et al., GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023)",u:"https://arxiv.org/abs/2305.13245",req:true},
{min:40,t:"Leviathan, Kalman and Matias, Fast Inference from Transformers via Speculative Decoding (2023)",u:"https://arxiv.org/abs/2211.17192",req:true},
{min:40,t:"Dettmers et al., LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale (2022)",u:"https://arxiv.org/abs/2208.07339",req:true},
{min:20,t:"Shazeer, Fast Transformer Decoding: One Write-Head is All You Need (2019)",u:"https://arxiv.org/abs/1911.02150",req:false},
{min:40,t:"Kwon et al., Efficient Memory Management for Large Language Model Serving with PagedAttention (2023)",u:"https://arxiv.org/abs/2309.06180",req:false},
{min:40,t:"Frantar et al., GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (2023)",u:"https://arxiv.org/abs/2210.17323",req:false}],
ex:[
{t:"num",q:md`Llama 2 7B has 32 layers, 32 key/value heads of dimension 128, and stores its cache in bf16. How many GiB of KV cache does one 4,096-token sequence need?`,a:2,tol:0,why:md`$2\times32\times32\times128\times4096\times2$ bytes $= 2^{31}$ bytes $= 2$ GiB. With 8 key/value heads (GQA, as in Llama 3 8B) it would be 0.5 GiB.`},
{t:"num",q:md`Decoding a 7-billion-parameter bf16 model at batch size 1 must read every weight once per token. On a GPU with 3.35 TB/s of memory bandwidth, what is the upper bound on tokens per second? (1 decimal place)`,a:239.3,tol:0.2,why:md`$3.35\times10^{12}/(14\times10^9)\approx239$. Decoding at small batch is memory-bound: the arithmetic units sit mostly idle, which is what batching, quantisation and speculative decoding exploit.`},
{t:"num",q:md`A draft model's tokens are each accepted with probability 0.8, independently, and it proposes 4 tokens per step. What is the expected number of tokens produced per target-model call? (4 decimal places)`,a:3.3616,tol:2e-4,why:md`$(1 - 0.8^5)/(1 - 0.8) = 3.3616$, counting the extra token the target model always contributes.`},
{t:"mc",q:md`Why does speculative sampling produce exactly the target model's distribution, not an approximation?`,o:[md`Accepting a draft token $x$ with probability $\min(1, p(x)/q(x))$ and otherwise sampling from the normalised residual $\max(0, p - q)$ makes the total probability of each token exactly $p(x)$`,"Because the draft model is trained to match the target","Because rejected tokens are resampled from the draft model","It is only exact at temperature zero"],a:0,why:md`It is a form of rejection sampling; the proof below makes it precise. Greedy decoding is the special case where acceptance means the two argmaxes agree.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Multi-query attention shares one key/value head across all query heads, shrinking the KV cache by the number of heads","Prefill (processing the prompt) is usually compute-bound, while decoding is usually memory-bound","Per-channel int8 quantisation is more accurate than a single scale per tensor when channels differ in magnitude","A KV cache changes the model's outputs slightly in exchange for speed","PagedAttention stores the KV cache in fixed-size blocks to reduce memory fragmentation"],a:[0,1,2,4],why:md`A KV cache is exact: it stores keys and values that would otherwise be recomputed identically, as the lab verifies.`},
{t:"proof",q:md`Let $p$ and $q$ be distributions on a finite set with $q(x) > 0$ wherever $p(x) > 0$. Draw $x\sim q$; accept it with probability $\min(1, p(x)/q(x))$; otherwise draw from $r(x) = \max(0, p(x) - q(x))/Z$, where $Z = \sum_x\max(0, p(x) - q(x))$. Prove that the output has distribution $p$, and that the acceptance probability is $1 - \operatorname{TV}(p, q)$.`,sol:md`The probability of accepting is $\beta = \sum_xq(x)\min(1, p(x)/q(x)) = \sum_x\min(q(x), p(x))$. Since $\sum_x\min(p, q) + \sum_x\max(0, p - q) = \sum_xp = 1$, we have $1 - \beta = Z$, and $Z = \operatorname{TV}(p, q)$ by the definition of total variation, so $\beta = 1 - \operatorname{TV}(p, q)$.

The probability of outputting $x$ is
$$\min(q(x), p(x)) + (1 - \beta)\,r(x) = \min(q(x), p(x)) + \max(0, p(x) - q(x)) = p(x),$$
because $\min(a, b) + \max(0, b - a) = b$ for all $a$ and $b$. ∎`}
],
lab:{title:"Lab: grouped-query attention, a KV cache, int8 quantisation and speculative sampling",pkgs:["numpy"],
prompt:md`1. \`softmax(z)\` over the last axis.
2. \`gqa_attention(x, Wq, Wk, Wv, n_heads, n_kv)\`: causal attention for one sequence. \`Wq\` has \`n_heads\` heads of size $d_h$; \`Wk\` and \`Wv\` have \`n_kv\` heads. Query heads are split into \`n_kv\` consecutive groups, each sharing one key/value head. Return the concatenated head outputs (no output projection).
3. \`class KVCache\` with \`step(q, k, v)\`: append \`k\` and \`v\` (vectors) and return single-head attention of \`q\` over everything cached so far, scaled by $1/\sqrt{d}$.
4. \`kv_cache_bytes(layers, n_kv, dh, seq, batch, bytes_per=2)\`.
5. \`quantize_int8(W, axis=0)\`: symmetric absmax quantisation with one scale per slice along \`axis\` (\`axis=None\` for one scale), mapping the largest magnitude to 127. Return \`(q, scale)\` with \`q\` of dtype \`int8\` and \`scale\` broadcastable to \`W\`; give all-zero slices scale 1. \`dequantize(q, scale)\` inverts it.
6. \`residual_dist(p, q)\`, \`spec_sample_one(p, q, rng)\` returning \`(token, accepted)\` (draw the draft with \`rng.choice\`, the acceptance test with \`rng.random()\`), \`acceptance_rate(p, q)\`, and \`expected_tokens(alpha, gamma)\`.`,
starter:md`import numpy as np

def softmax(z):
    pass

def gqa_attention(x, Wq, Wk, Wv, n_heads, n_kv):
    pass

class KVCache:
    def __init__(self):
        pass

    def step(self, q, k, v):
        pass

def kv_cache_bytes(layers, n_kv, dh, seq, batch, bytes_per=2):
    pass

def quantize_int8(W, axis=0):
    pass

def dequantize(q, s):
    pass

def residual_dist(p, q):
    pass

def spec_sample_one(p, q, rng):
    pass

def acceptance_rate(p, q):
    pass

def expected_tokens(alpha, gamma):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
T, d, H = 7, 16, 4; dh = d // H
x = rng.normal(size=(T, d))
Wq, Wk, Wv = (rng.normal(size=(d, d)) / 4 for _ in range(3))
def ref(x, Wq, Wk, Wv, H):
    out = []
    for h in range(H):
        sl = slice(h * dh, (h + 1) * dh)
        Q, K, V = x @ Wq[:, sl], x @ Wk[:, sl], x @ Wv[:, sl]
        S = Q @ K.T / np.sqrt(dh); S[np.triu_indices(T, 1)] = -np.inf
        P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); out.append(P @ V)
    return np.concatenate(out, 1)
assert np.allclose(gqa_attention(x, Wq, Wk, Wv, H, H), ref(x, Wq, Wk, Wv, H)), "with n_kv = n_heads GQA is ordinary multi-head attention"
Wk1, Wv1 = Wk[:, :dh], Wv[:, :dh]
o = gqa_attention(x, Wq, Wk1, Wv1, H, 1)
assert np.allclose(o, ref(x, Wq, np.tile(Wk1, H), np.tile(Wv1, H), H)), "with n_kv = 1 every query head shares one key/value head (MQA)"
Wk2, Wv2 = Wk[:, :2 * dh], Wv[:, :2 * dh]
o2 = gqa_attention(x, Wq, Wk2, Wv2, H, 2)
assert np.allclose(o2, ref(x, Wq, np.concatenate([Wk2[:, :dh]] * 2 + [Wk2[:, dh:]] * 2, 1), np.concatenate([Wv2[:, :dh]] * 2 + [Wv2[:, dh:]] * 2, 1), H)), "heads 0,1 share kv group 0; heads 2,3 share group 1"
c = KVCache(); Q, K, V = x @ Wq[:, :dh], x @ Wk[:, :dh], x @ Wv[:, :dh]
outs = np.array([c.step(Q[t], K[t], V[t]) for t in range(T)])
assert np.allclose(outs, ref(x, Wq[:, :dh], Wk[:, :dh], Wv[:, :dh], 1)), "incremental decoding with a cache equals full causal attention"
assert len(c.K) == T
assert kv_cache_bytes(32, 8, 128, 8192, 1) == 1073741824, "Llama-3-8B-like: 1 GiB of cache per 8k-token sequence in bf16"
assert kv_cache_bytes(32, 32, 128, 8192, 1) == 4 * 1073741824
W = rng.normal(size=(64, 32)); W[:, 3] *= 10; W[:, 5] = 0
q, s = quantize_int8(W, axis=0)
assert q.dtype == np.int8 and s.shape == (1, 32) and np.abs(q).max() <= 127
Wd = dequantize(q, s)
assert np.all(np.abs(Wd - W) <= s / 2 + 1e-12), "error at most half a quantisation step"
assert np.allclose(Wd[:, 5], 0)
assert np.all(np.abs(q).max(axis=0)[np.arange(32) != 5] == 127), "absmax maps to 127"
qt, st = quantize_int8(W, axis=None)
assert np.abs(Wd - W).mean() < np.abs(dequantize(qt, st) - W).mean(), "per-channel scales beat a single tensor scale when one column is an outlier"
p = np.array([0.5, 0.3, 0.15, 0.05]); qd = np.array([0.25, 0.25, 0.25, 0.25])
assert np.allclose(residual_dist(p, qd), [0.25 / 0.3, 0.05 / 0.3, 0, 0])
assert np.isclose(acceptance_rate(p, qd), 0.25 + 0.25 + 0.15 + 0.05)
r2 = np.random.default_rng(3); N = 20000; cnt = np.zeros(4); acc = 0
for _ in range(N):
    t, a = spec_sample_one(p, qd, r2); cnt[t] += 1; acc += a
assert np.abs(cnt / N - p).max() < 0.015, "speculative sampling must reproduce the target distribution exactly"
assert abs(acc / N - 0.7) < 0.015
assert np.isclose(expected_tokens(0.8, 4), (1 - 0.8 ** 5) / 0.2) and expected_tokens(1, 4) == 5
print("all good")
`,
solution:md`import numpy as np

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def gqa_attention(x, Wq, Wk, Wv, n_heads, n_kv):
    T, d = x.shape
    dh = Wq.shape[1] // n_heads
    Q = (x @ Wq).reshape(T, n_heads, dh).transpose(1, 0, 2)
    K = (x @ Wk).reshape(T, n_kv, dh).transpose(1, 0, 2)
    V = (x @ Wv).reshape(T, n_kv, dh).transpose(1, 0, 2)
    g = n_heads // n_kv
    K, V = np.repeat(K, g, axis=0), np.repeat(V, g, axis=0)
    S = Q @ K.transpose(0, 2, 1) / np.sqrt(dh)
    S = np.where(np.tril(np.ones((T, T), bool)), S, -np.inf)
    return (softmax(S) @ V).transpose(1, 0, 2).reshape(T, n_heads * dh)

class KVCache:
    def __init__(self):
        self.K = []
        self.V = []

    def step(self, q, k, v):
        self.K.append(k)
        self.V.append(v)
        K, V = np.array(self.K), np.array(self.V)
        w = softmax(K @ q / np.sqrt(len(q)))
        return w @ V

def kv_cache_bytes(layers, n_kv, dh, seq, batch, bytes_per=2):
    return 2 * layers * n_kv * dh * seq * batch * bytes_per

def quantize_int8(W, axis=0):
    s = np.abs(W).max(axis=axis, keepdims=True) / 127.0
    s = np.where(s == 0, 1.0, s)
    q = np.clip(np.round(W / s), -127, 127).astype(np.int8)
    return q, s

def dequantize(q, s):
    return q.astype(float) * s

def residual_dist(p, q):
    r = np.maximum(p - q, 0)
    return r / r.sum()

def spec_sample_one(p, q, rng):
    x = rng.choice(len(q), p=q)
    if rng.random() < min(1.0, p[x] / q[x]):
        return x, True
    return rng.choice(len(p), p=residual_dist(p, q)), False

def acceptance_rate(p, q):
    return float(np.minimum(p, q).sum())

def expected_tokens(alpha, gamma):
    if alpha == 1:
        return gamma + 1.0
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)
`}},
{id:"tf5",title:"Attention at the speed of memory: online softmax and FlashAttention",
brief:md`
## Counting bytes, not FLOPs

A GPU has a small amount of very fast on-chip memory (**SRAM**, tens of megabytes in total across the chip, with bandwidth in the tens of TB/s) and a large amount of slower **high-bandwidth memory** (HBM, tens of gigabytes at a few TB/s). Every kernel reads its inputs from HBM, computes, and writes its outputs back. If a kernel does little arithmetic per byte, its run time is set by memory traffic, and counting its FLOPs tells you almost nothing about how long it takes.

Standard attention runs as a sequence of kernels: compute $S = QK^\top$ and write it to HBM, read it back to apply the mask and softmax and write $P$, read $P$ back to compute $PV$. Each intermediate is $T\times T$ per head. At $T = 32{,}768$ with 32 heads in fp16, one layer's $P$ alone is 64 GiB. Even when it fits, moving it dominates run time: the softmax and masking steps are pure memory traffic.

Dao et al. (2022) observed that attention is **IO-bound**, and designed an algorithm, **FlashAttention**, that is exact, never writes $S$ or $P$ to HBM, and reads $Q$, $K$ and $V$ only a few times. It is now how attention is computed in essentially every training and inference stack.

## The obstacle: softmax needs the whole row

Tiling a matrix product is routine: split it into blocks that fit in SRAM and accumulate. The softmax gets in the way, because normalising row $i$ needs $\sum_je^{s_{ij}}$ over the whole row, and the numerically stable version needs the row's maximum first. That seems to require two passes over all of $S$.

## Online softmax

Milakov and Gimelshein (2018) showed that one pass suffices. Keep a running maximum $m$ and a running sum $\ell$ relative to it. When a new score $s$ arrives:
$$m' = \max(m, s),\qquad\ell' = \ell\,e^{m - m'} + e^{s - m'}.$$
If the maximum increases, the old sum is rescaled to the new reference point. The same trick extends to the output. Keep an accumulator $o$, the softmax-weighted sum of values so far; when the maximum changes, multiply $o$ by $e^{m - m'}$ before adding the new terms. After the last key, divide by $\ell$. The proof in the exercises shows the invariants hold at every step.

Two partial results over disjoint key sets, $(m_1, \ell_1, o_1)$ and $(m_2, \ell_2, o_2)$, can be **merged** by rescaling both to $m = \max(m_1, m_2)$ and adding. The merge is associative and commutative, so key blocks can be processed in any order and in parallel, and the results combined like partial sums. This is a **monoid** (a set with an associative operation and an identity, here the empty state with $m = -\infty$), and recognising that structure is what turns a sequential computation into a parallel one, the same insight behind the parallel scan in module 6.

:::check Why does the online softmax never overflow, even with logits of 1,000?
Every exponential is of a score minus a running maximum that is at least as large, so every factor is at most 1.
:::

## FlashAttention

The forward pass loops over blocks of $B_q$ query rows, loaded into SRAM. For each, it streams blocks of $B_k$ keys and values through SRAM, computes the small score block, updates the running $m$, $\ell$ and $o$, and discards the scores. At the end it writes $O$ and the per-row statistics $m$ and $\ell$. Memory traffic falls from $\Theta(Td + T^2)$ to $\Theta(T^2d^2/M)$, where $M$ is the SRAM size, and Dao et al. prove this is optimal up to constants for a range of $M$. Extra memory is linear in $T$.

For the backward pass, FlashAttention does not store $P$. It recomputes each block of $P$ from $Q$, $K$ and the saved statistics. This means *more* FLOPs than standard attention, yet the backward pass is faster, because the recomputation happens in SRAM and saves the far more expensive HBM reads. Trading cheap arithmetic for scarce memory bandwidth is the theme of this whole course's systems material.

With a causal mask, key blocks entirely in the future of a query block are skipped, halving the work.

## Later versions

**FlashAttention-2** (Dao, 2023) reorganised the loops so the outer loop is over query blocks (parallel across GPU thread blocks), cut non-matrix-multiply FLOPs, which run at a fraction of peak on tensor cores, and reached up to about 73% of theoretical peak on A100s. **FlashAttention-3** (Shah et al., 2024) targeted the H100, overlapping data movement with computation asynchronously and using FP8, and reached about 75% of peak.

For decoding, a single query row cannot keep the GPU busy. **Flash-Decoding** (split-K) splits the KV cache into chunks, computes a partial state for each chunk in parallel, and merges them with the rule above. The lab implements this merge.

:::example A roofline estimate
An H100 does about 989 TFLOP/s in dense bf16 and reads HBM at about 3.35 TB/s. A naive softmax over a $T\times T$ fp16 matrix reads and writes $4T^2$ bytes for about $5T^2$ FLOPs, an intensity near 1 FLOP/byte, roughly 300 times below the ridge point. Its run time is set entirely by memory, so fusing it into the matrix multiply, as FlashAttention does, removes its cost almost entirely.
:::

:::pitfall Exact, but not bit-identical
FlashAttention computes the same mathematical function as standard attention, but sums in a different order, so results differ in the last bits. Floating-point addition is not associative. Tests should compare with a tolerance, and fully reproducible training needs deterministic kernels, which are slower.
:::

## Why this matters beyond attention

FlashAttention changed what was possible: context lengths of 128,000 tokens and beyond became practical partly because the quadratic memory disappeared. The general lesson is to look at a computation's data movement before its arithmetic. The same lens explains kernel fusion, why activation recomputation is often worth it, and why decoding is slow, and it is the starting point for the systems course in the Hadal zone.

## What the lab builds

You write the one-pass softmax statistics and the merge rule, then a tiled attention that matches the naive reference for every block size and with a causal mask, with a test that checks you never form a block larger than $B_q\times B_k$. Finally you implement split-K decoding by merging partial states.
`,
read:[
{min:60,t:"Dao, Fu, Ermon, Rudra and Ré, FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022)",u:"https://arxiv.org/abs/2205.14135",req:true},
{min:20,t:"Milakov and Gimelshein, Online normalizer calculation for softmax (2018)",u:"https://arxiv.org/abs/1805.02867",req:true},
{min:40,t:"Dao, FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (2023)",u:"https://arxiv.org/abs/2307.08691",req:true},
{min:20,t:"Rabe and Staats, Self-attention Does Not Need O(n²) Memory (2021)",u:"https://arxiv.org/abs/2112.05682",req:false},
{min:40,t:"Shah et al., FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (2024)",u:"https://arxiv.org/abs/2407.08608",req:false},
{min:45,t:"Williams, Waterman and Patterson, Roofline: An Insightful Visual Performance Model for Multicore Architectures (2009)",u:"https://doi.org/10.1145/1498765.1498785",req:false}],
ex:[
{t:"num",q:md`How many GiB would it take to store the attention probabilities of one layer with 32 heads at a context of 32,768 tokens in fp16?`,a:64,tol:0,why:md`$32768^2\times32\times2$ bytes $= 2^{36}$ bytes $= 64$ GiB, per layer, per sequence. FlashAttention never stores this matrix.`},
{t:"num",q:md`Causal tiled attention with 128-row query and key blocks on a 8,192-token sequence. How many (query block, key block) pairs must be processed?`,a:2080,tol:0,why:md`There are 64 blocks each way; with the causal mask only pairs with key block ≤ query block matter: $64\times65/2 = 2080$, about half of $64^2 = 4096$.`},
{t:"num",q:md`An online softmax has running maximum $m = 2$ and running sum $\ell = 3$ (relative to $m$). It reads a new score of 5. What is the new $\ell$? (4 decimal places)`,a:1.149361,tol:2e-4,why:md`The maximum becomes 5, so $\ell' = 3e^{2-5} + e^{5-5} = 3e^{-3} + 1\approx1.1494$.`},
{t:"mc",q:md`FlashAttention performs more FLOPs than standard attention in the backward pass (it recomputes the scores). Why is it nonetheless several times faster?`,o:["Attention on a GPU is limited by reads and writes to high-bandwidth memory, not arithmetic; FlashAttention keeps tiles in fast on-chip SRAM and never writes the T × T matrix","It uses lower precision","It approximates the softmax","It skips the masked half of the matrix"],a:0,why:md`This is the roofline view: an operation with low arithmetic intensity is bound by memory bandwidth, so trading cheap FLOPs for expensive memory traffic wins.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["FlashAttention computes exactly the same result as standard attention, up to floating-point rounding","The online softmax needs the maximum of all scores before it can start","Partial softmax states (max, sum, output) from disjoint key blocks can be merged in any order","FlashAttention reduces the memory of the attention computation from quadratic to linear in sequence length","Split-K (Flash-Decoding) parallelises a single query over chunks of the KV cache"],a:[0,2,3,4],why:md`The point of the online softmax is that it rescales on the fly and never needs the global maximum in advance.`},
{t:"proof",q:md`For scores $s_1, s_2, \ldots$ and values $v_1, v_2, \ldots$, define after $n$ items $m_n = \max_{i\le n}s_i$, $\ell_n = \sum_{i\le n}e^{s_i - m_n}$ and $o_n = \frac1{\ell_n}\sum_{i\le n}e^{s_i - m_n}v_i$. Prove that the updates $m_{n+1} = \max(m_n, s_{n+1})$, $\ell_{n+1} = e^{m_n - m_{n+1}}\ell_n + e^{s_{n+1} - m_{n+1}}$ and $o_{n+1} = \big(e^{m_n - m_{n+1}}\ell_no_n + e^{s_{n+1} - m_{n+1}}v_{n+1}\big)/\ell_{n+1}$ maintain these definitions, so $o_n$ is the softmax-weighted average after one pass.`,sol:md`The update for $m$ is immediate. For $\ell$:
$$e^{m_n - m_{n+1}}\ell_n = \sum_{i\le n}e^{s_i - m_n}e^{m_n - m_{n+1}} = \sum_{i\le n}e^{s_i - m_{n+1}},$$
and adding $e^{s_{n+1} - m_{n+1}}$ gives $\ell_{n+1}$. For $o$: $\ell_no_n = \sum_{i\le n}e^{s_i - m_n}v_i$, so multiplying by $e^{m_n - m_{n+1}}$ rebases it to $m_{n+1}$, and adding the new term and dividing by $\ell_{n+1}$ gives $o_{n+1}$. By induction from $n = 1$ ($m_1 = s_1$, $\ell_1 = 1$, $o_1 = v_1$) the invariants hold for all $n$, and $o_n = \sum_i\operatorname{softmax}(s)_iv_i$.

The rescaling factors are at most 1, so nothing overflows. Replacing the single new item by a block, or by another partial state, gives the merge rule used by FlashAttention and by split-K decoding. ∎`}
],
lab:{title:"Lab: online softmax, tiled attention and split-K decoding",pkgs:["numpy"],
prompt:md`1. \`online_softmax_stats(x)\`: one pass over a 1-D array, returning the maximum and $\sum_ie^{x_i - \max}$ without computing the maximum first.
2. \`merge_states(a, b)\`: merge two partial states \`(m, l, o)\`, where \`o\` is the normalised output for that part. Work elementwise over leading axes, and treat \`m = -inf\` (with \`l = 0\`) as an empty state.
3. \`naive_attention(Q, K, V, causal=False)\`: the reference, scaled by $1/\sqrt{d}$.
4. \`tiled_attention(Q, K, V, Bq, Bk, causal=False)\`: loop over query blocks of \`Bq\` rows and, inside, key blocks of \`Bk\` rows, keeping a running max, sum and unnormalised output per query row. Never form a score block larger than \`Bq\` × \`Bk\`, and skip key blocks entirely in the causal future. Use the \`@\` operator for the block products.
5. \`split_kv_decode(q, K, V, splits)\`: for a single query vector, compute a partial state on each of \`np.array_split(np.arange(len(K)), splits)\` and merge them.`,
starter:md`import numpy as np

def online_softmax_stats(x):
    pass

def merge_states(a, b):
    pass

def naive_attention(Q, K, V, causal=False):
    pass

def tiled_attention(Q, K, V, Bq, Bk, causal=False):
    pass

def split_kv_decode(q, K, V, splits):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=50) * 30
m, l = online_softmax_stats(x)
assert np.isclose(m, x.max()) and np.isclose(l, np.exp(x - x.max()).sum()), "one pass gives the max and the normaliser"
assert np.isfinite(online_softmax_stats(np.array([1000.0, 999.0, 1001.0]))[1]), "no overflow"
o1, o2 = rng.normal(size=3), rng.normal(size=3)
m3, l3, o3 = merge_states((np.float64(2.0), np.float64(3.0), o1), (np.float64(5.0), np.float64(1.0), o2))
w1, w2 = 3 * np.exp(-3.0), 1.0
assert np.isclose(m3, 5) and np.isclose(l3, w1 + w2) and np.allclose(o3, (w1 * o1 + w2 * o2) / (w1 + w2))
e = (np.float64(-np.inf), np.float64(0.0), np.zeros(3))
assert np.allclose(merge_states(e, (np.float64(1.0), np.float64(2.0), o1))[2], o1), "an empty state is the identity"
T, d = 37, 8
Q, K, V = rng.normal(size=(T, d)), rng.normal(size=(T, d)), rng.normal(size=(T, 5))
for causal in (False, True):
    ref = naive_attention(Q, K, V, causal)
    for Bq, Bk in [(8, 8), (5, 16), (37, 37), (1, 3)]:
        assert np.allclose(tiled_attention(Q, K, V, Bq, Bk, causal), ref), (causal, Bq, Bk)
Qb = Q * 100
assert np.allclose(tiled_attention(Qb, K, V, 8, 8), naive_attention(Qb, K, V)), "stable with large logits"
biggest = [0]
class Spy(np.ndarray):
    def __matmul__(self, other):
        out = np.ndarray.__matmul__(self, other)
        if getattr(out, "ndim", 0) == 2: biggest[0] = max(biggest[0], out.shape[0] * out.shape[1])
        return out
tiled_attention(Q.view(Spy), K.view(Spy), V.view(Spy), 8, 8)
assert biggest[0] <= 64, "never form a score block larger than Bq x Bk (here 8 x 8), let alone the full T x T matrix"
qv = rng.normal(size=d); Kd, Vd = rng.normal(size=(100, d)), rng.normal(size=(100, 6))
ref = naive_attention(qv[None], Kd, Vd)[0]
for sp in (1, 3, 7):
    assert np.allclose(split_kv_decode(qv, Kd, Vd, sp), ref), "split-K decoding merges partial softmaxes exactly"
print("all good")
`,
solution:md`import numpy as np

def online_softmax_stats(x):
    m, l = -np.inf, 0.0
    for v in x:
        m_new = max(m, v)
        l = l * np.exp(m - m_new) + np.exp(v - m_new)
        m = m_new
    return m, l

def merge_states(a, b):
    m1, l1, o1 = a
    m2, l2, o2 = b
    m = np.maximum(m1, m2)
    c1 = np.where(np.isneginf(m1), 0.0, np.exp(m1 - m))
    c2 = np.where(np.isneginf(m2), 0.0, np.exp(m2 - m))
    l = c1 * l1 + c2 * l2
    o = (c1 * l1)[..., None] * o1 + (c2 * l2)[..., None] * o2
    return m, l, o / np.where(l == 0, 1.0, l)[..., None]

def naive_attention(Q, K, V, causal=False):
    S = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:
        S = np.where(np.tril(np.ones(S.shape, bool)), S, -np.inf)
    P = np.exp(S - S.max(axis=1, keepdims=True))
    return (P / P.sum(axis=1, keepdims=True)) @ V

def tiled_attention(Q, K, V, Bq, Bk, causal=False):
    T, d = Q.shape
    out = np.zeros((T, V.shape[1]))
    scale = 1 / np.sqrt(d)
    for i in range(0, T, Bq):
        q = Q[i:i + Bq]
        m = np.full(len(q), -np.inf)
        l = np.zeros(len(q))
        acc = np.zeros((len(q), V.shape[1]))
        for j in range(0, K.shape[0], Bk):
            if causal and j > i + len(q) - 1:
                break
            s = q @ K[j:j + Bk].T * scale
            if causal:
                qi = np.arange(i, i + len(q))[:, None]
                kj = np.arange(j, j + s.shape[1])[None, :]
                s = np.where(kj <= qi, s, -np.inf)
            m_new = np.maximum(m, s.max(axis=1))
            alpha = np.exp(m - m_new)
            p = np.exp(s - m_new[:, None])
            l = alpha * l + p.sum(axis=1)
            acc = alpha[:, None] * acc + p @ V[j:j + Bk]
            m = m_new
        out[i:i + Bq] = acc / l[:, None]
    return out

def split_kv_decode(q, K, V, splits):
    states = []
    for idx in np.array_split(np.arange(K.shape[0]), splits):
        s = K[idx] @ q / np.sqrt(len(q))
        m = s.max()
        p = np.exp(s - m)
        states.append((m, p.sum(), (p @ V[idx]) / p.sum()))
    st = states[0]
    for b in states[1:]:
        st = merge_states(st, b)
    return st[2]
`}},
{id:"tf6",title:"Beyond dense attention: mixture-of-experts and linear-time sequence models",
brief:md`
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
`,
read:[
{min:45,t:"Fedus, Zoph and Shazeer, Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity (2022)",u:"https://arxiv.org/abs/2101.03961",req:true},
{min:30,t:"Shazeer et al., Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer (2017)",u:"https://arxiv.org/abs/1701.06538",req:true},
{min:60,t:"Gu and Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces (2023)",u:"https://arxiv.org/abs/2312.00752",req:true},
{min:40,t:"Blelloch, Prefix Sums and Their Applications (1990)",u:"https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf",req:true},
{min:30,t:"Katharopoulos et al., Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention (2020)",u:"https://arxiv.org/abs/2006.16236",req:false},
{min:20,t:"Jiang et al., Mixtral of Experts (2024)",u:"https://arxiv.org/abs/2401.04088",req:false},
{min:60,t:"DeepSeek-AI, DeepSeek-V3 Technical Report (2024), sections on the MoE architecture and load balancing",u:"https://arxiv.org/abs/2412.19437",req:false},
{min:60,t:"Dao and Gu, Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (2024)",u:"https://arxiv.org/abs/2405.21060",req:false}],
ex:[
{t:"num",q:md`A model has 1.6 billion shared parameters (attention, embeddings) and 8 experts of 5.6 billion parameters each (summed over layers), with top-2 routing. How many billion parameters are active per token?`,a:12.8,tol:1e-6,why:md`$1.6 + 2\times5.6 = 12.8$ billion active out of $1.6 + 8\times5.6 = 46.4$ billion total: roughly Mixtral 8x7B's proportions. Compute per token scales with active parameters, memory with total.`},
{t:"num",q:md`With 2 experts, the fractions of tokens routed to each are $(0.75, 0.25)$ and the mean router probabilities are $(0.6, 0.4)$. What is the Switch load-balancing loss $E\sum_if_iP_i$? (2 decimal places)`,a:1.1,tol:1e-6,why:md`$2\times(0.75\times0.6 + 0.25\times0.4) = 1.1$, above the balanced minimum of 1.`},
{t:"num",q:md`A batch of 4,096 tokens is routed over 64 experts with capacity factor 1.25. What is each expert's capacity in tokens?`,a:80,tol:0,why:md`$1.25\times4096/64 = 80$. Tokens beyond an expert's capacity are dropped (passed through the residual only).`},
{t:"mc",q:md`Why can the linear recurrence $h_t = a_th_{t-1} + b_t$ be computed in $O(\log T)$ parallel steps?`,o:[md`Composing two steps gives another step of the same form, $(a_1, b_1)\circ(a_2, b_2) = (a_1a_2,\ a_2b_1 + b_2)$, and this operator is associative, so a parallel prefix scan applies`,"Because the recurrence is linear, it has a closed-form solution with no dependence on earlier steps","Because GPUs can run T steps at once","It cannot; that is why RNNs are slow"],a:0,why:md`Any associative operator admits a parallel scan (Blelloch). Nonlinear RNNs such as the LSTM have no such operator, which is why the linear recurrences of S4, Mamba and linear attention train in parallel while LSTMs could not.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Without a load-balancing mechanism, MoE routers tend to collapse onto a few experts","An MoE layer with E experts and top-1 routing costs about E times the FLOPs of a dense layer","Linear attention can be run as an RNN with a fixed-size state at inference","Mamba makes its state-space parameters depend on the input, which a fixed linear time-invariant SSM cannot do","DeepSeek-V3 balances its experts with a bias term in routing rather than relying only on an auxiliary loss"],a:[0,2,3,4],why:md`Top-1 MoE costs about the same FLOPs as one dense expert per token, which is its whole appeal: parameters grow with E, compute does not.`},
{t:"proof",q:md`Define $(a_1, b_1)\circ(a_2, b_2) = (a_1a_2,\ a_2b_1 + b_2)$. Prove that $\circ$ is associative, and that if $h_t = a_th_{t-1} + b_t$ with $h_0 = 0$, then the second component of $(a_1, b_1)\circ\cdots\circ(a_t, b_t)$ equals $h_t$.`,sol:md`Associativity: $((a_1, b_1)\circ(a_2, b_2))\circ(a_3, b_3) = (a_1a_2a_3,\ a_3(a_2b_1 + b_2) + b_3)$, and $(a_1, b_1)\circ((a_2, b_2)\circ(a_3, b_3)) = (a_1, b_1)\circ(a_2a_3,\ a_3b_2 + b_3) = (a_1a_2a_3,\ a_2a_3b_1 + a_3b_2 + b_3)$. The two agree.

Correctness, by induction on $t$: for $t = 1$ the second component is $b_1 = a_1\cdot0 + b_1 = h_1$. If the prefix up to $t$ is $(A_t, h_t)$, then $(A_t, h_t)\circ(a_{t+1}, b_{t+1}) = (A_ta_{t+1},\ a_{t+1}h_t + b_{t+1}) = (A_{t+1}, h_{t+1})$.

The element $(a, b)$ represents the affine map $h\mapsto ah + b$, and $\circ$ is composition of affine maps (apply the left, then the right), which is why it is associative. The same holds with matrices $A_t$ in place of scalars, which covers state-space models. ∎`}
],
lab:{title:"Lab: top-k routing, load balancing, capacity, and a parallel scan",pkgs:["numpy"],
prompt:md`1. \`softmax(z)\` and \`topk_router(x, Wg, k)\`: router logits $xW_g$; return \`(idx, weights, probs)\`, where \`idx\` holds each token's \`k\` highest-logit experts in decreasing order, \`weights\` is a softmax over just those \`k\` logits, and \`probs\` is the softmax over all experts.
2. \`switch_aux_loss(probs, top1)\`: $E\sum_if_iP_i$, where $f_i$ is the fraction of tokens whose top-1 expert is $i$ and $P_i$ the mean router probability for $i$.
3. \`capacity_dispatch(top1, E, capacity)\`: process tokens in order; give each token its slot index within its expert, or -1 if the expert is full.
4. \`moe_forward(x, Wg, experts, k)\`: \`experts\` is a list of \`(W1, W2)\` ReLU MLPs; return the router-weighted sum of each token's \`k\` experts' outputs.
5. \`linear_recurrence(a, b)\`: the sequential reference $h_t = a_th_{t-1} + b_t$ with $h_{-1} = 0$, for arrays of shape \`(T, ...)\`.
6. \`combine(left, right)\` and \`parallel_scan(a, b)\`: a Hillis–Steele inclusive scan, doubling the offset each round and updating all positions at once with array operations. Return \`(h, rounds)\`.`,
starter:md`import numpy as np

def softmax(z):
    pass

def topk_router(x, Wg, k):
    pass

def switch_aux_loss(probs, top1):
    pass

def capacity_dispatch(top1, E, capacity):
    pass

def moe_forward(x, Wg, experts, k):
    pass

def linear_recurrence(a, b):
    pass

def combine(left, right):
    pass

def parallel_scan(a, b):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=(10, 6)); Wg = rng.normal(size=(6, 4))
idx, w, probs = topk_router(x, Wg, 2)
L = x @ Wg
assert idx.shape == (10, 2) and np.all(idx[:, 0] == L.argmax(1)) and np.all(L[np.arange(10), idx[:, 0]] >= L[np.arange(10), idx[:, 1]])
assert np.allclose(w.sum(1), 1) and np.all(w[:, 0] >= w[:, 1]), "renormalise over the chosen experts"
assert np.allclose(w[:, 0] / w[:, 1], np.exp(L[np.arange(10), idx[:, 0]] - L[np.arange(10), idx[:, 1]]))
assert np.allclose(probs.sum(1), 1)
E = 4
pu = np.full((8, E), 0.25); t1 = np.array([0, 1, 2, 3, 0, 1, 2, 3])
assert np.isclose(switch_aux_loss(pu, t1), 1.0), "balanced routing gives the minimum value 1"
pc = np.tile([0.97, 0.01, 0.01, 0.01], (8, 1))
assert np.isclose(switch_aux_loss(pc, np.zeros(8, int)), 4 * 0.97), "collapse onto one expert is penalised"
s = capacity_dispatch(np.array([0, 0, 1, 0, 2, 0, 1]), 3, 2)
assert s.tolist() == [0, 1, 0, -1, 0, -1, 1], "first come first served; overflow tokens are dropped (-1)"
experts = [(rng.normal(size=(6, 8)), rng.normal(size=(8, 5))) for _ in range(4)]
y = moe_forward(x, Wg, experts, 2)
ref = np.zeros((10, 5))
for t in range(10):
    for j in range(2):
        W1, W2 = experts[idx[t, j]]; ref[t] += w[t, j] * (np.maximum(x[t] @ W1, 0) @ W2)
assert np.allclose(y, ref)
y1 = moe_forward(x, Wg, experts, 1)
assert np.allclose(y1[0], np.maximum(x[0] @ experts[idx[0, 0]][0], 0) @ experts[idx[0, 0]][1]), "top-1 uses weight 1"
a = rng.uniform(0.5, 1.0, size=(13, 3)); b = rng.normal(size=(13, 3))
h = linear_recurrence(a, b)
assert np.isclose(h[1, 0], a[1, 0] * b[0, 0] + b[1, 0])
for T in (1, 2, 5, 8, 13):
    hs, r = parallel_scan(a[:T], b[:T])
    assert np.allclose(hs, linear_recurrence(a[:T], b[:T])), T
    assert r == int(np.ceil(np.log2(T))) if T > 1 else r == 0, "the scan needs ceil(log2 T) rounds"
e1, e2, e3 = [(rng.normal(), rng.normal()) for _ in range(3)]
lhs = combine(combine(e1, e2), e3); rhs = combine(e1, combine(e2, e3))
assert np.allclose(lhs, rhs), "the operator must be associative, or the parallel scan is wrong"
print("all good")
`,
solution:md`import numpy as np

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def topk_router(x, Wg, k):
    logits = x @ Wg
    probs = softmax(logits)
    idx = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    w = softmax(np.take_along_axis(logits, idx, axis=1))
    return idx, w, probs

def switch_aux_loss(probs, top1):
    E = probs.shape[1]
    f = np.bincount(top1, minlength=E) / len(top1)
    P = probs.mean(axis=0)
    return float(E * np.sum(f * P))

def capacity_dispatch(top1, E, capacity):
    slot = np.full(len(top1), -1)
    used = np.zeros(E, int)
    for t, e in enumerate(top1):
        if used[e] < capacity:
            slot[t] = used[e]
            used[e] += 1
    return slot

def moe_forward(x, Wg, experts, k):
    idx, w, _ = topk_router(x, Wg, k)
    out = np.zeros((x.shape[0], experts[0][1].shape[1]))
    for e, (W1, W2) in enumerate(experts):
        rows, cols = np.nonzero(idx == e)
        if len(rows):
            out[rows] += w[rows, cols][:, None] * (np.maximum(x[rows] @ W1, 0) @ W2)
    return out

def linear_recurrence(a, b):
    h = np.zeros_like(b, dtype=float)
    prev = np.zeros(b.shape[1:])
    for t in range(len(a)):
        prev = a[t] * prev + b[t]
        h[t] = prev
    return h

def combine(left, right):
    a1, b1 = left
    a2, b2 = right
    return a1 * a2, a2 * b1 + b2

def parallel_scan(a, b):
    A = np.array(a, float)
    B = np.array(b, float)
    T, step, rounds = len(A), 1, 0
    while step < T:
        A_new, B_new = A.copy(), B.copy()
        A_new[step:], B_new[step:] = combine((A[:-step], B[:-step]), (A[step:], B[step:]))
        A, B = A_new, B_new
        step *= 2
        rounds += 1
    return B, rounds
`}},
{id:"tf7",title:"In-context learning: what a forward pass can compute",
brief:md`
## Learning without changing a weight

GPT-3's paper was titled *Language Models are Few-Shot Learners*. Shown a handful of input–output examples in its prompt, the model performed a new task with no gradient updates: its weights were fixed, and all the "learning" happened inside one forward pass. This **in-context learning** was not designed in; it emerged from next-token prediction on diverse text. Understanding *what algorithm* a forward pass runs when it learns in context is one of the central scientific questions about transformers, and it is where this course ends because it connects architecture to the interpretability and theory of the Hadal zone.

## Induction heads

Elhage et al. (2021) analysed small attention-only transformers exactly, treating the residual stream as a sum of paths. In two-layer models they found a circuit they called an **induction head**, which implements the rule: if the current token is $A$, find an earlier occurrence of $A$ and predict the token that followed it. Given "… Harry Potter … Harry", predict "Potter".

It takes two heads in different layers:

1. A **previous-token head** in layer 1 attends from each position to the one before it and writes "my predecessor was $X$" into the residual stream.
2. The **induction head** in layer 2 uses the current token as its query and those predecessor features as its keys. It therefore attends to positions whose *predecessor* matches the current token, the positions just after earlier occurrences of $A$, and its value–output circuit copies the token found there.

The second head's keys depend on the first head's output, which Elhage et al. call **K-composition**. No single layer can do this: a one-layer model can only look up tokens by their own identity, not by their neighbours'.

Olsson et al. (2022) then showed that induction heads form abruptly early in training, in a **phase change** that coincides with a sharp improvement in in-context learning, measured as how much better a model predicts token 500 than token 50. In small models they could knock out the heads and remove the ability; in large ones the evidence is correlational but consistent. More abstract versions of the same pattern, matching on meaning rather than exact tokens, appear to underlie fuzzier copying and translation.

:::check Why can't an induction head work on the first occurrence of a pattern?
It copies what followed a previous occurrence of the current token. On first sight there is no previous occurrence, so it has nothing to copy, which is why the lab tests prediction only on the repeated half of the sequence.
:::

## In-context learning as an algorithm

A cleaner setting isolates the phenomenon. Garg et al. (2022) trained transformers from scratch on prompts $(x_1, f(x_1), \ldots, x_n, f(x_n), x_q)$, with a fresh random function $f$ from a class, such as linear functions, in every prompt. The trained models predicted $f(x_q)$ about as well as the optimal estimator for the class: least squares for linear functions, with error dropping sharply once $n$ reached the dimension. They also learned sparse linear functions, decision trees and two-layer networks in context.

What are they computing? **Von Oswald et al. (2023)** gave a constructive answer. Put each example in one token, $z_i = (x_i, y_i)$, and the query as $(x_q, 0)$. A single **linear** self-attention layer with suitable weights adds to each token's last coordinate
$$-\frac\eta n\sum_iy_i\,x_i^\top x_j = -w_1^\top x_j,\qquad w_1 = \frac\eta n\sum_iy_ix_i,$$
which is exactly the weight vector after one gradient-descent step on the in-context least-squares loss from $w = 0$. Training tokens now hold residuals $y_j - w_1^\top x_j$, so a second identical layer takes a second step, and $L$ layers perform $L$ steps of gradient descent. They found that transformers trained on this task converge to weights close to this construction. Ahn et al. (2023) proved that the optimum of a one-layer linear transformer is **preconditioned** gradient descent, adapting to the data's covariance, and Akyürek et al. (2023) found that larger models move from gradient-descent-like to ridge-regression-like behaviour.

:::pitfall A construction is not an explanation of GPT-4
These results establish what attention *can* compute and what small models trained on synthetic tasks *do* compute. Real language models trained on text are far messier, and whether anything like gradient descent happens inside them is disputed. Treat the constructions as existence proofs that reframe the question, not as answers to it.
:::

## Other lenses

**Bayesian inference.** Xie et al. (2022) modelled pre-training text as generated from latent "concepts" (topics, formats, tasks). A model that predicts such text well must infer the concept from context, so a prompt of examples is evidence that sharpens its posterior over tasks. In-context learning is then implicit Bayesian inference, **task location** rather than learning something new.

**Empirical surprises.** Min et al. (2022) found that replacing demonstration labels with random ones hurt performance on many classification tasks far less than expected: much of the benefit came from showing the input distribution, label space and format. Later work showed that larger models *can* follow flipped or semantically unrelated labels, so the reliance on labels grows with scale.

## From in-context learning to everything else

In-context learning is why prompting works, why few-shot examples and chain-of-thought help (DE 502), and why retrieval-augmented generation can inject knowledge at inference time (DE 504). Induction heads are the founding example of **mechanistic interpretability** (DE 505), which reverse-engineers networks into circuits. The idea that a fixed network can run a learning algorithm in its activations, sometimes called **mesa-optimisation**, is also a central concern of alignment research (DE 506): if a model can learn and optimise at inference time, we need to know what objective it is optimising.

:::example Seeing it yourself
Take any small open model and feed it a random sequence of tokens repeated twice. Per-token loss on the second copy drops to nearly zero: that is induction. Plotting each head's attention on the second copy usually reveals heads attending to the position one after the previous occurrence of the current token, the signature of an induction head.
:::

## What the lab builds

You implement gradient descent for in-context least squares, the token construction, and a linear self-attention layer, then verify that $L$ stacked layers with von Oswald's weights reproduce $L$ gradient-descent steps exactly. Finally you hand-build a two-layer induction head from one-hot embeddings and check that it predicts every token of a repeated sequence perfectly, and fails on the first pass as it should.
`,
read:[
{min:60,t:"Olsson et al., In-context Learning and Induction Heads (2022)",u:"https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html",req:true},
{min:45,t:"von Oswald et al., Transformers Learn In-Context by Gradient Descent (2023)",u:"https://arxiv.org/abs/2212.07677",req:true},
{min:40,t:"Garg, Tsipras, Liang and Valiant, What Can Transformers Learn In-Context? A Case Study of Simple Function Classes (2022)",u:"https://arxiv.org/abs/2208.01066",req:true},
{min:90,t:"Elhage et al., A Mathematical Framework for Transformer Circuits (2021)",u:"https://transformer-circuits.pub/2021/framework/index.html",req:false},
{min:40,t:"Akyürek et al., What Learning Algorithm is In-Context Learning? Investigations with Linear Models (2023)",u:"https://arxiv.org/abs/2211.15661",req:false},
{min:30,t:"Xie, Raghunathan, Liang and Ma, An Explanation of In-context Learning as Implicit Bayesian Inference (2022)",u:"https://arxiv.org/abs/2111.02080",req:false},
{min:30,t:"Min et al., Rethinking the Role of Demonstrations: What Makes In-Context Learning Work? (2022)",u:"https://arxiv.org/abs/2202.12837",req:false}],
ex:[
{t:"num",q:md`Context examples $x_1 = (1, 0)$ with $y_1 = 2$ and $x_2 = (0, 1)$ with $y_2 = 4$. One step of gradient descent on $\frac1{2n}\sum_i(w^\top x_i - y_i)^2$ from $w = 0$ with step size 1 is applied. What does the result predict for $x_q = (1, 1)$?`,a:3,tol:1e-9,why:md`$w_1 = \frac1n\sum_iy_ix_i = \tfrac12(2, 4) = (1, 2)$, so the prediction is 3. The lab's one-layer linear attention computes exactly this.`},
{t:"num",q:md`Noiseless linear regression in 20 dimensions. What is the smallest number of in-context examples from which least squares recovers the weight vector exactly (with probability 1 for Gaussian inputs)?`,a:20,tol:0,why:md`With $n\ge d$ generic examples, $X^\top X$ is invertible. Garg et al. found transformers trained on this task match least squares, with error falling sharply at $n = d$.`},
{t:"num",q:md`Olsson et al. measure in-context learning as the loss at token 500 minus the loss at token 50. If these are 2.8 and 3.2 nats, what is the score?`,a:-0.4,tol:1e-9,why:md`$2.8 - 3.2 = -0.4$: later tokens are predicted 0.4 nats better thanks to the context. This score jumps during the training phase where induction heads form.`},
{t:"mc",q:md`How does an induction head predict the next token after "… A B … A"?`,o:["A previous-token head writes each position's predecessor into it; the induction head's query (the current A) then matches the position whose predecessor was A, and copies that position's token, B","It memorises bigram statistics from training","It attends to the first token in the context","It uses the positional encoding to count tokens"],a:0,why:md`This is K-composition across two layers: the second head's keys are built from the first head's output. The lab builds it by hand with one-hot embeddings.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["In-context learning updates the model's weights","Induction heads appear abruptly during training, at the same time as a drop in in-context loss","A single linear self-attention layer can implement one step of gradient descent on in-context least squares","Min et al. found that randomising demonstration labels hurts some tasks less than expected","Transformers can only learn linear functions in context"],a:[1,2,3],why:md`In-context learning happens entirely in the forward pass; weights are fixed. Garg et al. also show in-context learning of sparse linear functions, decision trees and small neural networks.`},
{t:"proof",q:md`Tokens are columns $z_i = (x_i, y_i)\in\mathbb R^{d+1}$ for $i = 1, \ldots, n$, plus a query column $(x_q, 0)$. A linear self-attention layer maps each column $z_j$ to $z_j + \frac1n\sum_{i=1}^nPz_i\,(z_i^\top Qz_j)$. With $P = -e_{d+1}e_{d+1}^\top$ and $Q = \begin{pmatrix}\eta I_d & 0\\0 & 0\end{pmatrix}$, prove that the query's last coordinate becomes $-w_1^\top x_q$, where $w_1$ is one gradient-descent step from $w = 0$ with step size $\eta$, and that each training token's last coordinate becomes the residual $y_j - w_1^\top x_j$.`,sol:md`$Pz_i = -y_ie_{d+1}$, so only the last coordinate changes. $z_i^\top Qz_j = \eta x_i^\top x_j$. Hence the last coordinate of column $j$ changes by $-\frac\eta n\sum_iy_ix_i^\top x_j = -w_1^\top x_j$, where $w_1 = \frac\eta n\sum_iy_ix_i$.

Gradient descent on $L(w) = \frac1{2n}\sum_i(w^\top x_i - y_i)^2$ from $w = 0$ gives $w_1 = -\eta\nabla L(0) = \frac\eta n\sum_iy_ix_i$, the same vector.

So the query's last coordinate goes from 0 to $-w_1^\top x_q$, and each training token's from $y_j$ to $y_j - w_1^\top x_j$. Since the next identical layer sees these residuals as targets, it applies a gradient step at $w_1$; stacking $L$ layers implements $L$ steps, as the lab verifies. ∎`}
],
lab:{title:"Lab: linear attention as gradient descent, and a hand-built induction head",pkgs:["numpy"],
prompt:md`1. \`gd_predictions(X, y, xq, eta, steps)\`: gradient descent on $\frac1{2n}\|Xw - y\|^2$ from $w = 0$; return the list of predictions $w_t^\top x_q$ after each step.
2. \`build_tokens(X, y, xq)\`: the \`(d + 1, n + 1)\` matrix whose columns are $(x_i, y_i)$ followed by $(x_q, 0)$.
3. \`lsa_layer(E, P, Q)\`: $E + \frac1nPEME^\top QE$, where $M$ is the identity with the last diagonal entry zeroed, so keys and values come only from the $n$ context tokens.
4. \`gd_weights(d, eta)\`: the \`(P, Q)\` of the construction in the exercises, and \`lsa_predictions(X, y, xq, eta, layers)\`: apply the layer repeatedly, returning $-E_{d+1, n+1}$ after each layer.
5. \`softmax_rows(S)\` and \`induction_head(tokens, V, beta=20.0)\`: with one-hot token embeddings, layer 1 attends (causally, scores $\beta$ on the previous position and 0 elsewhere) to copy each position's previous token, with position 0 getting zeros. Layer 2 scores $\beta\,\text{onehot}(t_i)\cdot\text{prev}_j$ for $j\le i$ and returns the attention-weighted one-hot tokens: a \`(T, V)\` matrix of next-token predictions.`,
starter:md`import numpy as np

def gd_predictions(X, y, xq, eta, steps):
    pass

def build_tokens(X, y, xq):
    pass

def lsa_layer(E, P, Q):
    pass

def gd_weights(d, eta):
    pass

def lsa_predictions(X, y, xq, eta, layers):
    pass

def softmax_rows(S):
    pass

def induction_head(tokens, V, beta=20.0):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
n, d = 20, 4
X = rng.normal(size=(n, d)); wstar = rng.normal(size=d); y = X @ wstar; xq = rng.normal(size=d)
g = gd_predictions(X, y, xq, 0.3, 3)
assert np.isclose(g[0], 0.3 * (y @ X) @ xq / n), "one step from zero gives w = (eta/n) X^T y"
assert abs(gd_predictions(X, y, xq, 0.3, 300)[-1] - wstar @ xq) < 1e-6, "many steps converge to the least-squares answer"
E = build_tokens(X, y, xq)
assert E.shape == (d + 1, n + 1) and np.allclose(E[:d, 0], X[0]) and E[d, 0] == y[0] and np.allclose(E[:d, -1], xq) and E[d, -1] == 0
P0 = np.zeros((d + 1, d + 1)); assert np.allclose(lsa_layer(E, P0, np.eye(d + 1)), E), "residual connection"
Pt, Qt = rng.normal(size=(d + 1, d + 1)), rng.normal(size=(d + 1, d + 1))
out = lsa_layer(E, Pt, Qt)
ref = E.copy()
for j in range(n + 1):
    upd = sum(Pt @ E[:, i] * (E[:, i] @ Qt @ E[:, j]) for i in range(n)) / n
    ref[:, j] += upd
assert np.allclose(out, ref), "keys and values come from the n context tokens only; every column is updated"
P, Q = gd_weights(d, 0.3)
assert P.shape == Q.shape == (d + 1, d + 1)
lp = lsa_predictions(X, y, xq, 0.3, 5)
assert np.allclose(lp, gd_predictions(X, y, xq, 0.3, 5)), "L linear-attention layers implement L steps of gradient descent"
E1 = lsa_layer(E, P, Q)
w1 = 0.3 * X.T @ y / n
assert np.allclose(E1[d, :n], y - X @ w1), "training tokens now hold residuals"
V = 30; blk = rng.permutation(V)[:25]
seq = np.concatenate([blk, blk])
Pr = induction_head(seq, V)
assert Pr.shape == (50, V) and np.allclose(Pr.sum(1), 1)
acc = np.mean([Pr[t].argmax() == seq[t + 1] for t in range(25, 49)])
assert acc == 1.0, "on the repeat, the head predicts the token that followed the last occurrence"
assert np.mean([Pr[t].max() for t in range(25, 49)]) > 0.9
first = np.mean([Pr[t].argmax() == seq[t + 1] for t in range(0, 24)])
assert first < 0.3, "and on the first pass it has nothing to copy"
print("all good")
`,
solution:md`import numpy as np

def gd_predictions(X, y, xq, eta, steps):
    w = np.zeros(X.shape[1])
    preds = []
    for _ in range(steps):
        w = w - eta * X.T @ (X @ w - y) / len(y)
        preds.append(float(w @ xq))
    return preds

def build_tokens(X, y, xq):
    Z = np.hstack([X, y[:, None]])
    q = np.append(xq, 0.0)
    return np.vstack([Z, q]).T

def lsa_layer(E, P, Q):
    n = E.shape[1] - 1
    M = np.eye(n + 1)
    M[n, n] = 0
    return E + P @ E @ M @ E.T @ Q @ E / n

def gd_weights(d, eta):
    P = np.zeros((d + 1, d + 1))
    P[d, d] = -1.0
    Q = np.zeros((d + 1, d + 1))
    Q[:d, :d] = eta * np.eye(d)
    return P, Q

def lsa_predictions(X, y, xq, eta, layers):
    E = build_tokens(X, y, xq)
    P, Q = gd_weights(X.shape[1], eta)
    preds = []
    for _ in range(layers):
        E = lsa_layer(E, P, Q)
        preds.append(float(-E[-1, -1]))
    return preds

def softmax_rows(S):
    S = S - S.max(axis=-1, keepdims=True)
    e = np.exp(S)
    return e / e.sum(axis=-1, keepdims=True)

def induction_head(tokens, V, beta=20.0):
    T = len(tokens)
    onehot = np.eye(V)[tokens]
    causal = np.tril(np.ones((T, T), bool))
    pos = np.arange(T)
    S1 = beta * (pos[None, :] == pos[:, None] - 1)
    S1 = np.where(causal, S1, -np.inf)
    prev = softmax_rows(S1) @ onehot
    prev[0] = 0
    S2 = beta * (onehot @ prev.T)
    S2 = np.where(causal, S2, -np.inf)
    return softmax_rows(S2) @ onehot
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`Ignoring embeddings, biases and norms, roughly how many parameters does a 24-layer transformer with $d = 1024$ and a $4d$ MLP have? (in millions, nearest whole number)`,a:302,tol:1,why:md`$24\times12\times1024^2\approx301.99$ million.`},
{t:"num",q:md`A model with 32 layers, 8 key/value heads of dimension 128, and a bf16 cache serves a batch of 16 sequences of 8,192 tokens. How many GiB is the KV cache?`,a:16,tol:0,why:md`$2\times32\times8\times128\times8192\times16\times2$ bytes $= 2^{34}$ bytes $= 16$ GiB.`},
{t:"num",q:md`Draft and target distributions over three tokens are $q = (0.5, 0.3, 0.2)$ and $p = (0.2, 0.5, 0.3)$. What is the probability that a speculative draft token is accepted?`,a:0.7,tol:1e-9,why:md`$\sum\min(p, q) = 0.2 + 0.3 + 0.2 = 0.7 = 1 - \operatorname{TV}(p, q)$.`},
{t:"num",q:md`How many training FLOPs, by $6ND$, does a 70-billion-parameter model trained on 15 trillion tokens take? (give the answer in units of $10^{24}$)`,a:6.3,tol:1e-6,why:md`$6\times7\times10^{10}\times1.5\times10^{13} = 6.3\times10^{24}$.`},
{t:"num",q:md`An online softmax has $m = 4$ and $\ell = 2$, then reads a score of 1. What is the new $\ell$? (4 decimal places)`,a:2.049787,tol:2e-4,why:md`The maximum stays 4: $\ell' = 2 + e^{1-4}\approx2.0498$.`},
{t:"mc",q:md`Which change most reduces KV-cache memory without changing the number of query heads?`,o:["Grouped-query attention with fewer key/value heads","Using RoPE instead of learned positions","Pre-norm instead of post-norm","Replacing GELU with SwiGLU"],a:0,why:md`The cache size is proportional to the number of key/value heads.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["RoPE scores depend on positions only through their difference","FlashAttention is an approximation to attention","A top-2 MoE layer's per-token compute is roughly that of two expert MLPs","Speculative decoding with an exact acceptance rule leaves the output distribution unchanged","Decoding at batch size 1 is usually compute-bound"],a:[0,2,3],why:md`FlashAttention is exact. Small-batch decoding is memory-bound.`},
{t:"proof",q:md`Show that a causal attention layer's output at position $t$ is unchanged by appending tokens after position $t$, and use this to justify the KV cache.`,sol:md`With the causal mask, the output at $t$ is $\sum_{s\le t}\operatorname{softmax}_s(q_t^\top k_s/\sqrt{d})v_s$, which involves only $x_1, \ldots, x_t$ (through $q_t$, $k_s$, $v_s$ for $s\le t$). Appending tokens after $t$ changes none of these, so the output at $t$ is unchanged; by induction over layers (each layer's input at positions $\le t$ is unchanged) the same holds for the whole network.

Therefore, when generating token $t + 1$, the keys and values at positions $\le t$ in every layer are the same as when they were first computed. Storing them (the KV cache) and computing only the new position's query, key and value gives exactly the same output as rerunning the full sequence, at $O(t)$ rather than $O(t^2)$ cost per step. ∎`}
]},
project:{hours:30,title:"Train a GPT from scratch",
brief:md`Build, train and serve a small decoder-only language model, writing every core component yourself. This is the Abyssal zone's capstone and is modelled on Stanford CS336's first assignments.

**Requirements**

1. **Tokenizer.** Train a byte-level BPE tokenizer (DE 204) with a vocabulary of 8,000 to 16,000 on your corpus (for example TinyStories or a slice of FineWeb-Edu).
2. **Model.** In PyTorch, using only tensor operations and \`torch.nn.Parameter\` (no \`nn.Transformer\`, no \`nn.MultiheadAttention\`): RMSNorm, RoPE, causal multi-head attention, SwiGLU, pre-norm residual blocks, tied embeddings. Test your attention against a naive reference.
3. **Training.** Your own AdamW with cosine schedule and warmup, gradient clipping, mixed precision, gradient accumulation and sequence packing. Train a model of 20 to 120 million parameters on a single GPU (free notebook GPUs suffice for the low end) for at least $20\times$ its parameter count in tokens.
4. **Experiments.** At least three ablations at small scale, such as pre-norm vs post-norm, RoPE vs learned positions, SwiGLU vs GELU, or a learning-rate sweep, each with loss curves.
5. **Scaling.** Train four or more model sizes at a fixed compute ratio and fit a power law to final loss vs compute (DE 401 module 7).
6. **Inference.** Implement a KV cache and confirm it matches uncached generation; implement nucleus sampling; measure tokens per second with and without the cache.
7. **Evaluation.** Validation perplexity, and a qualitative sample set across temperatures.

**Write-up (five pages):** architecture and training details, loss curves, ablations, the scaling fit, inference measurements and what surprised you.`,
rubric:["Own BPE tokenizer and from-scratch transformer components, tested","Correct training loop: AdamW, schedule, clipping, mixed precision, packing","At least three controlled ablations with curves","Scaling fit across four or more sizes","Working KV cache verified against uncached generation, with timing","Clear write-up with honest analysis"]}
});
