import sys; sys.path.insert(0,'/tmp/gen')
from common import *
LABDIR[0]='/tmp/tflab'
AX="https://arxiv.org/abs/"
mods=[]
mods.append(r'''{id:"tf1",title:"The transformer block, exactly",
brief:md`x`,
'''+reads(
rd(60,"Vaswani et al., Attention Is All You Need (2017)",AX+"1706.03762",True),
rd(60,"Phuong and Hutter, Formal Algorithms for Transformers (2022)",AX+"2207.09238",True),
rd(30,"Xiong et al., On Layer Normalization in the Transformer Architecture (2020)",AX+"2002.04745",True),
rd(15,"Shazeer, GLU Variants Improve Transformer (2020)",AX+"2002.05202",False),
rd(20,"Zhang and Sennrich, Root Mean Square Layer Normalization (2019)",AX+"1910.07467",False),
rd(120,"Karpathy, nanoGPT (code) and the accompanying lecture Let's build GPT","https://github.com/karpathy/nanoGPT",False))+r'''ex:[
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
'''+lab("Lab: a pre-norm transformer block with hand-derived attention gradients",r'''1. \`layer_norm(x, g, b, eps=1e-5)\` and \`rms_norm(x, g, eps=1e-6)\` over the last axis.
2. \`gelu(x)\` (the tanh approximation), \`silu(x)\` and \`swiglu(x, W1, W3, W2)\` $= (\operatorname{silu}(xW_1)\odot xW_3)W_2$.
3. \`causal_attention(x, Wq, Wk, Wv, Wo, heads)\`: multi-head causal self-attention for one sequence \`x\` of shape \`(T, d)\`. Head $h$ uses columns $h\,d_h$ to $(h + 1)d_h - 1$ of the projections, where $d_h = d/\text{heads}$. Return \`(out, cache)\`, where \`cache\` holds whatever your backward pass needs.
4. \`attention_backward(dout, cache)\`: return \`(dx, dWq, dWk, dWv, dWo)\`. Derive the softmax backward yourself: $dS = P\odot(dP - \operatorname{rowsum}(dP\odot P))$.
5. \`block_forward(x, p, heads)\`: $h = x + \operatorname{Attn}(\operatorname{RMSNorm}(x))$ then $h + \operatorname{SwiGLU}(\operatorname{RMSNorm}(h))$, with parameters in the dictionary \`p\` under keys \`g1, Wq, Wk, Wv, Wo, g2, W1, W3, W2\`.

The tests compare with a reference, check causality, check all five gradients against finite differences, and confirm that a block with zeroed output projections is the identity map.''',"tf1_sol.py","tf1_test.py")+r'''},''')
mods.append(r'''{id:"tf2",title:"Position: sinusoids, RoPE, ALiBi and context extension",
brief:md`x`,
'''+reads(
rd(45,"Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding (2021)",AX+"2104.09864",True),
rd(40,"Press, Smith and Lewis, Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (2022)",AX+"2108.12409",True),
rd(40,"Chen, Wong, Chen and Tian, Extending Context Window of Large Language Models via Positional Interpolation (2023)",AX+"2306.15595",True),
rd(40,"Peng, Quesnelle, Fan and Shippole, YaRN: Efficient Context Window Extension of Large Language Models (2023)",AX+"2309.00071",False),
rd(40,"Kazemnejad et al., The Impact of Positional Encoding on Length Generalization in Transformers (2023)",AX+"2305.19466",False))+r'''ex:[
{t:"num",q:md`With RoPE, head dimension 128 and base 10,000, what is the wavelength in tokens of the slowest-rotating pair (index $i = 63$)? (nearest whole number)`,a:54410,tol:1,why:md`$2\pi\cdot10000^{126/128}\approx54{,}410$. Pairs rotate with wavelengths from $2\pi$ up to this, a geometric ladder of frequencies like the hands of a many-handed clock.`},
{t:"num",q:md`In ALiBi with 8 heads, the first head's slope is $\tfrac12$. What bias is added to its score between a query and a key 10 positions earlier?`,a:-5,tol:1e-9,why:md`$-\tfrac12\times10 = -5$. The penalty grows linearly with distance, a recency prior that differs in strength across heads.`},
{t:"num",q:md`NTK-aware scaling extends RoPE by a factor $s$ by changing the base to $b' = b\,s^{d/(d - 2)}$. What is $b'$ for $b = 10{,}000$, $d = 128$ and $s = 4$? (nearest whole number)`,a:40890,tol:1,why:md`$10000\times4^{128/126}\approx40{,}890$. This leaves the fastest pair unchanged and slows the slowest by exactly $s$, interpolating in between.`},
{t:"mc",q:md`Why does position interpolation (dividing positions by $s$) extend context more reliably than simply running RoPE on longer sequences?`,o:["Extrapolation feeds the low-frequency pairs rotation angles never seen in training, which can produce arbitrarily large attention scores; interpolation keeps every angle inside the trained range","Interpolation makes attention cheaper","Interpolation removes the need for positional information","Extrapolation changes the vocabulary"],a:0,why:md`Chen et al. bound the interpolated scores and show extrapolated ones can blow up. A short fine-tune (about 1,000 steps in their experiments) then adapts the model to the denser positions.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["RoPE makes the query-key score depend on positions only through their difference","RoPE is applied to the values as well as the queries and keys","ALiBi adds no learned parameters","Learned absolute position embeddings cannot represent positions beyond the trained maximum","Sinusoidal encodings are added to the token embeddings at the input"],a:[0,2,3,4],why:md`RoPE rotates only queries and keys. ALiBi's slopes are fixed by a formula, not learned.`},
{t:"proof",q:md`Let $R(\phi)$ be the $2\times2$ rotation by angle $\phi$. RoPE maps a query $q$ at position $m$ to $R(m\theta)q$ and a key $k$ at position $n$ to $R(n\theta)k$ (for one pair of dimensions). Prove that their dot product equals $q^\top R((n - m)\theta)k$, and deduce that the score is unchanged when both positions shift by the same amount.`,sol:md`Rotations satisfy $R(\alpha)^\top = R(-\alpha)$ and $R(\alpha)R(\beta) = R(\alpha + \beta)$. So
$$(R(m\theta)q)^\top(R(n\theta)k) = q^\top R(-m\theta)R(n\theta)k = q^\top R((n - m)\theta)k.$$
Replacing $m, n$ by $m + c, n + c$ leaves $n - m$ unchanged, so the score is unchanged. With $d/2$ pairs, each with its own $\theta_i$, the full score is a sum of such terms and has the same property. Because rotations preserve norms, RoPE also never changes $\|q\|$ or $\|k\|$; position enters only through relative angle. ∎`}
],
'''+lab("Lab: RoPE, ALiBi and context extension",r'''1. \`rope_angles(positions, d, base=10000.0, scale=1.0)\`: a \`(len(positions), d/2)\` array of angles $(p/s)\,b^{-2i/d}$.
2. \`apply_rope(x, positions, base=10000.0, scale=1.0)\`: rotate each pair of dimensions $(0, 1), (2, 3), \ldots$ of every row of \`x\` counter-clockwise by its angle.
3. \`rope_scores(q, k, base=10000.0, scale=1.0)\`: the \`(T, T)\` matrix of rotated query-key dot products, with row $t$ at position $t$.
4. \`alibi_slopes(heads)\`: the geometric sequence $2^{-8i/\text{heads}}$ for $i = 1, \ldots, \text{heads}$.
5. \`alibi_bias(T, heads)\`: a \`(heads, T, T)\` array with $-m_h(i - j)$ for $j\le i$ and $-\infty$ above the diagonal.
6. \`ntk_base(base, d, s)\` and \`rope_wavelengths(d, base=10000.0)\` $= 2\pi b^{2i/d}$.''',"tf2_sol.py","tf2_test.py")+r'''},''')
mods.append(r'''{id:"tf3",title:"Training a language model: data, losses, precision and compute",
brief:md`x`,
'''+reads(
rd(60,"Radford et al., Language Models are Unsupervised Multitask Learners (GPT-2, 2019)","https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf",True),
rd(60,"Brown et al., Language Models are Few-Shot Learners (GPT-3, 2020)",AX+"2005.14165",True),
rd(30,"Micikevicius et al., Mixed Precision Training (2018)",AX+"1710.03740",True),
rd(90,"Grattafiori et al., The Llama 3 Herd of Models (2024), sections on pre-training data, scaling and infrastructure",AX+"2407.21783",True),
rd(20,"Kalamkar et al., A Study of BFLOAT16 for Deep Learning Training (2019)",AX+"1905.12322",False),
rd(30,"Krell et al., Efficient Sequence Packing without Cross-contamination (2021)",AX+"2107.02027",False),
rd(180,"Stanford CS336 Language Modeling from Scratch (lectures and assignments)","https://stanford-cs336.github.io/spring2025/",False))+r'''ex:[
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
'''+lab("Lab: sequence packing, masked losses, gradient accumulation and bfloat16",r'''1. \`pack_sequences(docs, ctx, eos)\`: append \`eos\` to each document, concatenate, and cut into rows of length \`ctx\`, dropping the incomplete final row. Return \`(tokens, doc_ids)\`, both \`(rows, ctx)\` integer arrays; each \`eos\` belongs to the document it ends.
2. \`document_mask(doc_ids)\`: for one row, the \`(T, T)\` boolean mask that is causal and allows attention only within a document.
3. \`masked_xent(logits, targets, mask)\`: mean cross-entropy over positions where \`mask\` is 1, returning \`(loss, dlogits)\`.
4. \`combine_microbatch_grads(grads, ntokens)\`: combine micro-batch gradients of mean losses into the gradient of the full batch's mean loss.
5. \`bf16_round(x)\`: round float32 values to the nearest bfloat16 (round half to even), returned as float32. Work on the bits: view as \`uint32\`, add \`0x7FFF\` plus the lowest kept bit, and clear the low 16 bits.
6. \`bf16_accumulate(x0, delta, n)\`: start from \`bf16_round(x0)\` and add \`delta\` \`n\` times, rounding to bfloat16 after each addition. Return a Python float.
7. \`train_flops(n_params, n_tokens)\` $= 6ND$.''',"tf3_sol.py","tf3_test.py")+r'''},''')
mods.append(r'''{id:"tf4",title:"Efficient inference: KV caches, grouped queries, quantisation and speculative decoding",
brief:md`x`,
'''+reads(
rd(60,"Pope et al., Efficiently Scaling Transformer Inference (2022)",AX+"2211.05102",True),
rd(30,"Ainslie et al., GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023)",AX+"2305.13245",True),
rd(40,"Leviathan, Kalman and Matias, Fast Inference from Transformers via Speculative Decoding (2023)",AX+"2211.17192",True),
rd(40,"Dettmers et al., LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale (2022)",AX+"2208.07339",True),
rd(20,"Shazeer, Fast Transformer Decoding: One Write-Head is All You Need (2019)",AX+"1911.02150",False),
rd(40,"Kwon et al., Efficient Memory Management for Large Language Model Serving with PagedAttention (2023)",AX+"2309.06180",False),
rd(40,"Frantar et al., GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (2023)",AX+"2210.17323",False))+r'''ex:[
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
'''+lab("Lab: grouped-query attention, a KV cache, int8 quantisation and speculative sampling",r'''1. \`softmax(z)\` over the last axis.
2. \`gqa_attention(x, Wq, Wk, Wv, n_heads, n_kv)\`: causal attention for one sequence. \`Wq\` has \`n_heads\` heads of size $d_h$; \`Wk\` and \`Wv\` have \`n_kv\` heads. Query heads are split into \`n_kv\` consecutive groups, each sharing one key/value head. Return the concatenated head outputs (no output projection).
3. \`class KVCache\` with \`step(q, k, v)\`: append \`k\` and \`v\` (vectors) and return single-head attention of \`q\` over everything cached so far, scaled by $1/\sqrt{d}$.
4. \`kv_cache_bytes(layers, n_kv, dh, seq, batch, bytes_per=2)\`.
5. \`quantize_int8(W, axis=0)\`: symmetric absmax quantisation with one scale per slice along \`axis\` (\`axis=None\` for one scale), mapping the largest magnitude to 127. Return \`(q, scale)\` with \`q\` of dtype \`int8\` and \`scale\` broadcastable to \`W\`; give all-zero slices scale 1. \`dequantize(q, scale)\` inverts it.
6. \`residual_dist(p, q)\`, \`spec_sample_one(p, q, rng)\` returning \`(token, accepted)\` (draw the draft with \`rng.choice\`, the acceptance test with \`rng.random()\`), \`acceptance_rate(p, q)\`, and \`expected_tokens(alpha, gamma)\`.''',"tf4_sol.py","tf4_test.py",st="tf4_starter.py")+r'''},''')
mods.append(r'''{id:"tf5",title:"Attention at the speed of memory: online softmax and FlashAttention",
brief:md`x`,
'''+reads(
rd(60,"Dao, Fu, Ermon, Rudra and Ré, FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022)",AX+"2205.14135",True),
rd(20,"Milakov and Gimelshein, Online normalizer calculation for softmax (2018)",AX+"1805.02867",True),
rd(40,"Dao, FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (2023)",AX+"2307.08691",True),
rd(20,"Rabe and Staats, Self-attention Does Not Need O(n²) Memory (2021)",AX+"2112.05682",False),
rd(40,"Shah et al., FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (2024)",AX+"2407.08608",False),
rd(45,"Williams, Waterman and Patterson, Roofline: An Insightful Visual Performance Model for Multicore Architectures (2009)","https://doi.org/10.1145/1498765.1498785",False))+r'''ex:[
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
'''+lab("Lab: online softmax, tiled attention and split-K decoding",r'''1. \`online_softmax_stats(x)\`: one pass over a 1-D array, returning the maximum and $\sum_ie^{x_i - \max}$ without computing the maximum first.
2. \`merge_states(a, b)\`: merge two partial states \`(m, l, o)\`, where \`o\` is the normalised output for that part. Work elementwise over leading axes, and treat \`m = -inf\` (with \`l = 0\`) as an empty state.
3. \`naive_attention(Q, K, V, causal=False)\`: the reference, scaled by $1/\sqrt{d}$.
4. \`tiled_attention(Q, K, V, Bq, Bk, causal=False)\`: loop over query blocks of \`Bq\` rows and, inside, key blocks of \`Bk\` rows, keeping a running max, sum and unnormalised output per query row. Never form a score block larger than \`Bq\` × \`Bk\`, and skip key blocks entirely in the causal future. Use the \`@\` operator for the block products.
5. \`split_kv_decode(q, K, V, splits)\`: for a single query vector, compute a partial state on each of \`np.array_split(np.arange(len(K)), splits)\` and merge them.''',"tf5_sol.py","tf5_test.py")+r'''},''')
mods.append(r'''{id:"tf6",title:"Beyond dense attention: mixture-of-experts and linear-time sequence models",
brief:md`x`,
'''+reads(
rd(45,"Fedus, Zoph and Shazeer, Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity (2022)",AX+"2101.03961",True),
rd(30,"Shazeer et al., Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer (2017)",AX+"1701.06538",True),
rd(60,"Gu and Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces (2023)",AX+"2312.00752",True),
rd(40,"Blelloch, Prefix Sums and Their Applications (1990)","https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf",True),
rd(30,"Katharopoulos et al., Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention (2020)",AX+"2006.16236",False),
rd(20,"Jiang et al., Mixtral of Experts (2024)",AX+"2401.04088",False),
rd(60,"DeepSeek-AI, DeepSeek-V3 Technical Report (2024), sections on the MoE architecture and load balancing",AX+"2412.19437",False),
rd(60,"Dao and Gu, Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (2024)",AX+"2405.21060",False))+r'''ex:[
{t:"num",q:md`A model has 1.6 billion shared parameters (attention, embeddings) and 8 experts of 5.6 billion parameters each (summed over layers), with top-2 routing. How many billion parameters are active per token?`,a:12.8,tol:1e-6,why:md`$1.6 + 2\times5.6 = 12.8$ billion active out of $1.6 + 8\times5.6 = 46.4$ billion total: roughly Mixtral 8x7B's proportions. Compute per token scales with active parameters, memory with total.`},
{t:"num",q:md`With 2 experts, the fractions of tokens routed to each are $(0.75, 0.25)$ and the mean router probabilities are $(0.6, 0.4)$. What is the Switch load-balancing loss $E\sum_if_iP_i$? (2 decimal places)`,a:1.1,tol:1e-6,why:md`$2\times(0.75\times0.6 + 0.25\times0.4) = 1.1$, above the balanced minimum of 1.`},
{t:"num",q:md`A batch of 4,096 tokens is routed over 64 experts with capacity factor 1.25. What is each expert's capacity in tokens?`,a:80,tol:0,why:md`$1.25\times4096/64 = 80$. Tokens beyond an expert's capacity are dropped (passed through the residual only).`},
{t:"mc",q:md`Why can the linear recurrence $h_t = a_th_{t-1} + b_t$ be computed in $O(\log T)$ parallel steps?`,o:[md`Composing two steps gives another step of the same form, $(a_1, b_1)\circ(a_2, b_2) = (a_1a_2,\ a_2b_1 + b_2)$, and this operator is associative, so a parallel prefix scan applies`,"Because the recurrence is linear, it has a closed-form solution with no dependence on earlier steps","Because GPUs can run T steps at once","It cannot; that is why RNNs are slow"],a:0,why:md`Any associative operator admits a parallel scan (Blelloch). Nonlinear RNNs such as the LSTM have no such operator, which is why the linear recurrences of S4, Mamba and linear attention train in parallel while LSTMs could not.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Without a load-balancing mechanism, MoE routers tend to collapse onto a few experts","An MoE layer with E experts and top-1 routing costs about E times the FLOPs of a dense layer","Linear attention can be run as an RNN with a fixed-size state at inference","Mamba makes its state-space parameters depend on the input, which a fixed linear time-invariant SSM cannot do","DeepSeek-V3 balances its experts with a bias term in routing rather than relying only on an auxiliary loss"],a:[0,2,3,4],why:md`Top-1 MoE costs about the same FLOPs as one dense expert per token, which is its whole appeal: parameters grow with E, compute does not.`},
{t:"proof",q:md`Define $(a_1, b_1)\circ(a_2, b_2) = (a_1a_2,\ a_2b_1 + b_2)$. Prove that $\circ$ is associative, and that if $h_t = a_th_{t-1} + b_t$ with $h_0 = 0$, then the second component of $(a_1, b_1)\circ\cdots\circ(a_t, b_t)$ equals $h_t$.`,sol:md`Associativity: $((a_1, b_1)\circ(a_2, b_2))\circ(a_3, b_3) = (a_1a_2a_3,\ a_3(a_2b_1 + b_2) + b_3)$, and $(a_1, b_1)\circ((a_2, b_2)\circ(a_3, b_3)) = (a_1, b_1)\circ(a_2a_3,\ a_3b_2 + b_3) = (a_1a_2a_3,\ a_2a_3b_1 + a_3b_2 + b_3)$. The two agree.

Correctness, by induction on $t$: for $t = 1$ the second component is $b_1 = a_1\cdot0 + b_1 = h_1$. If the prefix up to $t$ is $(A_t, h_t)$, then $(A_t, h_t)\circ(a_{t+1}, b_{t+1}) = (A_ta_{t+1},\ a_{t+1}h_t + b_{t+1}) = (A_{t+1}, h_{t+1})$.

The element $(a, b)$ represents the affine map $h\mapsto ah + b$, and $\circ$ is composition of affine maps (apply the left, then the right), which is why it is associative. The same holds with matrices $A_t$ in place of scalars, which covers state-space models. ∎`}
],
'''+lab("Lab: top-k routing, load balancing, capacity, and a parallel scan",r'''1. \`softmax(z)\` and \`topk_router(x, Wg, k)\`: router logits $xW_g$; return \`(idx, weights, probs)\`, where \`idx\` holds each token's \`k\` highest-logit experts in decreasing order, \`weights\` is a softmax over just those \`k\` logits, and \`probs\` is the softmax over all experts.
2. \`switch_aux_loss(probs, top1)\`: $E\sum_if_iP_i$, where $f_i$ is the fraction of tokens whose top-1 expert is $i$ and $P_i$ the mean router probability for $i$.
3. \`capacity_dispatch(top1, E, capacity)\`: process tokens in order; give each token its slot index within its expert, or -1 if the expert is full.
4. \`moe_forward(x, Wg, experts, k)\`: \`experts\` is a list of \`(W1, W2)\` ReLU MLPs; return the router-weighted sum of each token's \`k\` experts' outputs.
5. \`linear_recurrence(a, b)\`: the sequential reference $h_t = a_th_{t-1} + b_t$ with $h_{-1} = 0$, for arrays of shape \`(T, ...)\`.
6. \`combine(left, right)\` and \`parallel_scan(a, b)\`: a Hillis–Steele inclusive scan, doubling the offset each round and updating all positions at once with array operations. Return \`(h, rounds)\`.''',"tf6_sol.py","tf6_test.py")+r'''},''')
mods.append(r'''{id:"tf7",title:"In-context learning: what a forward pass can compute",
brief:md`x`,
'''+reads(
rd(60,"Olsson et al., In-context Learning and Induction Heads (2022)","https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html",True),
rd(45,"von Oswald et al., Transformers Learn In-Context by Gradient Descent (2023)",AX+"2212.07677",True),
rd(40,"Garg, Tsipras, Liang and Valiant, What Can Transformers Learn In-Context? A Case Study of Simple Function Classes (2022)",AX+"2208.01066",True),
rd(90,"Elhage et al., A Mathematical Framework for Transformer Circuits (2021)","https://transformer-circuits.pub/2021/framework/index.html",False),
rd(40,"Akyürek et al., What Learning Algorithm is In-Context Learning? Investigations with Linear Models (2023)",AX+"2211.15661",False),
rd(30,"Xie, Raghunathan, Liang and Ma, An Explanation of In-context Learning as Implicit Bayesian Inference (2022)",AX+"2111.02080",False),
rd(30,"Min et al., Rethinking the Role of Demonstrations: What Makes In-Context Learning Work? (2022)",AX+"2202.12837",False))+r'''ex:[
{t:"num",q:md`Context examples $x_1 = (1, 0)$ with $y_1 = 2$ and $x_2 = (0, 1)$ with $y_2 = 4$. One step of gradient descent on $\frac1{2n}\sum_i(w^\top x_i - y_i)^2$ from $w = 0$ with step size 1 is applied. What does the result predict for $x_q = (1, 1)$?`,a:3,tol:1e-9,why:md`$w_1 = \frac1n\sum_iy_ix_i = \tfrac12(2, 4) = (1, 2)$, so the prediction is 3. The lab's one-layer linear attention computes exactly this.`},
{t:"num",q:md`Noiseless linear regression in 20 dimensions. What is the smallest number of in-context examples from which least squares recovers the weight vector exactly (with probability 1 for Gaussian inputs)?`,a:20,tol:0,why:md`With $n\ge d$ generic examples, $X^\top X$ is invertible. Garg et al. found transformers trained on this task match least squares, with error falling sharply at $n = d$.`},
{t:"num",q:md`Olsson et al. measure in-context learning as the loss at token 500 minus the loss at token 50. If these are 2.8 and 3.2 nats, what is the score?`,a:-0.4,tol:1e-9,why:md`$2.8 - 3.2 = -0.4$: later tokens are predicted 0.4 nats better thanks to the context. This score jumps during the training phase where induction heads form.`},
{t:"mc",q:md`How does an induction head predict the next token after "… A B … A"?`,o:["A previous-token head writes each position's predecessor into it; the induction head's query (the current A) then matches the position whose predecessor was A, and copies that position's token, B","It memorises bigram statistics from training","It attends to the first token in the context","It uses the positional encoding to count tokens"],a:0,why:md`This is K-composition across two layers: the second head's keys are built from the first head's output. The lab builds it by hand with one-hot embeddings.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["In-context learning updates the model's weights","Induction heads appear abruptly during training, at the same time as a drop in in-context loss","A single linear self-attention layer can implement one step of gradient descent on in-context least squares","Min et al. found that randomising demonstration labels hurts some tasks less than expected","Transformers can only learn linear functions in context"],a:[1,2,3],why:md`In-context learning happens entirely in the forward pass; weights are fixed. Garg et al. also show in-context learning of sparse linear functions, decision trees and small neural networks.`},
{t:"proof",q:md`Tokens are columns $z_i = (x_i, y_i)\in\mathbb R^{d+1}$ for $i = 1, \ldots, n$, plus a query column $(x_q, 0)$. A linear self-attention layer maps each column $z_j$ to $z_j + \frac1n\sum_{i=1}^nPz_i\,(z_i^\top Qz_j)$. With $P = -e_{d+1}e_{d+1}^\top$ and $Q = \begin{pmatrix}\eta I_d & 0\\0 & 0\end{pmatrix}$, prove that the query's last coordinate becomes $-w_1^\top x_q$, where $w_1$ is one gradient-descent step from $w = 0$ with step size $\eta$, and that each training token's last coordinate becomes the residual $y_j - w_1^\top x_j$.`,sol:md`$Pz_i = -y_ie_{d+1}$, so only the last coordinate changes. $z_i^\top Qz_j = \eta x_i^\top x_j$. Hence the last coordinate of column $j$ changes by $-\frac\eta n\sum_iy_ix_i^\top x_j = -w_1^\top x_j$, where $w_1 = \frac\eta n\sum_iy_ix_i$.

Gradient descent on $L(w) = \frac1{2n}\sum_i(w^\top x_i - y_i)^2$ from $w = 0$ gives $w_1 = -\eta\nabla L(0) = \frac\eta n\sum_iy_ix_i$, the same vector.

So the query's last coordinate goes from 0 to $-w_1^\top x_q$, and each training token's from $y_j$ to $y_j - w_1^\top x_j$. Since the next identical layer sees these residuals as targets, it applies a gradient step at $w_1$; stacking $L$ layers implements $L$ steps, as the lab verifies. ∎`}
],
'''+lab("Lab: linear attention as gradient descent, and a hand-built induction head",r'''1. \`gd_predictions(X, y, xq, eta, steps)\`: gradient descent on $\frac1{2n}\|Xw - y\|^2$ from $w = 0$; return the list of predictions $w_t^\top x_q$ after each step.
2. \`build_tokens(X, y, xq)\`: the \`(d + 1, n + 1)\` matrix whose columns are $(x_i, y_i)$ followed by $(x_q, 0)$.
3. \`lsa_layer(E, P, Q)\`: $E + \frac1nPEME^\top QE$, where $M$ is the identity with the last diagonal entry zeroed, so keys and values come only from the $n$ context tokens.
4. \`gd_weights(d, eta)\`: the \`(P, Q)\` of the construction in the exercises, and \`lsa_predictions(X, y, xq, eta, layers)\`: apply the layer repeatedly, returning $-E_{d+1, n+1}$ after each layer.
5. \`softmax_rows(S)\` and \`induction_head(tokens, V, beta=20.0)\`: with one-hot token embeddings, layer 1 attends (causally, scores $\beta$ on the previous position and 0 elsewhere) to copy each position's previous token, with position 0 getting zeros. Layer 2 scores $\beta\,\text{onehot}(t_i)\cdot\text{prev}_j$ for $j\le i$ and returns the attention-weighted one-hot tokens: a \`(T, V)\` matrix of next-token predictions.''',"tf7_sol.py","tf7_test.py")+r'''},''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`Ignoring embeddings, biases and norms, roughly how many parameters does a 24-layer transformer with $d = 1024$ and a $4d$ MLP have? (in millions, nearest whole number)`,a:302,tol:1,why:md`$24\times12\times1024^2\approx301.99$ million.`},
{t:"num",q:md`A model with 32 layers, 8 key/value heads of dimension 128, and a bf16 cache serves a batch of 16 sequences of 8,192 tokens. How many GiB is the KV cache?`,a:16,tol:0,why:md`$2\times32\times8\times128\times8192\times16\times2$ bytes $= 2^{34}$ bytes $= 16$ GiB.`},
{t:"num",q:md`Draft and target distributions over three tokens are $q = (0.5, 0.3, 0.2)$ and $p = (0.2, 0.5, 0.3)$. What is the probability that a speculative draft token is accepted?`,a:0.7,tol:1e-9,why:md`$\sum\min(p, q) = 0.2 + 0.3 + 0.2 = 0.7 = 1 - \operatorname{TV}(p, q)$.`},
{t:"num",q:md`How many training FLOPs, by $6ND$, does a 70-billion-parameter model trained on 15 trillion tokens take? (give the answer in units of $10^{24}$)`,a:6.3,tol:1e-6,why:md`$6\times7\times10^{10}\times1.5\times10^{13} = 6.3\times10^{24}$.`},
{t:"num",q:md`An online softmax has $m = 4$ and $\ell = 2$, then reads a score of 1. What is the new $\ell$? (4 decimal places)`,a:2.049787,tol:2e-4,why:md`The maximum stays 4: $\ell' = 2 + e^{1-4}\approx2.0498$.`},
{t:"mc",q:md`Which change most reduces KV-cache memory without changing the number of query heads?`,o:["Grouped-query attention with fewer key/value heads","Using RoPE instead of learned positions","Pre-norm instead of post-norm","Replacing GELU with SwiGLU"],a:0,why:md`The cache size is proportional to the number of key/value heads.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["RoPE scores depend on positions only through their difference","FlashAttention is an approximation to attention","A top-2 MoE layer's per-token compute is roughly that of two expert MLPs","Speculative decoding with an exact acceptance rule leaves the output distribution unchanged","Decoding at batch size 1 is usually compute-bound"],a:[0,2,3],why:md`FlashAttention is exact. Small-batch decoding is memory-bound.`},
{t:"proof",q:md`Show that a causal attention layer's output at position $t$ is unchanged by appending tokens after position $t$, and use this to justify the KV cache.`,sol:md`With the causal mask, the output at $t$ is $\sum_{s\le t}\operatorname{softmax}_s(q_t^\top k_s/\sqrt{d})v_s$, which involves only $x_1, \ldots, x_t$ (through $q_t$, $k_s$, $v_s$ for $s\le t$). Appending tokens after $t$ changes none of these, so the output at $t$ is unchanged; by induction over layers (each layer's input at positions $\le t$ is unchanged) the same holds for the whole network.

Therefore, when generating token $t + 1$, the keys and values at positions $\le t$ in every layer are the same as when they were first computed. Storing them (the KV cache) and computing only the new position's query, key and value gives exactly the same output as rerunning the full sequence, at $O(t)$ rather than $O(t^2)$ cost per step. ∎`}
]},'''
project=r'''project:{hours:30,title:"Train a GPT from scratch",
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
});'''
head=r'''DE.course({
id:"tf",code:"DE 404",zone:4,order:4,title:"Transformers and Large Language Models",
tagline:"The transformer block in exact detail, positional encodings and context extension, training at scale, efficient inference, FlashAttention, mixture-of-experts and state-space models, and how in-context learning works.",
modeled:[["Stanford CS336 Language Modeling from Scratch","https://stanford-cs336.github.io/spring2025/"],["Stanford CS25 Transformers United","https://web.stanford.edu/class/cs25/"],["Princeton COS 597G Understanding Large Language Models","https://www.cs.princeton.edu/courses/archive/fall22/cos597G/"]],
texts:[["Phuong and Hutter, Formal Algorithms for Transformers (free)","https://arxiv.org/abs/2207.09238"],["Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, chapters on transformers and large language models (free)","https://web.stanford.edu/~jurafsky/slp3/"],["Austin et al., How to Scale Your Model (free)","https://jax-ml.github.io/scaling-book/"]],
prereq:["nlp"],
intro:md`The transformer is the architecture of the current era of AI, and this course takes it apart completely. You will derive the attention gradient by hand, implement the positional schemes used by Llama and its successors, learn why training runs pack documents and keep fp32 master weights, see why decoding is limited by memory bandwidth rather than arithmetic, rebuild FlashAttention's online softmax, route tokens through a mixture of experts, run a linear recurrence as a parallel scan, and finally construct the circuits that let a frozen model learn from its context.

It follows Stanford's CS336, with the original papers as primary sources. DE 405 then turns to generative models of images and other continuous data, and the Hadal zone covers post-training, reasoning, systems at scale and interpretability.

**Format.** Seven modules, each with a lab tested against references, finite differences or exact identities, and a capstone in which you train and serve your own GPT.`,
modules:[
'''
assemble(head,mods,exam,project,'/home/user/deepend/content/4-4-tf.js')
