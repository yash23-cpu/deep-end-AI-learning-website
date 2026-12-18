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
