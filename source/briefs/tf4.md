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
