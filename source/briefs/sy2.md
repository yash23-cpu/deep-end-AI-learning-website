## Where the bytes go

Training a model needs far more memory than storing it. With **mixed-precision training** (Micikevicius et al., 2018), the forward and backward passes run in 16-bit arithmetic, but the optimiser keeps a 32-bit master copy of the weights, because tiny updates would vanish when added to 16-bit numbers. Adam then keeps two 32-bit moment estimates per parameter. The bill per parameter is

| Item | Bytes |
|---|---|
| bf16 weights | 2 |
| bf16 gradients | 2 |
| fp32 master weights | 4 |
| fp32 first moment | 4 |
| fp32 second moment | 4 |
| **Total** | **16** |

A 7.5-billion-parameter model therefore needs 120 GB before a single activation is stored, more than one 80 GB GPU holds. The optimiser state, 12 of the 16 bytes, dominates. Everything that follows is about removing redundancy from this table and from the activations.

## ZeRO: stop storing everything everywhere

Plain data parallelism (module 3) gives every GPU a full replica of the model, gradients and optimiser state, so with 64 GPUs you store 64 identical copies of all 16 bytes. Rajbhandari et al.'s **ZeRO** (Zero Redundancy Optimizer, 2020) partitions them instead, in three stages.

**Stage 1** shards the optimiser state: each of $P$ GPUs updates only its $1/P$ of the parameters, so it needs only that slice of Adam's moments and master weights. **Stage 2** also shards gradients: instead of all-reducing them, the GPUs reduce-scatter them, so each receives only the summed gradients for its own slice. **Stage 3** shards the parameters themselves, gathering each layer's weights just before it is needed and discarding them afterwards. For the 7.5B model on 64 GPUs the per-GPU footprint falls from 120 GB to about 31 GB, 17 GB and 1.9 GB respectively, the numbers in ZeRO's own Figure 1.

Stages 1 and 2 cost no extra communication, because an all-reduce is a reduce-scatter followed by an all-gather, and ZeRO simply performs the all-gather on updated parameters instead of on gradients. Stage 3 adds a parameter all-gather in the backward pass as well, raising traffic to about 1.5 times plain data parallelism. PyTorch's **Fully Sharded Data Parallel** (FSDP; Zhao et al., 2023) is the widely used implementation of stage 3, and it is how most large open models are now trained, usually in combination with the parallelism of module 4.

:::check Why can ZeRO stage 3 overlap its extra communication with computation?
Layer $\ell + 1$'s parameters can be all-gathered while layer $\ell$ is computing, a form of prefetching. As long as each layer's compute takes longer than gathering the next layer's weights, the communication is hidden.
:::

## Activations: the memory that grows with the batch

Model state is fixed; activation memory scales with batch size and sequence length. Backpropagation needs the inputs of every layer's operations, so a naive implementation stores them all from the forward pass. Korthikanti et al. (2022) counted them carefully for a transformer layer with hidden size $h$, $a$ heads, sequence length $s$ and micro-batch $b$:
$$\text{bytes per layer}\approx sbh\left(34 + \frac{5as}h\right).$$
The first term comes from linear layers, layer norms, GELU and dropout masks; the second from the $s\times s$ attention scores, softmax and dropout. For GPT-3 at 2,048 tokens this is about 2.9 GB per layer per sequence, some 275 GB across 96 layers.

## Recomputation: trading compute for memory

The remedy is to forget and recompute. **Activation checkpointing** (Chen, Xu, Zhang and Guestrin, 2016; Griewank had studied the same trade-off for automatic differentiation in the early 1990s) stores only some activations in the forward pass and regenerates the rest from the nearest stored checkpoint during the backward pass. Checkpointing every $k$ layers of an $L$-layer chain stores about $L/k$ checkpoints plus $k$ recomputed activations at a time; the proof in this module shows the optimum is $k = \sqrt L$, using $2\sqrt L$ units instead of $L$, at the price of one extra forward pass, about 33% more compute. Recursing the idea gives $O(\log L)$ memory for $O(L\log L)$ compute, a classic time–space trade-off.

Korthikanti et al. showed that recomputing everything is wasteful. The attention-score term, which grows with $s^2$, is cheap to recompute relative to its size, while the linear layers are expensive. **Selective recomputation** discards only the attention scores, removing most activation memory at long sequence lengths for a few percent of extra FLOPs. FlashAttention (DE 404) goes further by never materialising the scores at all. Combined with **sequence parallelism** (module 4), which shards the layer-norm and dropout activations across tensor-parallel GPUs, per-GPU activation memory falls to roughly $34sbh/t$ for tensor-parallel degree $t$.

:::pitfall Checkpointing does not change the gradients, but nondeterminism can
Recomputation produces bit-identical activations only if the recomputed forward pass is deterministic. Dropout must reuse the same random seed, which frameworks handle by saving the generator state. Nondeterministic kernels can make recomputed values differ in the last bits; this is harmless numerically but confusing when you compare runs.
:::

## Offloading, and the memory hierarchy

When GPU memory runs out, slower memory remains. ZeRO-Offload moves optimiser state and the update step to CPU memory; ZeRO-Infinity extends this to NVMe drives. Bandwidth falls by one to two orders of magnitude at each step down, so offloading helps most when compute per parameter is high, such as large batches, and when transfers overlap with computation. It is the same roofline reasoning as module 1, applied one level further from the arithmetic units.

## The lab

You will write the memory calculators for ZeRO's stages and Korthikanti et al.'s activation formula, then implement gradient checkpointing for real on a chain of `tanh` layers. Your checkpointed backward pass must produce exactly the same weight gradients as the full one, while a counter verifies that peak stored activations follow $\lceil L/k\rceil + k$. Getting the bookkeeping right, recomputing each segment from its checkpoint, last segment first, freeing as you go, is precisely the logic inside `torch.utils.checkpoint`.
