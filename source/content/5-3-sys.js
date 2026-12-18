DE.course({
id:"sys",code:"DE 503",zone:5,order:3,title:"Machine Learning Systems and Scaling",
tagline:"Rooflines and utilisation, memory and sharding, collective communication, tensor, pipeline and sequence parallelism, scaling laws for planning, and keeping thousand-GPU runs alive.",
modeled:[["CMU 10-414/714 Deep Learning Systems","https://dlsyscourse.org/"],["Stanford CS336 Language Modeling from Scratch (systems and parallelism units)","https://stanford-cs336.github.io/spring2025/"],["MIT 6.5940 TinyML and Efficient Deep Learning Computing","https://hanlab.mit.edu/courses/2024-fall-65940"]],
texts:[["Austin et al., How to Scale Your Model (free)","https://jax-ml.github.io/scaling-book/"],["Hennessy and Patterson, Computer Architecture: A Quantitative Approach, 6th ed. (Morgan Kaufmann, 2017)","https://shop.elsevier.com/books/computer-architecture/hennessy/978-0-12-811905-1"]],
prereq:["tf"],
intro:md`Frontier models are as much feats of systems engineering as of machine learning. A training run on tens of thousands of GPUs must keep every one of them busy, fit trillions of bytes of state into memory, move gradients and activations across a network without stalling, survive a hardware failure every few hours, and spend a budget of hundreds of millions of dollars on the right model size. This course teaches the reasoning behind all of that, from first principles: count FLOPs and bytes, know where the bottleneck is, and choose the parallelism that relieves it.

It draws on CMU's Deep Learning Systems, Stanford's CS336 and the *How to Scale Your Model* book, with the original Megatron, ZeRO and GPipe papers as primary sources. It assumes DE 404.

**Format.** Six modules whose labs simulate the systems exactly on a laptop: ring all-reduce passing real messages between simulated workers, Megatron sharding checked against the unsharded computation, gradient checkpointing with identical gradients, ring attention, and failure simulations that confirm the optimal checkpoint interval.`,
modules:[
{id:"sy1",title:"Performance from first principles: FLOPs, bytes and rooflines",
brief:md`
## Three things a chip can be waiting on

Every second of a training run is spent in one of three states. The accelerator is doing arithmetic, it is waiting for data to arrive from memory, or it is waiting for the host program to tell it what to do next. Horace He's essay names these **compute**, **memory bandwidth** and **overhead**, and the whole craft of performance engineering is knowing which one you are in, because the remedies are completely different. Buying a faster chip does nothing for a kernel starved of bandwidth; fusing kernels does nothing for a matmul that is already saturating the tensor cores.

The numbers that matter fit on an index card. An NVIDIA H100 (SXM) performs about 989 trillion dense bf16 floating-point operations per second, reads its 80 GB of high-bandwidth memory (HBM) at about 3.35 TB/s, and talks to the seven other GPUs in its server over NVLink at about 900 GB/s in total. Their ratio is the most important number in this course.

## Arithmetic intensity and the roofline

The **arithmetic intensity** of a computation is the number of FLOPs it performs per byte it moves between HBM and the chip. If a kernel has intensity $I$, memory can feed it at most $I\times\text{bandwidth}$ FLOP/s, so the attainable throughput is
$$\text{attainable} = \min(\text{peak FLOP/s},\; I\times\text{bandwidth}).$$
Plotted against $I$ on log–log axes this is the **roofline** (Williams, Waterman and Patterson, 2009): a sloped line, then a flat ceiling. The corner, the **ridge point**, sits at $\text{peak}/\text{bandwidth}\approx295$ FLOP/byte for an H100. Left of the ridge a kernel is memory-bound; right of it, compute-bound.

Multiplying an $m\times k$ matrix by a $k\times n$ matrix costs $2mnk$ FLOPs and moves at least $2(mk + kn + mn)$ bytes in bf16. For square $n\times n$ matrices the intensity is $n/3$, so a $4096$-square matmul at about 1,365 FLOP/byte is comfortably compute-bound. An elementwise operation such as GELU reads and writes each element once for a handful of FLOPs: intensity near 1, hundreds of times below the ridge. That is why **kernel fusion**, computing several elementwise steps while the data is still on chip, is among the cheapest large wins available, and why compilers such as XLA and \`torch.compile\` exist.

:::check A $B\times d$ activation matrix multiplies a $d\times d$ weight with $d = 8192$. Roughly how large must the batch of tokens $B$ be for the matmul to be compute-bound?
With $d\gg B$ the bytes are dominated by the weight, $2d^2$, while the FLOPs are $2Bd^2$, so the intensity is about $B$. It crosses the ridge at $B\approx300$ tokens. This is why decoding a single sequence is memory-bound and why serving systems batch many requests together.
:::

## Counting the FLOPs of a model

A dense transformer with $N$ non-embedding parameters performs about $2N$ FLOPs per token in the forward pass (one multiply and one add per weight) and about $4N$ in the backward pass (gradients with respect to both activations and weights), so training costs about $6N$ FLOPs per token. Attention adds roughly $12Lds$ more for $L$ layers, width $d$ and context length $s$, which matters once $s$ is comparable to $d$. Multiplying by the number of training tokens gives the run's total compute; GPT-3's 175 billion parameters and 300 billion tokens give about $3\times10^{23}$ FLOPs, which matches the published figure.

**Model FLOPs utilisation** (MFU), introduced in the PaLM paper (Chowdhery et al., 2022), divides the FLOPs the model mathematically requires per second by the hardware's peak. It deliberately ignores recomputation and other extra work: if you recompute activations to save memory, your hardware is busier but your MFU is unchanged, because the model did not get any further. PaLM 540B reached 46.2% MFU on TPU v4; Meta reported 38–43% for Llama 3 405B on up to 16,384 H100s. A run below 20% usually has a bottleneck worth finding before it is worth scaling.

:::pitfall Hardware FLOPs utilisation flatters
Counting every FLOP the hardware executes, including recomputation, gives a higher "hardware FLOPs utilisation". It is useful for kernel engineers but misleading for comparing training setups, since a system can raise it by doing redundant work. Report MFU.
:::

## Tiling and the pebble game

Why are large matmuls efficient at all, when the operands are far larger than on-chip memory? Because of **tiling**. Split the output into $t\times t$ tiles; to compute one, stream the matching panels of $A$ and $B$ through fast memory in $t\times t$ blocks. Each loaded element now participates in $t$ multiply-adds instead of one, so traffic falls from $O(mnk)$ to $2mnk/t$. With fast memory of size $M$, tiles can be about $\sqrt{M/3}$ on a side, and the proof in this module shows traffic of order $mnk/\sqrt M$.

Hong and Kung (1981) proved that no schedule can do better, using the **red–blue pebble game**, a combinatorial abstraction in which red pebbles are fast memory, blue pebbles are slow memory, and each move between them costs one unit. Their lower bound $\Omega(mnk/\sqrt M)$ means tiling is optimal up to a constant. GPU kernels apply the idea at every level of the hierarchy: registers, shared memory, L2 cache. FlashAttention (DE 404) is the same argument applied to attention.

The lab makes you count. You will implement a blocked matmul that tallies every element it loads, and watch the count fall as the tile grows, exactly as the formula predicts.

## Amdahl's law, and overhead

Parallel speedup is capped by whatever does not parallelise. If a fraction $f$ of the work speeds up by a factor $s$, the overall speedup is $1/((1 - f) + f/s)$, which tends to $1/(1 - f)$ however large $s$ becomes: a 5% serial fraction caps speedup at 20×. Gene Amdahl stated the argument in 1967 to temper enthusiasm for massively parallel machines; it reappears in every chapter of this course, whether the serial part is a data loader, a pipeline bubble or a synchronisation barrier.

The third regime, overhead, is Amdahl's law at the scale of microseconds. Launching a GPU kernel from Python costs several microseconds; if the kernel itself finishes in two, the GPU is idle most of the time. Small models and small batches live here. The remedies are larger operations, fused kernels and capturing whole sequences of launches as a single graph (CUDA graphs).

## How to use this module

Learn to estimate before you measure. For any operation, write down its FLOPs and bytes, place it on the roofline and predict its time; then profile and compare. When the measurement disagrees with the estimate by more than a factor of two, there is something to learn. The exercises drill the arithmetic; the readings by Austin et al. and He give many more worked examples and are worth returning to throughout the course.
`,
read:[
{min:180,t:"Austin et al., How to Scale Your Model (2025), parts on rooflines and TPUs/GPUs",u:"https://jax-ml.github.io/scaling-book/",req:true},
{min:30,t:"He, Making Deep Learning Go Brrrr From First Principles (2022)",u:"https://horace.io/brrr_intro.html",req:true},
{min:30,t:"Chowdhery et al., PaLM: Scaling Language Modeling with Pathways (2022), appendix B on model FLOPs utilisation",u:"https://arxiv.org/abs/2204.02311",req:true},
{min:45,t:"Williams, Waterman and Patterson, Roofline: An Insightful Visual Performance Model for Multicore Architectures (2009)",u:"https://doi.org/10.1145/1498765.1498785",req:false},
{min:40,t:"Hong and Kung, I/O Complexity: The Red-Blue Pebble Game (1981)",u:"https://doi.org/10.1145/800076.802486",req:false}],
ex:[
{t:"num",q:md`An H100 delivers about 989 TFLOP/s in dense bf16 and 3.35 TB/s of memory bandwidth. What arithmetic intensity (FLOP per byte) must a kernel reach to be compute-bound? (1 decimal place)`,a:295.2,tol:0.2,why:md`$989/3.35\approx295$. Below this ridge point, the kernel is limited by memory bandwidth.`},
{t:"num",q:md`What is the arithmetic intensity of a $4096\times4096$ by $4096\times4096$ matrix multiplication in bf16, counting each input and the output read or written once? (1 decimal place)`,a:1365.3,tol:0.2,why:md`$2n^3/(2\cdot3n^2) = n/3\approx1365$: far above the ridge, so large matmuls are compute-bound.`},
{t:"num",q:md`A 7-billion-parameter model trains at 3,000 tokens per second per H100. Using $6N$ FLOPs per token and a 989 TFLOP/s peak, what is its model FLOPs utilisation? (3 decimal places)`,a:0.127,tol:0.001,why:md`$3000\times4.2\times10^{10}/9.89\times10^{14}\approx0.127$. Well-tuned large runs reach 0.35 to 0.55.`},
{t:"mc",q:md`Why is decoding one token at a time from a large model usually memory-bound?`,o:["Each weight is read from memory to do only a couple of FLOPs per sequence in the batch, so at small batch sizes the arithmetic intensity is far below the ridge point","Because attention is quadratic","Because the GPU's arithmetic units are slower during inference","Because the KV cache is stored on the CPU"],a:0,why:md`Batching more sequences raises intensity roughly in proportion to the batch size, which is why serving systems batch aggressively.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["MFU counts only the FLOPs the model mathematically requires, not recomputation","Elementwise operations such as GELU are memory-bound on modern accelerators","Kernel fusion helps by avoiding round trips to high-bandwidth memory","Amdahl's law says that a 5% serial fraction limits speedup to 20×","A larger tile in a blocked matrix multiply increases memory traffic"],a:[0,1,2,3],why:md`Larger tiles reuse each loaded element more times, so traffic falls as 1/tile size, up to the limit of fast memory.`},
{t:"proof",q:md`In the blocked multiplication of an $m\times k$ matrix by a $k\times n$ matrix with square $t\times t$ tiles ($t$ dividing every dimension), each output tile is computed by streaming the matching $t\times k$ row panel of $A$ and $k\times t$ column panel of $B$ through fast memory. Prove that the total number of elements loaded is $2mnk/t$, and deduce that with fast memory of size $M$ (which must hold three tiles) the traffic is $\Omega(mnk/\sqrt M)$ for this scheme.`,sol:md`There are $(m/t)(n/t)$ output tiles. Each loads a $t\times k$ panel of $A$ and a $k\times t$ panel of $B$, $2tk$ elements. Total: $(mn/t^2)\cdot2tk = 2mnk/t$.

Fast memory must hold a tile of $A$, a tile of $B$ and the output accumulator, so $3t^2\le M$ and $t\le\sqrt{M/3}$. Hence the traffic is at least $2mnk/\sqrt{M/3} = 2\sqrt3\,mnk/\sqrt M$. ∎

Hong and Kung (1981) proved that *every* schedule for classical matrix multiplication needs $\Omega(mnk/\sqrt M)$ transfers, so tiling is optimal up to a constant. FlashAttention's analysis (DE 404) is an instance of the same reasoning.`}
],
lab:{title:"Lab: arithmetic intensity, rooflines, MFU and tiling",pkgs:["numpy"],
prompt:md`1. \`matmul_flops(m, n, k)\`, \`matmul_bytes(m, n, k, bytes_per=2)\` (each operand and the output moved once) and \`arithmetic_intensity(m, n, k, bytes_per=2)\`.
2. \`roofline(peak_flops, bandwidth, intensity)\`: attainable FLOP/s.
3. \`model_flops_per_token(n_params, n_layers, d_model, seq_len)\` $= 6N + 12Lds$ (training, including attention) and \`mfu(tokens_per_sec, flops_per_token, peak_flops)\`.
4. \`blocked_matmul(A, B, t)\`: multiply with $t\times t$ tiles, looping over output tiles and, inside, over the shared dimension; count every element of \`A\` and \`B\` loaded. Return \`(C, loads)\`.
5. \`amdahl(parallel_fraction, speedup)\`.`,
starter:md`import numpy as np

def matmul_flops(m, n, k):
    pass

def matmul_bytes(m, n, k, bytes_per=2):
    pass

def arithmetic_intensity(m, n, k, bytes_per=2):
    pass

def roofline(peak_flops, bandwidth, intensity):
    pass

def model_flops_per_token(n_params, n_layers, d_model, seq_len):
    pass

def mfu(tokens_per_sec, flops_per_token, peak_flops):
    pass

def blocked_matmul(A, B, t):
    pass

def amdahl(parallel_fraction, speedup):
    pass
`,
tests:md`import numpy as np
assert matmul_flops(2, 3, 4) == 48 and matmul_bytes(2, 3, 4) == 2 * (8 + 12 + 6)
I_vec = arithmetic_intensity(1, 4096, 4096)
assert abs(I_vec - 1.0) < 0.01, "a matrix-vector product in bf16 does about 1 FLOP per byte"
I_big = arithmetic_intensity(4096, 4096, 4096)
assert np.isclose(I_big, 4096 / 3), "a square n x n matmul has intensity n/3 in bf16"
assert roofline(989e12, 3.35e12, 1.0) == 3.35e12 and roofline(989e12, 3.35e12, 1000) == 989e12
ridge = 989e12 / 3.35e12
assert arithmetic_intensity(64, 4096, 4096) < ridge < arithmetic_intensity(512, 4096, 4096), "batching tokens moves a matmul from memory-bound to compute-bound"
fpt = model_flops_per_token(7e9, 32, 4096, 4096)
assert np.isclose(fpt, 6 * 7e9 + 12 * 32 * 4096 * 4096)
assert np.isclose(mfu(3000, 6 * 7e9, 989e12), 3000 * 4.2e10 / 989e12)
rng = np.random.default_rng(0)
A, B = rng.normal(size=(64, 48)), rng.normal(size=(48, 32))
for t in (8, 16):
    C, loads = blocked_matmul(A, B, t)
    assert np.allclose(C, A @ B)
    assert loads == 64 * 32 * 48 * 2 // t, "each output tile streams a row panel of A and a column panel of B: 2mnk/t elements"
assert blocked_matmul(A, B, 16)[1] * 2 == blocked_matmul(A, B, 8)[1], "doubling the tile halves the traffic"
assert np.isclose(amdahl(0.95, 1e9), 20, rtol=1e-6), "5% serial work caps speedup at 20x"
assert np.isclose(amdahl(0.9, 10), 1 / (0.1 + 0.09))
print("all good")
`,
solution:md`import numpy as np

def matmul_flops(m, n, k):
    return 2 * m * n * k

def matmul_bytes(m, n, k, bytes_per=2):
    return bytes_per * (m * k + k * n + m * n)

def arithmetic_intensity(m, n, k, bytes_per=2):
    return matmul_flops(m, n, k) / matmul_bytes(m, n, k, bytes_per)

def roofline(peak_flops, bandwidth, intensity):
    return min(peak_flops, bandwidth * intensity)

def model_flops_per_token(n_params, n_layers, d_model, seq_len):
    return 6 * n_params + 12 * n_layers * d_model * seq_len

def mfu(tokens_per_sec, flops_per_token, peak_flops):
    return tokens_per_sec * flops_per_token / peak_flops

def blocked_matmul(A, B, t):
    m, k = A.shape
    n = B.shape[1]
    C = np.zeros((m, n))
    loads = 0
    for i in range(0, m, t):
        for j in range(0, n, t):
            acc = np.zeros((min(t, m - i), min(t, n - j)))
            for p in range(0, k, t):
                a = A[i:i + t, p:p + t]
                b = B[p:p + t, j:j + t]
                loads += a.size + b.size
                acc += a @ b
            C[i:i + t, j:j + t] = acc
    return C, loads

def amdahl(parallel_fraction, speedup):
    return 1 / ((1 - parallel_fraction) + parallel_fraction / speedup)
`}},
{id:"sy2",title:"Memory: optimiser state, sharding and activation recomputation",
brief:md`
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

You will write the memory calculators for ZeRO's stages and Korthikanti et al.'s activation formula, then implement gradient checkpointing for real on a chain of \`tanh\` layers. Your checkpointed backward pass must produce exactly the same weight gradients as the full one, while a counter verifies that peak stored activations follow $\lceil L/k\rceil + k$. Getting the bookkeeping right, recomputing each segment from its checkpoint, last segment first, freeing as you go, is precisely the logic inside \`torch.utils.checkpoint\`.
`,
read:[
{min:45,t:"Rajbhandari, Rasley, Ruwase and He, ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (2020)",u:"https://arxiv.org/abs/1910.02054",req:true},
{min:40,t:"Korthikanti et al., Reducing Activation Recomputation in Large Transformer Models (2022)",u:"https://arxiv.org/abs/2205.05198",req:true},
{min:25,t:"Chen, Xu, Zhang and Guestrin, Training Deep Nets with Sublinear Memory Cost (2016)",u:"https://arxiv.org/abs/1604.06174",req:true},
{min:40,t:"Zhao et al., PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel (2023)",u:"https://arxiv.org/abs/2304.11277",req:false},
{min:60,t:"Austin et al., How to Scale Your Model, part on training memory",u:"https://jax-ml.github.io/scaling-book/",req:false}],
ex:[
{t:"num",q:md`Under ZeRO stage 3 with mixed-precision Adam (16 bytes per parameter), how many gigabytes per GPU does a 7.5-billion-parameter model need across 64 GPUs, before activations?`,a:1.875,tol:1e-6,why:md`$16\times7.5\times10^9/64 = 1.875\times10^9$ bytes. Without sharding it would be 120 GB per GPU.`},
{t:"num",q:md`Using Korthikanti et al.'s estimate $sbh(34 + 5as/h)$ bytes, how many gigabytes of activations does one GPT-3 layer ($h = 12288$, $a = 96$ heads) store for one 2,048-token sequence? (3 decimal places)`,a:2.869,tol:0.001,why:md`$2048\times12288\times(34 + 80) = 2.87\times10^9$ bytes. Over 96 layers that is about 275 GB per sequence, which is why recomputation is essential.`},
{t:"num",q:md`With checkpoints every $k$ layers of a 100-layer chain, peak stored activations are about $100/k + k$ layer-equivalents. What is the minimum?`,a:20,tol:0,why:md`At $k = 10 = \sqrt{100}$: $10 + 10$. Storing everything would take 101.`},
{t:"mc",q:md`What does ZeRO stage 3 (fully sharded data parallelism) cost compared with stage 2?`,o:["Parameters must be all-gathered before each layer's forward and backward pass, adding communication (about 1.5 times plain data parallelism's volume)","It requires more memory","It changes the model's results","It only works with pipeline parallelism"],a:0,why:md`Stage 3 shards parameters too, so they are gathered layer by layer just in time and discarded; prefetching overlaps this with computation.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Adam's two moment estimates are usually the largest part of training memory per parameter","Activation memory grows with batch size and sequence length, model-state memory does not","Selective recomputation of the attention scores removes most activation memory at long sequence lengths","Activation checkpointing changes the gradients slightly","ZeRO stage 1 shards only the optimiser states"],a:[0,1,2,4],why:md`Recomputation reproduces the same activations, so gradients are identical (bit-for-bit if the kernels are deterministic).`},
{t:"proof",q:md`A chain of $L$ layers is checkpointed every $k$ layers, using about $L/k + k$ units of memory. Prove that the minimum over real $k > 0$ is $2\sqrt L$, at $k = \sqrt L$, and that the extra computation is at most one additional forward pass.`,sol:md`By the AM–GM inequality, $L/k + k\ge2\sqrt{(L/k)\cdot k} = 2\sqrt L$, with equality when $L/k = k$, that is $k = \sqrt L$. (Or differentiate: $-L/k^2 + 1 = 0$.)

During the backward pass each segment is recomputed once from its checkpoint, and segments are disjoint, so the recomputation totals at most $L$ layer-forwards, one extra forward pass. Since a backward pass costs about twice a forward, training cost rises by about a third (from $1 + 2$ to $1 + 1 + 2$ forward-equivalents), in exchange for memory falling from $O(L)$ to $O(\sqrt L)$. ∎`}
],
lab:{title:"Lab: ZeRO arithmetic, activation memory and gradient checkpointing",pkgs:["numpy"],
prompt:md`1. \`zero_memory_per_gpu(n_params, n_gpus, stage, k=12)\`: bytes per GPU for stages 0–3 with 2-byte parameters, 2-byte gradients and \`k\` bytes of optimiser state per parameter.
2. \`activation_bytes_per_layer(s, b, h, a, recompute="none")\`: Korthikanti et al.'s estimate, $sbh(34 + 5as/h)$; with \`"selective"\`, $34sbh$; with \`"full"\`, only the layer input, $2sbh$.
3. \`checkpoint_memory(L, k)\` $= \lceil L/k\rceil + k$ and \`best_segment(L)\`, the smallest \`k\` minimising it.
4. \`chain_forward(x, Ws)\`: a chain of \`tanh(x @ W)\` layers, returning all activations including the input; \`chain_backward_full(x, Ws, dout)\` returning \`(weight_grads, n_stored)\`.
5. \`chain_backward_checkpointed(x, Ws, dout, k)\`: store only the input and every \`k\`-th activation in the forward pass; in the backward pass, recompute each segment from its checkpoint, last segment first, and free checkpoints as you go. Return \`(weight_grads, peak_stored)\`, where \`peak_stored\` counts checkpoints plus recomputed activations held at once.`,
starter:md`import numpy as np

def zero_memory_per_gpu(n_params, n_gpus, stage, k=12):
    pass

def activation_bytes_per_layer(s, b, h, a, recompute="none"):
    pass

def checkpoint_memory(L, k):
    pass

def best_segment(L):
    pass

def chain_forward(x, Ws):
    pass

def chain_backward_full(x, Ws, dout):
    pass

def chain_backward_checkpointed(x, Ws, dout, k):
    pass
`,
tests:md`import numpy as np
N, P = 7.5e9, 64
assert zero_memory_per_gpu(N, P, 0) == 16 * N == 120e9, "7.5B parameters with mixed-precision Adam: 120 GB per GPU without sharding"
assert np.isclose(zero_memory_per_gpu(N, P, 1), 4 * N + 12 * N / P) and np.isclose(zero_memory_per_gpu(N, P, 1) / 1e9, 31.40625)
assert np.isclose(zero_memory_per_gpu(N, P, 2) / 1e9, 16.6406, atol=1e-3) and np.isclose(zero_memory_per_gpu(N, P, 3) / 1e9, 1.875)
s, b, h, a = 2048, 1, 12288, 96
full = activation_bytes_per_layer(s, b, h, a)
assert np.isclose(full, s * b * h * (34 + 5 * 96 * 2048 / 12288))
assert activation_bytes_per_layer(s, b, h, a, "selective") / full < 0.3, "selective recomputation of attention removes most activation memory at GPT-3 scale"
assert activation_bytes_per_layer(s, b, h, a, "full") == 2 * s * b * h
assert checkpoint_memory(100, 10) == 20 and checkpoint_memory(100, 1) == 101 and checkpoint_memory(100, 100) == 101
k = best_segment(100); assert k == 10 and checkpoint_memory(100, k) == 20, "checkpoint every sqrt(L) layers: memory O(sqrt L)"
assert abs(best_segment(400) - 20) <= 1
rng = np.random.default_rng(0)
Ws = [rng.normal(size=(8, 8)) * 0.4 for _ in range(16)]
x = rng.normal(size=(5, 8)); dout = rng.normal(size=(5, 8))
gf, stored = chain_backward_full(x, Ws, dout)
assert stored == 17
gc, peak = chain_backward_checkpointed(x, Ws, dout, 4)
assert all(np.allclose(p, q) for p, q in zip(gf, gc)), "recomputation gives identical gradients"
assert peak <= 4 + 4 + 1, "peak stored activations stays near L/k + k"
gc2, peak2 = chain_backward_checkpointed(x, Ws, dout, 5)
assert all(np.allclose(p, q) for p, q in zip(gf, gc2)), "segments need not divide L evenly"
e = 1e-6; W0 = Ws[0].copy(); Ws[0][1, 2] += e
lp = np.sum(chain_forward(x, Ws)[-1] * dout); Ws[0][1, 2] -= 2 * e
lm = np.sum(chain_forward(x, Ws)[-1] * dout); Ws[0][:] = W0
assert np.isclose(gf[0][1, 2], (lp - lm) / (2 * e), atol=1e-6)
print("all good")
`,
solution:md`import numpy as np

def zero_memory_per_gpu(n_params, n_gpus, stage, k=12):
    N, P = n_params, n_gpus
    if stage == 0:
        return (2 + 2 + k) * N
    if stage == 1:
        return 2 * N + 2 * N + k * N / P
    if stage == 2:
        return 2 * N + (2 + k) * N / P
    if stage == 3:
        return (2 + 2 + k) * N / P
    raise ValueError(stage)

def activation_bytes_per_layer(s, b, h, a, recompute="none"):
    if recompute == "full":
        return 2 * s * b * h
    if recompute == "selective":
        return 34 * s * b * h
    return s * b * h * (34 + 5 * a * s / h)

def checkpoint_memory(L, k):
    return int(np.ceil(L / k)) + k

def best_segment(L):
    return min(range(1, L + 1), key=lambda k: (checkpoint_memory(L, k), k))

def chain_forward(x, Ws):
    acts = [x]
    for W in Ws:
        x = np.tanh(x @ W)
        acts.append(x)
    return acts

def chain_backward_full(x, Ws, dout):
    acts = chain_forward(x, Ws)
    grads = [None] * len(Ws)
    g = dout
    for i in range(len(Ws) - 1, -1, -1):
        g = g * (1 - acts[i + 1] ** 2)
        grads[i] = acts[i].T @ g
        g = g @ Ws[i].T
    return grads, len(acts)

def chain_backward_checkpointed(x, Ws, dout, k):
    L = len(Ws)
    ckpt = {0: x}
    h = x
    for i in range(L):
        h = np.tanh(h @ Ws[i])
        if (i + 1) % k == 0 and i + 1 < L:
            ckpt[i + 1] = h
    peak = len(ckpt)
    grads = [None] * L
    g = dout
    starts = sorted(ckpt)
    for s in reversed(starts):
        e = min(s + k, L)
        seg = chain_forward(ckpt[s], Ws[s:e])
        peak = max(peak, len(ckpt) + len(seg) - 1)
        for i in range(e - 1, s - 1, -1):
            a_in, a_out = seg[i - s], seg[i - s + 1]
            g = g * (1 - a_out ** 2)
            grads[i] = a_in.T @ g
            g = g @ Ws[i].T
        del ckpt[s]
    return grads, peak
`}},
{id:"sy3",title:"Data parallelism and collective communication",
brief:md`
## Data parallelism

The simplest way to use many accelerators is to give each one a full copy of the model and a different slice of the batch. Each **worker** computes gradients on its slice; the gradients are averaged across workers; every worker applies the same update and stays in lockstep. Mathematically this is ordinary minibatch SGD with a larger batch. The only new ingredient is the averaging step, an **all-reduce**, and the whole art of data parallelism is making that step cheap.

## The α–β model

To reason about communication without a cluster, use the **α–β model** (often credited to Hockney): sending a message of $n$ bytes between two machines costs $\alpha + n\beta$, where $\alpha$ is a fixed latency (microseconds, for software and switching) and $\beta$ is the inverse bandwidth. Small messages are latency-bound, large ones bandwidth-bound, and the crossover is at $n = \alpha/\beta$. With $\alpha = 5\,\mu$s and 100 GB/s, that is 500 KB: anything smaller should be batched together.

## Collectives

Distributed training is built from a handful of **collective operations**, defined by MPI decades before deep learning. **Broadcast** sends one worker's data to all. **Reduce-scatter** sums the workers' vectors elementwise and leaves each worker with one $1/P$ shard of the result. **All-gather** gives every worker every shard. **All-reduce**, the sum delivered to everyone, is exactly reduce-scatter followed by all-gather, and that decomposition is the key to both the ring algorithm and ZeRO (module 2). **All-to-all**, where each worker sends a different piece to every other, routes tokens to experts in mixture-of-experts models (DE 404).

## Ring all-reduce

Arrange $P$ workers in a ring and split each vector into $P$ chunks. In reduce-scatter, each worker passes one chunk to its neighbour, which adds its own copy and passes the running sum on; after $P - 1$ steps each worker holds one fully reduced chunk. In all-gather, the reduced chunks circulate for another $P - 1$ steps. Each worker sends $2(P - 1)/P$ times the vector size in total, under twice the data, regardless of $P$. The proof in this module shows this is optimal for any algorithm of this shape: every worker must receive at least $(P - 1)N/P$ elements in each phase.

The algorithm was worked out for clusters of workstations (Patarasuk and Yuan, 2009) and brought to deep learning by Baidu in 2017; Uber's Horovod (Sergeev and Del Balso, 2018) packaged it for TensorFlow and made it standard. Its weakness is latency: $2(P - 1)$ sequential steps, so the full cost is
$$T_{\text{ring}} = 2(P - 1)\alpha + 2\frac{P - 1}P\,n\beta.$$
Tree-shaped algorithms such as recursive doubling need only $\log_2P$ steps but send the full vector at each, $\log_2P(\alpha + n\beta)$, so they win for small messages and large $P$. Rabenseifner's algorithm and the double binary trees in NVIDIA's NCCL library combine both virtues. The lab computes the crossover.

:::check Doubling $P$ for a large ring all-reduce changes its time by roughly how much?
Almost nothing. The bandwidth term $2\frac{P - 1}Pn\beta$ moves from, say, $\frac74n\beta$ to $\frac{15}8n\beta$. Only the latency term grows linearly. This is why data parallelism scales so well for large models with large gradients.
:::

## Overlapping communication with computation

Gradients do not all appear at once. The backward pass produces the last layer's gradients first, so their all-reduce can start while earlier layers are still being differentiated. PyTorch's DistributedDataParallel (Li et al., 2020) groups gradients into **buckets** of about 25 MB by default: large enough to amortise latency, small enough to start communicating early. When a bucket fills, its all-reduce is launched asynchronously. Done well, almost all communication hides behind the backward pass, and the step takes barely longer than on one GPU. Gradient accumulation, summing gradients over several micro-batches before communicating, reduces the frequency of all-reduces further.

:::pitfall Every worker must agree on the order
Collectives are matched by order, not by name. If one worker skips a parameter (an unused branch of the model) or registers buckets in a different order, the ring deadlocks or silently sums the wrong tensors. DDP's \`find_unused_parameters\` option and its strict bucket ordering exist because of this.
:::

## The large-batch problem

Data parallelism multiplies the batch size by $P$. Does a bigger batch train as well? Goyal et al. (2017) trained ResNet-50 on ImageNet in one hour with batches of 8,192 images on 256 GPUs, matching small-batch accuracy, using two rules: scale the learning rate linearly with the batch size, and warm it up gradually over the first five epochs. Layer-wise adaptive methods, LARS and then LAMB (You et al., 2017, 2019), pushed further; LAMB trained BERT in 76 minutes.

There is a limit. McCandlish et al. (2018) defined the **gradient noise scale**, roughly the ratio of the gradient's variance to its squared norm. Below the corresponding **critical batch size**, doubling the batch halves the number of steps needed; above it, extra examples per step are mostly wasted. The critical batch grows as training proceeds and loss falls, which is why large language-model runs often ramp the batch size up during training. Beyond it, more data parallelism buys throughput but not speed, and the other parallelisms of module 4 take over.

## Beyond lockstep

Synchronous all-reduce every step requires fast interconnect. Several lines of work relax it: gradient compression (1-bit SGD, PowerSGD), which shrinks messages at some cost in accuracy, and local SGD, in which workers take many independent steps between synchronisations. DiLoCo (Douillard et al., 2023) applied the latter to language models, synchronising only every few hundred steps with an outer optimiser, enabling training across poorly connected data centres. These are active research areas with real trade-offs.

## The lab

You will simulate a ring of workers as Python arrays, implement reduce-scatter and all-gather by passing chunks around the ring, and verify both the sum and the exact number of elements each worker sends. Then you will implement the α–β cost model for ring and tree all-reduce, find where each wins, and write DDP's bucketing logic.
`,
read:[
{min:40,t:"Li et al., PyTorch Distributed: Experiences on Accelerating Data Parallel Training (2020)",u:"https://arxiv.org/abs/2006.15704",req:true},
{min:30,t:"Sergeev and Del Balso, Horovod: fast and easy distributed deep learning in TensorFlow (2018)",u:"https://arxiv.org/abs/1802.05799",req:true},
{min:30,t:"Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (2017)",u:"https://arxiv.org/abs/1706.02677",req:true},
{min:40,t:"Patarasuk and Yuan, Bandwidth Optimal All-reduce Algorithms for Clusters of Workstations (2009)",u:"https://doi.org/10.1016/j.jpdc.2008.09.002",req:false},
{min:40,t:"Thakur, Rabenseifner and Gropp, Optimization of Collective Communication Operations in MPICH (2005)",u:"https://doi.org/10.1177/1094342005051521",req:false},
{min:60,t:"Austin et al., How to Scale Your Model, part on sharding and collectives",u:"https://jax-ml.github.io/scaling-book/",req:false}],
ex:[
{t:"num",q:md`In ring all-reduce over 8 workers, how many gigabytes does each worker send to all-reduce 1 GB of gradients?`,a:1.75,tol:1e-9,why:md`$2(P - 1)/P\times1 = 1.75$ GB: half in reduce-scatter, half in all-gather. As $P$ grows this approaches 2 GB, independent of $P$.`},
{t:"num",q:md`With per-message latency $\alpha = 5\,\mu$s and bandwidth 100 GB/s, how many milliseconds does a ring all-reduce of 1 GB over 8 workers take? (2 decimal places)`,a:17.57,tol:0.01,why:md`$2(P - 1)\alpha + 2\frac{P - 1}{P}n\beta = 0.00007 + 0.0175$ s.`},
{t:"num",q:md`A 1-billion-parameter model trained with plain data parallelism and bf16 gradients must all-reduce how many gigabytes of gradients per step?`,a:2,tol:0,why:md`2 bytes per parameter. Overlapping this with the backward pass, bucket by bucket, hides most of it.`},
{t:"mc",q:md`Why is ring all-reduce called bandwidth-optimal?`,o:["Every worker must receive about 2(P − 1)/P of the data in any all-reduce built from reduce-scatter and all-gather, and the ring achieves exactly that with every link busy at every step","It has the lowest latency","It uses a tree","It compresses gradients"],a:0,why:md`Its weakness is latency: $2(P - 1)$ sequential steps, which is why small messages use trees or hierarchical schemes.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Data parallelism replicates the model and splits the batch","Gradient bucketing lets communication of early buckets overlap with computing later gradients","Linear learning-rate scaling with warmup let Goyal et al. train ImageNet with 8,192-image batches","Data parallelism reduces the memory needed per GPU for model states","An all-reduce can be built from a reduce-scatter followed by an all-gather"],a:[0,1,2,4],why:md`Plain data parallelism keeps a full copy of parameters, gradients and optimiser state on every GPU; sharding (ZeRO/FSDP) is what reduces it.`},
{t:"proof",q:md`Each of $P$ workers holds a vector of $N$ elements, and all must end with the elementwise sum. Assume each output element is computed by one worker (as in reduce-scatter) and then distributed. Prove that some worker must receive at least $(P - 1)N/P$ elements in the reduce-scatter phase, and every worker at least $(P - 1)N/P$ in the all-gather phase.`,sol:md`Let worker $i$ be responsible for $n_i$ output elements, with $\sum_in_i = N$. Messages combine values of the same coordinate only, so each value sent carries information about one coordinate.

Reduce-scatter: worker $j$'s input is available nowhere else, and each of the $N - n_j$ coordinates it is not responsible for must contribute to another worker's output. So $j$ must send at least one value for each of them, $N - n_j$ in all, whether raw or pre-summed with values it has received. Summing over workers, at least $PN - N = (P - 1)N$ values are sent in total. Every value sent is received by someone, so the workers receive at least $(P - 1)N$ in total, and some worker receives at least the average, $(P - 1)N/P$.

All-gather: worker $i$ must end with all $N$ reduced elements but computed only $n_i$ of them, so it must receive at least $N - n_i$. With equal shares $n_i = N/P$, every worker receives at least $(P - 1)N/P$.

The ring sends and receives exactly $(P - 1)N/P$ per worker in each phase, by pre-summing along the path, so it meets both bounds. ∎`}
],
lab:{title:"Lab: ring all-reduce, cost models and gradient bucketing",pkgs:["numpy"],
prompt:md`Simulate $P$ workers as a list of arrays, passing messages around a ring (worker $r$ sends to $r + 1$ mod $P$).

1. \`reduce_scatter(arrays)\`: split each array into $P$ chunks with \`np.array_split\`; in step $s = 0, \ldots, P - 2$, worker $r$ sends its current chunk $(r - s)\bmod P$ to the next worker, which adds it to its own copy. Return \`(owned, sent)\`, where worker $r$ ends owning the fully reduced chunk $(r + 1)\bmod P$ and \`sent\` counts elements each worker sent.
2. \`all_gather(owned)\`: circulate the owned chunks for $P - 1$ steps so every worker has all of them; return \`(full_arrays, sent)\`.
3. \`ring_allreduce(arrays)\`: the two combined, returning \`(results, total_sent)\`.
4. \`allreduce_time(n_bytes, P, alpha, beta, algo="ring")\`: the $\alpha$–$\beta$ cost of a ring, $2(P - 1)\alpha + 2\frac{P - 1}{P}n\beta$, or of recursive doubling (\`"tree"\`), $\log_2P\,(\alpha + n\beta)$.
5. \`bucket_gradients(sizes, bucket_bytes)\`: walking layers from last to first, add each layer's gradient to the current bucket and close the bucket once its total reaches \`bucket_bytes\`. Return the list of buckets as lists of layer indices.`,
starter:md`import numpy as np

def reduce_scatter(arrays):
    pass

def all_gather(owned):
    pass

def ring_allreduce(arrays):
    pass

def allreduce_time(n_bytes, P, alpha, beta, algo="ring"):
    pass

def bucket_gradients(sizes, bucket_bytes):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
for P, N in [(2, 10), (4, 16), (5, 23), (8, 64)]:
    arrs = [rng.normal(size=N) for _ in range(P)]
    out, sent = ring_allreduce(arrs)
    total = np.sum(arrs, axis=0)
    assert all(np.allclose(o, total) for o in out), "every worker ends with the full sum"
    if N % P == 0:
        assert np.allclose(sent, 2 * (P - 1) / P * N), "each worker sends 2(P-1)/P of the data, independent of P for large P"
owned, s = reduce_scatter([np.arange(8.0), np.ones(8), np.full(8, 2.0), np.zeros(8)])
tot = np.arange(8.0) + 3
assert sorted(np.concatenate(owned).tolist()) == sorted(tot.tolist()) and all(len(o) == 2 for o in owned), "reduce-scatter leaves each worker one fully reduced chunk"
assert np.allclose(owned[0], tot[2:4]), "worker r owns chunk (r + 1) mod P"
g, _ = all_gather([np.array([1.0]), np.array([2.0]), np.array([0.0])])
assert all(np.allclose(x, [0.0, 1.0, 2.0]) for x in g)
nb = 1e9
assert np.isclose(allreduce_time(nb, 8, 5e-6, 1 / 100e9), 14 * 5e-6 + 1.75 * nb / 100e9)
assert allreduce_time(1e3, 64, 5e-6, 1 / 100e9, "tree") < allreduce_time(1e3, 64, 5e-6, 1 / 100e9, "ring"), "small messages: latency dominates, trees win"
assert allreduce_time(1e9, 64, 5e-6, 1 / 100e9, "ring") < allreduce_time(1e9, 64, 5e-6, 1 / 100e9, "tree"), "large messages: bandwidth dominates, rings win"
b = bucket_gradients([10, 30, 5, 40, 20], 50)
assert b == [[4, 3], [2, 1, 0]], "buckets fill in reverse layer order, matching the order gradients become ready in backward"
assert sorted(sum(bucket_gradients([1] * 7, 3), [])) == list(range(7))
print("all good")
`,
solution:md`import numpy as np

def reduce_scatter(arrays):
    P = len(arrays)
    chunks = [np.array_split(a.astype(float), P) for a in arrays]
    sent = np.zeros(P)
    for step in range(P - 1):
        msgs = []
        for r in range(P):
            c = (r - step) % P
            msgs.append((r, (r + 1) % P, c, chunks[r][c].copy()))
        for src, dst, c, data in msgs:
            chunks[dst][c] = chunks[dst][c] + data
            sent[src] += data.size
    owned = [chunks[r][(r + 1) % P] for r in range(P)]
    return owned, sent

def all_gather(owned):
    P = len(owned)
    have = [{(r + 1) % P: owned[r].copy()} for r in range(P)]
    sent = np.zeros(P)
    for step in range(P - 1):
        msgs = []
        for r in range(P):
            c = (r + 1 - step) % P
            msgs.append((r, (r + 1) % P, c, have[r][c]))
        for src, dst, c, data in msgs:
            have[dst][c] = data.copy()
            sent[src] += data.size
    return [np.concatenate([have[r][c] for c in range(P)]) for r in range(P)], sent

def ring_allreduce(arrays):
    owned, s1 = reduce_scatter(arrays)
    full, s2 = all_gather(owned)
    return full, s1 + s2

def allreduce_time(n_bytes, P, alpha, beta, algo="ring"):
    if algo == "ring":
        return 2 * (P - 1) * alpha + 2 * (P - 1) / P * n_bytes * beta
    if algo == "tree":
        return np.log2(P) * (alpha + n_bytes * beta)
    raise ValueError(algo)

def bucket_gradients(sizes, bucket_bytes):
    buckets, cur, tot = [], [], 0
    for i in reversed(range(len(sizes))):
        cur.append(i)
        tot += sizes[i]
        if tot >= bucket_bytes:
            buckets.append(cur)
            cur, tot = [], 0
    if cur:
        buckets.append(cur)
    return buckets
`}},
{id:"sy4",title:"Model parallelism: tensor, pipeline and sequence",
brief:md`
## When one GPU cannot hold the model

Data parallelism and ZeRO (modules 2 and 3) split the batch and the model state, but every GPU still executes every layer in full. Once a single layer's activations and working memory no longer fit, or once the batch cannot grow any further without exceeding the critical batch size, we must split the computation of the model itself. There are three ways to cut a transformer: within each matrix (**tensor parallelism**), between layers (**pipeline parallelism**), and along the sequence (**sequence** or **context parallelism**). Large runs use all of them at once.

## Tensor parallelism

Megatron-LM (Shoeybi et al., 2019) observed that a transformer's MLP, $\text{GELU}(XW_1)W_2$, can be split across $P$ GPUs with only one synchronisation. Split $W_1$ by columns: each GPU computes its own slice of the hidden activations, $XW_1^{(i)}$, and because GELU acts elementwise it can be applied locally. Split $W_2$ by rows conformably: each GPU multiplies its hidden slice by its rows of $W_2$, producing a full-sized partial result, and the partial results are summed with one all-reduce. The proof in this module shows why the order matters: splitting $W_1$ by rows would produce partial sums that must be combined *before* the nonlinearity, costing an extra synchronisation.

Attention splits even more naturally, by heads: each GPU computes a subset of heads with its columns of $W_Q$, $W_K$, $W_V$, then multiplies by its rows of the output projection, again ending in one all-reduce. A transformer layer thus needs two all-reduces in the forward pass and two in the backward. Megatron trained an 8.3-billion-parameter model on 512 GPUs at 76% scaling efficiency this way.

The cost is that these all-reduces carry activations, at every layer, on the critical path, with little opportunity for overlap. Tensor parallelism therefore lives inside one server, where NVLink provides an order of magnitude more bandwidth than the network between servers. Eight-way tensor parallelism, one server's worth of GPUs, is the common choice.

:::check Why does tensor parallelism reduce activation memory per GPU but data parallelism does not?
Under tensor parallelism each GPU stores only its slice of the hidden activations and its subset of attention heads. Under data parallelism each GPU stores full activations for its share of the batch. **Sequence parallelism** (Korthikanti et al., 2022) closes the remaining gap by also sharding the layer-norm and dropout activations along the sequence, replacing each all-reduce with a reduce-scatter and an all-gather of the same total cost.
:::

## Pipeline parallelism

Pipeline parallelism assigns consecutive blocks of layers to different devices, called **stages**. Stage 1 computes its layers and sends the activations to stage 2, and so on; gradients flow back in reverse. Only activations at stage boundaries cross the network, so pipelines work well across servers.

The problem is idleness. With one batch, only one stage works at a time. GPipe (Huang et al., 2019) splits the batch into $m$ **micro-batches** and streams them through: all forwards, then all backwards. The schedule still has a ramp-up and a ramp-down, the **pipeline bubble**, and the exam proves that its idle fraction with $p$ stages is
$$\frac{p - 1}{m + p - 1}.$$
With 4 stages and 4 micro-batches nearly half the time is wasted; GPipe recommended $m\ge4p$ to make the bubble small. But GPipe must store activations for all $m$ micro-batches at once.

The **1F1B** schedule of PipeDream (Narayanan et al., 2019) interleaves: after its warm-up, each stage alternates one forward and one backward, so at most $p$ micro-batches are in flight and activation memory no longer grows with $m$. The bubble is unchanged. Narayanan et al. (2021) reduced it further with **interleaved** stages, giving each device several non-adjacent chunks of layers so that the bubble shrinks by the number of chunks, at the cost of more communication. Later "zero-bubble" schedules split the backward pass into its activation-gradient and weight-gradient halves and use the latter to fill the gaps.

## Sequence and context parallelism

Long contexts create a third pressure: activations grow with sequence length, and attention with its square. **Ring attention** (Liu, Zaharia and Abbeel, 2023) splits the sequence into $P$ blocks. Each device keeps its query block and passes key–value blocks around a ring, merging each partial result with the online-softmax rule from FlashAttention (DE 404). After $P$ steps each device holds exact attention output for its queries, and sending the next block overlaps with computing on the current one. The result is mathematically identical to unsharded attention, which the lab verifies. With causal masking the blocks have unequal work, so implementations reorder the sequence to balance it. DeepSpeed-Ulysses takes the other route, using an all-to-all to switch from sharding by sequence to sharding by heads for the attention computation.

## Putting it together

These dimensions compose into a device mesh. A common recipe is tensor parallelism inside each server, pipeline parallelism across a few servers, and data parallelism (usually ZeRO/FSDP) across everything else, with context parallelism added for long sequences and expert parallelism for mixture-of-experts models. Narayanan et al. (2021) trained a trillion-parameter model on 3,072 A100s at 52% of peak this way. Meta's Llama 3 405B used eight-way tensor parallelism, sixteen pipeline stages and FSDP-style data parallelism across the remaining GPUs, adding context parallelism for its long-context phase. Choosing the mesh is an optimisation problem over memory, bandwidth at each level of the network, and bubble overhead, and the project asks you to solve one.

:::pitfall Parallelism changes numerics slightly
Every parallel scheme reorders floating-point additions, so results differ from a single-GPU run in the last bits and may drift over a long run. Tests should compare against a reference with a tolerance, never for bit equality, unless the system was built for determinism.
:::

## The lab

You will implement Megatron's column- and row-parallel layers, a tensor-parallel MLP and multi-head attention, and check them against the unsharded computation. You will generate a GPipe schedule as a list of operations, measure its bubble and confirm the formula, and implement ring attention with the online-softmax merge.
`,
read:[
{min:40,t:"Shoeybi et al., Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (2019)",u:"https://arxiv.org/abs/1909.08053",req:true},
{min:45,t:"Narayanan et al., Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (2021)",u:"https://arxiv.org/abs/2104.04473",req:true},
{min:30,t:"Huang et al., GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism (2019)",u:"https://arxiv.org/abs/1811.06965",req:true},
{min:30,t:"Liu, Zaharia and Abbeel, Ring Attention with Blockwise Transformers for Near-Infinite Context (2023)",u:"https://arxiv.org/abs/2310.01889",req:false},
{min:30,t:"Narayanan et al., PipeDream: Generalized Pipeline Parallelism for DNN Training (2019)",u:"https://arxiv.org/abs/1806.03377",req:false},
{min:90,t:"Austin et al., How to Scale Your Model, parts on transformer parallelism",u:"https://jax-ml.github.io/scaling-book/",req:false}],
ex:[
{t:"num",q:md`What fraction of time is idle bubble in a GPipe schedule with 4 stages and 4 micro-batches? (4 decimal places)`,a:0.428571,tol:2e-4,why:md`$(p - 1)/(m + p - 1) = 3/7$. Nearly half the time is wasted.`},
{t:"num",q:md`With 8 stages and 64 micro-batches? (4 decimal places)`,a:0.098592,tol:2e-4,why:md`$7/71$. More micro-batches per batch shrink the bubble, at the cost of more activation memory (GPipe) or a more complex schedule (1F1B).`},
{t:"num",q:md`With Megatron-style tensor parallelism, how many all-reduces does one transformer layer need in the forward pass?`,a:2,tol:0,why:md`One after the attention block's row-parallel output projection and one after the MLP's row-parallel second matrix. The backward pass needs two more.`},
{t:"mc",q:md`Why is tensor parallelism usually confined to the GPUs within one server?`,o:["It communicates activations at every layer, several times per step, so it needs the very high bandwidth of intra-node links such as NVLink; across nodes it would be bandwidth-bound","It needs identical GPUs","It only works for attention","It cannot be combined with data parallelism"],a:0,why:md`Pipeline parallelism, which communicates only at stage boundaries, and data parallelism, which communicates once per step, tolerate slower inter-node links. This hierarchy shapes "3D parallelism".`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Splitting an MLP's first matrix by columns and the second by rows needs no communication between them","Pipeline parallelism splits the layers of the model across devices","The 1F1B schedule reduces the number of micro-batches whose activations must be stored at once","Ring attention changes the attention output slightly","Sequence or context parallelism splits the tokens of one sequence across devices"],a:[0,1,2,4],why:md`Ring attention is exact, using the online-softmax merge of DE 404 module 5.`},
{t:"proof",q:md`Let $X\in\mathbb R^{T\times d}$, $W_1 = [W_1^{(1)}\ \cdots\ W_1^{(P)}]$ split by columns, and $W_2$ split by rows into $W_2^{(1)}, \ldots, W_2^{(P)}$ conformably, and let $\sigma$ act elementwise. Prove that $\sigma(XW_1)W_2 = \sum_{i=1}^P\sigma(XW_1^{(i)})W_2^{(i)}$, and explain why splitting $W_1$ by rows instead would require communication before $\sigma$.`,sol:md`$XW_1 = [XW_1^{(1)}\ \cdots\ XW_1^{(P)}]$ (block columns), and since $\sigma$ acts elementwise, $\sigma(XW_1) = [\sigma(XW_1^{(1)})\ \cdots\ \sigma(XW_1^{(P)})]$. Multiplying a block row by a block column gives $\sum_i\sigma(XW_1^{(i)})W_2^{(i)}$. Each term is computed on one device from the full input $X$ and local weights, and only the final sum needs an all-reduce.

If $W_1$ were split by rows (with $X$ split by columns), each device would hold a partial sum $X^{(i)}W_1^{(i)}$, and $XW_1 = \sum_iX^{(i)}W_1^{(i)}$. Since $\sigma$ is nonlinear, $\sigma(\sum_i\cdot)\ne\sum_i\sigma(\cdot)$, so the partial sums would have to be all-reduced before applying $\sigma$: an extra synchronisation. ∎`}
],
lab:{title:"Lab: Megatron tensor parallelism, pipeline bubbles and ring attention",pkgs:["numpy"],
prompt:md`Simulate devices with lists of shards; all functions must reproduce the unsharded computation.

1. \`gelu(x)\` (tanh approximation), \`column_parallel(x, W, P)\` returning each shard's output, and \`row_parallel(x_shards, W, P)\` returning \`(summed_output, number_of_partial_sums)\`. Split with \`np.array_split\`.
2. \`tp_mlp(x, W1, W2, P)\`: column-parallel first layer, local GELU, row-parallel second layer.
3. \`tp_attention(x, Wq, Wk, Wv, Wo, heads, P)\`: causal multi-head attention with heads divided evenly among \`P\` ranks; each rank computes its heads and multiplies by its rows of \`Wo\`; the results are summed.
4. \`gpipe_bubble(p, m)\`, \`gpipe_schedule(p, m)\` (all forwards, then all backwards, each taking one time unit; stage $s$ runs the forward of micro-batch $j$ at time $s + j$, and backwards run in reverse stage order after the last forward), returning \`(time, stage, microbatch, "F" or "B")\` tuples, and \`schedule_bubble(ops, p)\`, the idle fraction of a schedule.
5. \`merge(a, b)\` for online-softmax states \`(m, l, o)\` over rows, and \`ring_attention(Q, K, V, P)\`: non-causal attention with the sequence split into \`P\` blocks; device $r$ keeps its query block and visits key/value blocks $r, r + 1, \ldots$ around the ring, merging partial results.`,
starter:md`import numpy as np

def gelu(x):
    pass

def column_parallel(x, W, P):
    pass

def row_parallel(x_shards, W, P):
    pass

def tp_mlp(x, W1, W2, P):
    pass

def tp_attention(x, Wq, Wk, Wv, Wo, heads, P):
    pass

def gpipe_bubble(p, m):
    pass

def gpipe_schedule(p, m):
    pass

def schedule_bubble(ops, p):
    pass

def merge(a, b):
    pass

def ring_attention(Q, K, V, P):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=(6, 16)); W1 = rng.normal(size=(16, 64)) / 4; W2 = rng.normal(size=(64, 16)) / 8
for P in (1, 2, 4, 8):
    shards = column_parallel(x, W1, P)
    assert len(shards) == P and np.allclose(np.concatenate(shards, 1), x @ W1)
    assert np.allclose(tp_mlp(x, W1, W2, P), gelu(x @ W1) @ W2), "column then row parallelism needs no communication between the two matmuls"
y, n = row_parallel(np.array_split(x, 2, axis=1), rng.normal(size=(16, 3)), 2)
assert n == 2
Wq, Wk, Wv, Wo = (rng.normal(size=(16, 16)) / 4 for _ in range(4))
def full_attn(x):
    return tp_attention(x, Wq, Wk, Wv, Wo, 4, 1)
T, d, H = 6, 16, 4; dh = 4; ref = np.zeros((T, d))
for h in range(H):
    sl = slice(h * dh, (h + 1) * dh)
    S = (x @ Wq[:, sl]) @ (x @ Wk[:, sl]).T / 2; S[np.triu_indices(T, 1)] = -np.inf
    A = np.exp(S - S.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
    ref[:, sl] = A @ (x @ Wv[:, sl])
ref = ref @ Wo
for P in (1, 2, 4):
    assert np.allclose(tp_attention(x, Wq, Wk, Wv, Wo, 4, P), ref), "splitting heads across ranks needs one all-reduce after the output projection"
assert np.isclose(gpipe_bubble(4, 4), 3 / 7) and np.isclose(gpipe_bubble(8, 64), 7 / 71)
for p, m in [(4, 4), (4, 16), (8, 32)]:
    ops = gpipe_schedule(p, m)
    assert len(ops) == 2 * p * m
    when = {(st, j, k): t for t, st, j, k in ops}
    assert len({(t, st) for t, st, _, _ in ops}) == len(ops), "a stage does one thing at a time"
    for st in range(1, p):
        for j in range(m):
            assert when[(st, j, "F")] > when[(st - 1, j, "F")], "a stage runs a forward only after the previous stage has"
            assert when[(st - 1, j, "B")] > when[(st, j, "B")], "and a backward only after the next stage has"
    assert np.isclose(schedule_bubble(ops, p), gpipe_bubble(p, m)), "the simulated schedule's idle fraction matches (p-1)/(m+p-1)"
Q, K, V = rng.normal(size=(24, 8)), rng.normal(size=(24, 8)), rng.normal(size=(24, 5))
S = Q @ K.T / np.sqrt(8); A = np.exp(S - S.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
for P in (1, 2, 3, 4):
    assert np.allclose(ring_attention(Q, K, V, P), A @ V), "rotating key/value blocks around a ring and merging softmax states is exact"
print("all good")
`,
solution:md`import numpy as np

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

def column_parallel(x, W, P):
    return [x @ Wi for Wi in np.array_split(W, P, axis=1)]

def row_parallel(x_shards, W, P):
    parts = [xi @ Wi for xi, Wi in zip(x_shards, np.array_split(W, P, axis=0))]
    return sum(parts), len(parts)

def tp_mlp(x, W1, W2, P):
    h = [gelu(hi) for hi in column_parallel(x, W1, P)]
    out, _ = row_parallel(h, W2, P)
    return out

def tp_attention(x, Wq, Wk, Wv, Wo, heads, P):
    T, d = x.shape
    dh = d // heads
    per = heads // P
    out = np.zeros((T, Wo.shape[1]))
    mask = np.tril(np.ones((T, T), bool))
    for r in range(P):
        cols = slice(r * per * dh, (r + 1) * per * dh)
        Q, K, V = x @ Wq[:, cols], x @ Wk[:, cols], x @ Wv[:, cols]
        O = np.zeros((T, per * dh))
        for h in range(per):
            sl = slice(h * dh, (h + 1) * dh)
            S = Q[:, sl] @ K[:, sl].T / np.sqrt(dh)
            S = np.where(mask, S, -np.inf)
            A = np.exp(S - S.max(1, keepdims=True))
            A /= A.sum(1, keepdims=True)
            O[:, sl] = A @ V[:, sl]
        out += O @ Wo[cols, :]
    return out

def gpipe_bubble(p, m):
    return (p - 1) / (m + p - 1)

def gpipe_schedule(p, m):
    ops = []
    for s in range(p):
        for j in range(m):
            ops.append((s + j, s, j, "F"))
    T = m + p - 1
    for s in range(p):
        for j in range(m):
            ops.append((T + (p - 1 - s) + j, s, j, "B"))
    return ops

def schedule_bubble(ops, p):
    T = max(t for t, _, _, _ in ops) + 1
    busy = len(ops)
    return 1 - busy / (p * T)

def merge(a, b):
    m1, l1, o1 = a
    m2, l2, o2 = b
    m = np.maximum(m1, m2)
    c1, c2 = np.exp(m1 - m), np.exp(m2 - m)
    l = c1 * l1 + c2 * l2
    return m, l, ((c1 * l1)[:, None] * o1 + (c2 * l2)[:, None] * o2) / l[:, None]

def ring_attention(Q, K, V, P):
    Qs, Ks, Vs = np.array_split(Q, P), np.array_split(K, P), np.array_split(V, P)
    d = Q.shape[1]
    outs = []
    for r in range(P):
        state = None
        for step in range(P):
            j = (r + step) % P
            S = Qs[r] @ Ks[j].T / np.sqrt(d)
            m = S.max(1)
            e = np.exp(S - m[:, None])
            st = (m, e.sum(1), (e @ Vs[j]) / e.sum(1)[:, None])
            state = st if state is None else merge(state, st)
        outs.append(state[2])
    return np.vstack(outs)
`}},
{id:"sy5",title:"Scaling laws as an engineering tool",
brief:md`
## Why scaling laws matter to an engineer

A frontier training run costs tens or hundreds of millions of dollars and can be done only once. You cannot tune it by trial and error. **Scaling laws**, the empirical regularity that loss falls as a smooth power law in parameters, data and compute over many orders of magnitude, let you run the trial and error on models a thousand times smaller and extrapolate. Hestness et al. (2017) observed power laws across translation, language modelling, image classification and speech; Kaplan et al. (2020) fitted them carefully for transformers. In this module the laws are not a scientific curiosity but a planning tool: how big should the model be, how many tokens should it see, and what loss will it reach?

## The compute-optimal frontier

For a fixed budget of $C\approx6ND$ FLOPs (module 1), a bigger model sees fewer tokens. Kaplan et al. concluded that model size should grow much faster than data, $N\propto C^{0.73}$, and the models of 2020–2021 followed: GPT-3 saw about 1.7 tokens per parameter. Hoffmann et al. (2022) revisited the question with over 400 models trained with properly tuned learning-rate schedules and reached a different answer. They used three methods: fixing model sizes and varying training length, fitting **IsoFLOP profiles** (loss against model size along curves of constant compute, each with a clear minimum), and fitting a parametric loss
$$L(N, D) = E + \frac A{N^\alpha} + \frac B{D^\beta},$$
where $E$ is the irreducible loss of the data and the other terms are the penalties for finite model and finite data. The first two methods gave $N^*\propto C^{0.50}$ and $C^{0.49}$: parameters and tokens should grow in equal proportion, about **20 tokens per parameter**. To demonstrate, they trained Chinchilla, 70 billion parameters on 1.4 trillion tokens, with the same compute as their 280-billion-parameter Gopher trained on 300 billion, and Chinchilla was better across the board. Later analyses traced most of the disagreement with Kaplan et al. to methodological choices, such as excluding embedding parameters and not tuning the learning-rate schedule to each run's length.

The proof in this module derives the closed-form optimum of the parametric law under $6ND = C$:
$$N^* = G\left(\frac C6\right)^{\beta/(\alpha+\beta)},\qquad G = \left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha+\beta)}.$$

## A replication with a lesson

Besiroglu et al. (2024) tried to reproduce the third method by reconstructing the data points from the paper's figure. They found that the published parametric fit ($\alpha = 0.34$, $\beta = 0.28$) did not fit the data well and was inconsistent with the other two methods. The lab exposes the symptom: at Gopher's budget of $5.76\times10^{23}$ FLOPs, the published constants imply an optimum of about 32 billion parameters at about 93 tokens per parameter, far from the 20 that Chinchilla itself was trained with. Refitting gave estimates consistent with roughly 20 tokens per parameter. The authors also noted that the reported confidence intervals were implausibly narrow, as if from hundreds of thousands of experiments. The lesson generalises: fitting a sum of power laws is ill-conditioned, small changes in the loss function or optimiser move the exponents, and a fit should be checked against the decision you will make with it.

:::check Why does fitting a pure power law $y = ax^{-b}$ to losses that approach a floor underestimate how quickly the reducible loss falls?
Near the floor, $y$ flattens. A pure power law can only flatten by having a small exponent, so it confuses "approaching $E$" with "improving slowly". Subtracting the right $E$ first restores the straight line in log–log space. The lab's \`fit_with_floor\` searches over candidate floors for exactly this reason.
:::

## Beyond compute-optimal: paying for inference

Compute-optimal means cheapest to *train* to a given loss. But a deployed model's lifetime cost includes inference, about $2N$ FLOPs per generated token, and a popular model may serve many more tokens than it was trained on. Sardana and Frankle (2023) added that cost to the objective: when expected inference demand is large, the optimum shifts to a smaller model trained on far more data, reaching the same loss with lower total cost. Practice had already moved this way. Llama 2 7B saw 2 trillion tokens (about 290 per parameter); Llama 3 8B saw about 15 trillion (nearly 1,900 per parameter), and its loss was still falling. The lab's \`min_cost_for_loss\` makes the trade-off concrete.

## Transferring hyperparameters

Extrapolation needs every small model to be trained well, but the best learning rate changes with width under standard parameterisation, so a sweep at small scale does not tell you what to use at large scale. **muP** (maximal update parameterisation; Yang et al., 2022) rescales initialisations and per-layer learning rates so that the optimal hyperparameters stay approximately fixed as width grows. Yang et al. tuned a 40-million-parameter proxy and transferred its settings to a 6.7-billion-parameter GPT-3, beating the published model for about 7% of the pre-training cost in tuning. Wortsman et al. (2023) showed that the training instabilities of large models, attention-logit growth and output-logit divergence, can be reproduced in small models at high learning rates, and that remedies found there (query–key layer normalisation, an auxiliary z-loss) transfer.

:::pitfall Loss is not capability
Scaling laws predict pre-training loss on the training distribution. Downstream accuracy on a particular benchmark can be a sharp, unpredictable function of that loss, and a different data mixture changes the constants entirely. Use scaling laws to choose $N$ and $D$ for a fixed data recipe, then measure capability directly.
:::

## The lab

You will implement the Chinchilla loss and its closed-form optimum, write a power-law fitter with and without an irreducible floor, invert the law to find the tokens needed to reach a target loss, and minimise total training-plus-inference cost over model sizes. One test reproduces the Besiroglu discrepancy from the published constants.
`,
read:[
{min:45,t:"Hoffmann et al., Training Compute-Optimal Large Language Models (Chinchilla, 2022)",u:"https://arxiv.org/abs/2203.15556",req:true},
{min:30,t:"Besiroglu, Erdil, Barnett and You, Chinchilla Scaling: A replication attempt (2024)",u:"https://arxiv.org/abs/2404.10102",req:true},
{min:30,t:"Sardana and Frankle, Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws (2023)",u:"https://arxiv.org/abs/2401.00448",req:true},
{min:45,t:"Yang et al., Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (muP, 2022)",u:"https://arxiv.org/abs/2203.03466",req:false},
{min:30,t:"Wortsman et al., Small-scale proxies for large-scale Transformer training instabilities (2023)",u:"https://arxiv.org/abs/2309.14322",req:false},
{min:30,t:"Hestness et al., Deep Learning Scaling is Predictable, Empirically (2017)",u:"https://arxiv.org/abs/1712.00409",req:false}],
ex:[
{t:"num",q:md`In the Chinchilla loss $E + A/N^\alpha + B/D^\beta$ with $\alpha = 0.34$ and $\beta = 0.28$, compute-optimal model size grows as $C^{\beta/(\alpha+\beta)}$. What is the exponent? (4 decimal places)`,a:0.451613,tol:2e-4,why:md`$0.28/0.62\approx0.452$, close to the 0.5 that the paper's other two methods found: parameters and data should grow roughly equally with compute.`},
{t:"num",q:md`Using $C = 6ND$ and the rule of thumb of 20 tokens per parameter, what model size in billions is compute-optimal for $10^{24}$ FLOPs? (1 decimal place)`,a:91.3,tol:0.2,why:md`$N = \sqrt{C/120}\approx9.13\times10^{10}$.`},
{t:"num",q:md`With Chinchilla's published fit ($E = 1.69$, $A = 406.4$, $B = 410.7$, $\alpha = 0.34$, $\beta = 0.28$), what loss does it predict for 70 billion parameters and 1.4 trillion tokens? (3 decimal places)`,a:1.937,tol:0.002,why:md`$1.69 + 406.4/(7\times10^{10})^{0.34} + 410.7/(1.4\times10^{12})^{0.28}\approx1.937$.`},
{t:"mc",q:md`Why are many deployed models trained far past the compute-optimal number of tokens?`,o:["Compute-optimality minimises training cost for a given loss; when the model will serve many tokens, a smaller model trained longer reaches the same loss with lower total cost, because inference cost scales with model size","Because more data always lowers the floor E","Because the Chinchilla law is wrong","Because longer training is more stable"],a:0,why:md`Sardana and Frankle make this precise; Llama 3 8B saw about 15 trillion tokens, nearly 2,000 per parameter.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Fitting a pure power law to losses that approach an irreducible floor underestimates the exponent","Besiroglu et al. found that Chinchilla's parametric fit was inconsistent with its other two estimation methods","muP parameterisation lets optimal learning rates found on small models transfer to large ones","Scaling-law extrapolations over several orders of magnitude are exact","Loss spikes and instabilities can be studied on small proxy models"],a:[0,1,2,4],why:md`Extrapolation is uncertain; the replication attempt reported confidence intervals that the original fit's were too narrow to support.`},
{t:"proof",q:md`Minimise $L(N, D) = E + AN^{-\alpha} + BD^{-\beta}$ subject to $6ND = C$. Prove that the optimum is $N^* = G(C/6)^{\beta/(\alpha+\beta)}$ with $G = (\alpha A/(\beta B))^{1/(\alpha+\beta)}$.`,sol:md`Substitute $D = C/(6N)$ to get $f(N) = AN^{-\alpha} + B(C/6)^{-\beta}N^\beta$. Setting $f'(N) = 0$:
$$-\alpha AN^{-\alpha-1} + \beta B(C/6)^{-\beta}N^{\beta-1} = 0\;\Rightarrow\;N^{\alpha+\beta} = \frac{\alpha A}{\beta B}(C/6)^\beta,$$
so $N^* = (\alpha A/(\beta B))^{1/(\alpha+\beta)}(C/6)^{\beta/(\alpha+\beta)}$. Since $f''(N) > 0$ for $N > 0$ (both terms are convex in $N$ for these exponents), this is the minimum, and $D^* = C/(6N^*)$ grows as $C^{\alpha/(\alpha+\beta)}$. ∎`}
],
lab:{title:"Lab: compute-optimal allocation, fitting with a floor, and inference-aware sizing",pkgs:["numpy"],
prompt:md`1. \`chinchilla_loss(N, D, E, A, B, alpha, beta)\` and the published constants in \`CHINCHILLA\`.
2. \`compute_optimal(C, E, A, B, alpha, beta)\`: the closed-form \`(N, D)\` under $C = 6ND$.
3. \`fit_power_law(x, y)\`: fit $y = ax^{-b}$ by least squares in log–log space, returning \`(a, b)\`; and \`fit_with_floor(x, y, floors)\`: for each candidate floor $E$ with $y > E$, fit $y - E = ax^{-b}$ the same way and keep the best by squared log error. Return \`(E, a, b)\`.
4. \`tokens_for_loss(target, N, E, A, B, alpha, beta)\`: the data needed to reach \`target\` with \`N\` parameters, or \`np.inf\` if impossible.
5. \`min_cost_for_loss(target, inference_tokens, Ns, E, A, B, alpha, beta)\`: over the candidate sizes \`Ns\`, minimise training cost $6ND$ plus inference cost $2N$ per served token. Return \`(N, D, cost)\`.`,
starter:md`import numpy as np

CHINCHILLA = dict(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)

def chinchilla_loss(N, D, E, A, B, alpha, beta):
    pass

def compute_optimal(C, E, A, B, alpha, beta):
    pass

def fit_power_law(x, y):
    pass

def fit_with_floor(x, y, floors):
    pass

def tokens_for_loss(target, N, E, A, B, alpha, beta):
    pass

def min_cost_for_loss(target, inference_tokens, Ns, E, A, B, alpha, beta):
    pass
`,
tests:md`import numpy as np
p = CHINCHILLA
C = 5.76e23
N, D = compute_optimal(C, **p)
assert np.isclose(6 * N * D, C)
Ns = np.logspace(9, 12, 4000)
Lg = chinchilla_loss(Ns, C / (6 * Ns), **p)
assert abs(np.log(Ns[Lg.argmin()] / N)) < 0.01, "the closed form matches a numerical search along the iso-FLOP curve"
assert 20e9 < N < 60e9 and 50 < D / N < 120, "the published parametric fit puts Gopher's budget at about 32B parameters and roughly 90 tokens per parameter"
N2, D2 = compute_optimal(10 * C, **p)
assert np.isclose(np.log(N2 / N) / np.log(10), p["beta"] / (p["alpha"] + p["beta"])), "optimal size grows as C^(beta/(alpha+beta))"
rng = np.random.default_rng(0)
x = np.logspace(18, 22, 12); y = 3.0 * x ** -0.05 * np.exp(rng.normal(0, 0.002, 12))
a, b = fit_power_law(x, y)
assert abs(b - 0.05) < 0.003 and abs(np.log(a / 3.0)) < 0.15
y2 = 1.7 + 50 * x ** -0.08
E, a2, b2 = fit_with_floor(x, y2, np.linspace(0, 2.5, 251))
assert abs(E - 1.7) < 0.02 and abs(b2 - 0.08) < 0.01, "an irreducible floor must be fitted, or the exponent is badly wrong"
assert fit_power_law(x, y2)[1] < 0.04
Nt = 7e9; tgt = chinchilla_loss(Nt, 20 * Nt, **p)
assert np.isclose(tokens_for_loss(tgt, Nt, **p), 20 * Nt, rtol=1e-9)
assert tokens_for_loss(1.0, Nt, **p) == np.inf, "below the floor no amount of data suffices"
grid = np.logspace(9, 11, 600)
n0, d0, c0 = min_cost_for_loss(tgt, 0.0, grid, **p)
n1, d1, c1 = min_cost_for_loss(tgt, 2e13, grid, **p)
assert n1 < n0 and d1 > d0, "when the model will serve many tokens, train a smaller model on more data"
assert c1 <= 6 * n0 * d0 + 2 * n0 * 2e13 + 1
print("all good")
`,
solution:md`import numpy as np

CHINCHILLA = dict(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)

def chinchilla_loss(N, D, E, A, B, alpha, beta):
    return E + A / N ** alpha + B / D ** beta

def compute_optimal(C, E, A, B, alpha, beta):
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N = G * (C / 6) ** (beta / (alpha + beta))
    return N, C / (6 * N)

def fit_power_law(x, y):
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return np.exp(intercept), -slope

def fit_with_floor(x, y, floors):
    best = None
    for E in floors:
        if np.any(y - E <= 0):
            continue
        a, b = fit_power_law(x, y - E)
        err = np.sum((np.log(y - E) - np.log(a * x ** -b)) ** 2)
        if best is None or err < best[0]:
            best = (err, E, a, b)
    return best[1], best[2], best[3]

def tokens_for_loss(target, N, E, A, B, alpha, beta):
    gap = target - E - A / N ** alpha
    if gap <= 0:
        return np.inf
    return (B / gap) ** (1 / beta)

def min_cost_for_loss(target, inference_tokens, Ns, E, A, B, alpha, beta):
    best = None
    for N in Ns:
        D = tokens_for_loss(target, N, E, A, B, alpha, beta)
        cost = 6 * N * D + 2 * N * inference_tokens
        if best is None or cost < best[2]:
            best = (N, D, cost)
    return best
`}},
{id:"sy6",title:"Running at scale: failures, checkpoints, instabilities and serving",
brief:md`
## Things break

At scale, failure is not an exception but a rate. If one GPU fails on average once every few years, a cluster of 16,000 of them, plus their memory, network cards, switches, cables and power supplies, fails every few hours. The mean time between failures (MTBF) of a system of $n$ independent components, each failing at rate $1/M$, is $M/n$: it falls in proportion to the cluster's size. Meta's Llama 3 report (Grattafiori et al., 2024) gives a rare public accounting: during 54 days of pre-training the 405B model there were 466 job interruptions, 419 of them unexpected, about one every three hours. About 78% of the unexpected ones were attributed to hardware, with faulty GPUs and their HBM memory the largest categories. Even so, automation kept effective training time above 90%.

The earlier OPT-175B project (Zhang et al., 2022) published its logbook, which is worth reading as an ethnography of a training run: over two months on 992 A100s there were at least 35 manual restarts and more than 100 hosts cycled out, alongside loss divergences fixed by lowering the learning rate and restarting from an earlier checkpoint.

## How often to checkpoint

The defence is checkpointing: periodically writing model and optimiser state to storage so a failure costs only the work since the last save. Checkpoint too often and you spend your time writing; too rarely and each failure throws away hours. If writing a checkpoint takes $C$ and failures arrive at rate $1/M$, then for interval $\tau$ the fraction of time wasted is approximately
$$w(\tau) = \frac C\tau + \frac\tau{2M},$$
checkpoint overhead plus, on average, half an interval of lost work per failure. The proof in this module shows the minimum is at **Young's interval** $\tau^* = \sqrt{2CM}$ (Young, 1974), where the two costs are equal and the waste is $\sqrt{2C/M}$. Daly (2006) refined the estimate for the regime where checkpoints are not small relative to the MTBF, adding restart cost and higher-order terms.

The formula's square roots carry a warning. As clusters grow, $M$ shrinks and waste rises as $1/\sqrt M$. The only way to keep up is to shrink $C$: **asynchronous checkpointing**, which copies state to host memory in seconds and writes it to storage in the background; sharded checkpoints written in parallel by every rank; and in-memory redundancy, where each node holds a copy of a neighbour's state so that recovery need not touch storage at all. The lab's Monte Carlo simulation checks Young's approximation against the real stochastic process, including restart costs.

:::check A cluster's MTBF falls from 4 hours to 1 hour. By what factor must checkpoint cost fall to keep the waste fraction unchanged?
Waste is $\sqrt{2C/M}$, so keeping $C/M$ constant requires $C$ to fall by the same factor of 4.
:::

## Silent failures and loss spikes

Not every failure announces itself. A GPU with a marginal arithmetic unit can produce wrong results without crashing (**silent data corruption**), and large operators now run periodic numerical self-tests to find such chips. Slow nodes, "stragglers", hold back every synchronous step, so monitoring per-rank step times matters as much as catching crashes.

Training itself can also fail. **Loss spikes**, sudden jumps in the training loss, appear in many large runs. The PaLM team (Chowdhery et al., 2022) saw about 20 spikes despite gradient clipping; their remedy was to restart from a checkpoint about 100 steps before the spike and skip roughly 200 to 500 data batches, which avoided recurrence. Spikes often trace to interactions between specific data and the optimiser state, and to growth in attention logits; module 5 described small-scale proxies for studying them. Detecting a spike quickly, before it corrupts the optimiser's moment estimates, is the first step, and the lab implements a rolling z-score detector of the kind used in training dashboards.

:::pitfall Determinism is harder than setting a seed
Floating-point addition is not associative, so any kernel whose reduction order depends on thread scheduling (atomic additions, some split-K matmuls) can give different bits on every run. Changing the number of GPUs or the batch composition changes the reduction order again. Bit-reproducible training requires deterministic kernels and a fixed parallel layout, at some cost in speed. The same effect explains why an inference server can return different outputs for the same prompt at temperature zero: the batch the request happens to share changes the arithmetic.
:::

## Serving

Inference has its own systems problems. Generation has two phases with opposite profiles: **prefill** processes the whole prompt at once and is compute-bound, while **decode** produces one token per step for each sequence and is memory-bound (module 1), so throughput depends on batching many sequences together. Early servers batched whole requests, making every request wait for the longest in its batch. **Orca** (Yu et al., 2022) introduced iteration-level, or **continuous**, batching: requests join and leave the batch at every decoding step. On GPT-3 175B it reported up to 36.9 times the throughput of NVIDIA's FasterTransformer at the same latency. **vLLM** (Kwon et al., 2023) then attacked memory fragmentation: by storing the KV cache in fixed-size pages, like an operating system's virtual memory, its **PagedAttention** cut wasted cache memory from the 60–80% it measured in existing systems to under 4%, allowing larger batches and 2 to 4 times higher throughput. Later systems separate prefill and decode onto different GPUs, or split long prefills into chunks so they do not stall decoding.

## Queues

Finally, a serving system is a queue, and queueing theory is merciless near saturation. **Little's law** says that the average number of requests in a stable system equals their arrival rate times the average time each spends there, $L = \lambda W$, for any arrival pattern. For the simplest model, Poisson arrivals at rate $\lambda$ and exponential service at rate $\mu$ (an M/M/1 queue), the mean time in the system is $1/(\mu - \lambda)$, which doubles between 90% and 95% utilisation and is unbounded at 100%. Capacity planning therefore targets utilisation well below 1, and tail latency, not average throughput, is what users feel.

## The lab

You will implement Young's interval, the waste model and the cluster MTBF; simulate goodput with random failures and confirm that the analytic optimum is near the simulated one; implement Little's law and the M/M/1 formula; and write a loss-spike detector.
`,
read:[
{min:60,t:"Grattafiori et al., The Llama 3 Herd of Models (2024), section 3.3 on infrastructure, scaling and efficiency",u:"https://arxiv.org/abs/2407.21783",req:true},
{min:40,t:"Zhang et al., OPT: Open Pre-trained Transformer Language Models (2022), including the training logbook",u:"https://arxiv.org/abs/2205.01068",req:true},
{min:30,t:"Yu et al., Orca: A Distributed Serving System for Transformer-Based Generative Models (2022)",u:"https://www.usenix.org/conference/osdi22/presentation/yu",req:true},
{min:15,t:"Young, A first order approximation to the optimum checkpoint interval (1974)",u:"https://doi.org/10.1145/361147.361115",req:false},
{min:30,t:"Daly, A higher order estimate of the optimum checkpoint interval for restart dumps (2006)",u:"https://doi.org/10.1016/j.future.2004.11.016",req:false},
{min:40,t:"Kwon et al., Efficient Memory Management for Large Language Model Serving with PagedAttention (2023)",u:"https://arxiv.org/abs/2309.06180",req:false}],
ex:[
{t:"num",q:md`A checkpoint takes 6 minutes to write and the cluster fails on average every 3 hours. What checkpoint interval does Young's formula $\sqrt{2CM}$ give, in minutes? (1 decimal place)`,a:46.5,tol:0.1,why:md`$\sqrt{2\times0.1\times3}\approx0.775$ hours.`},
{t:"num",q:md`Llama 3 405B's pre-training saw 466 job interruptions in 54 days. What was the mean time between interruptions, in hours? (2 decimal places)`,a:2.78,tol:0.01,why:md`$54\times24/466\approx2.78$. About 78% were attributed to hardware, mostly GPUs and their memory.`},
{t:"num",q:md`A server processes requests at 10 per second (exponential service times) and they arrive at 9.5 per second (Poisson). What is the mean time in the system, in seconds, for an M/M/1 queue?`,a:2,tol:1e-9,why:md`$1/(\mu - \lambda) = 1/0.5$. At 90% utilisation it would be 1 second; latency explodes near saturation.`},
{t:"mc",q:md`What does continuous (iteration-level) batching change in LLM serving?`,o:["Requests join and leave the batch at every decoding step instead of waiting for the whole batch to finish, so short requests do not wait for long ones and the GPU stays full","It makes every request the same length","It batches requests across different models","It removes the need for a KV cache"],a:0,why:md`Orca introduced it; with paged KV-cache memory (vLLM), it raised throughput several-fold.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The mean time between failures of a cluster falls in proportion to its number of components","Checkpointing too often wastes time writing checkpoints; too rarely wastes time redoing lost work","Loss spikes in large runs are often handled by rewinding to an earlier checkpoint and skipping the offending data batches","Little's law relates mean concurrency, arrival rate and mean time in system for any stable queue","Bitwise-identical results across different numbers of GPUs are the default"],a:[0,1,2,3],why:md`Different parallel layouts change the order of floating-point reductions, so results usually differ in the last bits unless deterministic algorithms are enforced.`},
{t:"proof",q:md`If checkpoints cost $C$ and failures arrive at rate $1/M$, the fraction of time wasted is approximately $w(\tau) = C/\tau + \tau/(2M)$ for checkpoint interval $\tau$ (checkpoint overhead plus, on average, half an interval of lost work per failure). Prove that $w$ is minimised at $\tau^* = \sqrt{2CM}$, with $w(\tau^*) = \sqrt{2C/M}$.`,sol:md`$w'(\tau) = -C/\tau^2 + 1/(2M)$, which is zero at $\tau^2 = 2CM$. Since $w''(\tau) = 2C/\tau^3 > 0$, this is a minimum. Then
$$w(\tau^*) = \frac C{\sqrt{2CM}} + \frac{\sqrt{2CM}}{2M} = \sqrt{\frac C{2M}} + \sqrt{\frac C{2M}} = \sqrt{\frac{2C}M}. \;∎$$
Both terms are equal at the optimum, a hallmark of balancing two costs. The approximation needs $\tau\ll M$; Daly's higher-order estimate refines it when checkpoints are slow relative to failures. As clusters grow, $M$ shrinks, so fast (asynchronous, in-memory) checkpointing becomes essential.`}
],
lab:{title:"Lab: checkpoint intervals, goodput, queues and spike detection",pkgs:["numpy"],
prompt:md`1. \`young_daly_interval(checkpoint_cost, mtbf)\`, \`waste_fraction(interval, checkpoint_cost, mtbf)\` $= C/\tau + \tau/(2M)$, and \`cluster_mtbf(component_mtbf, n)\`.
2. \`simulate_goodput(interval, checkpoint_cost, mtbf, restart_cost, total_work, rng)\`: failures arrive with exponential gaps (\`rng.exponential(mtbf)\`); work proceeds in segments of \`interval\` followed by a checkpoint; a failure before a segment and its checkpoint complete loses that segment and costs \`restart_cost\`. Return useful work divided by elapsed time.
3. \`littles_law(arrival_rate, time_in_system)\` and \`mm1_time_in_system(lam, mu)\` (infinite when unstable).
4. \`detect_spikes(losses, window=50, z=4.0)\`: indices $t\ge$ \`window\` where the loss exceeds the mean of the previous \`window\` values by more than \`z\` of their standard deviations.`,
starter:md`import numpy as np

def young_daly_interval(checkpoint_cost, mtbf):
    pass

def waste_fraction(interval, checkpoint_cost, mtbf):
    pass

def cluster_mtbf(component_mtbf, n):
    pass

def simulate_goodput(interval, checkpoint_cost, mtbf, restart_cost, total_work, rng):
    pass

def littles_law(arrival_rate, time_in_system):
    pass

def mm1_time_in_system(lam, mu):
    pass

def detect_spikes(losses, window=50, z=4.0):
    pass
`,
tests:md`import numpy as np
assert np.isclose(young_daly_interval(0.1, 5.0), 1.0)
assert np.isclose(cluster_mtbf(50000, 10000), 5.0), "50,000-hour components fail every 5 hours across 10,000 of them"
C, M = 0.05, 4.0
tau = young_daly_interval(C, M)
grid = np.linspace(0.1, 3, 300)
assert abs(grid[np.argmin(waste_fraction(grid, C, M))] - tau) < 0.02, "Young-Daly minimises the first-order waste"
assert np.isclose(waste_fraction(tau, C, M), np.sqrt(2 * C / M))
rng = np.random.default_rng(0)
g = {iv: np.mean([simulate_goodput(iv, C, M, 0.1, 200.0, np.random.default_rng(s)) for s in range(30)]) for iv in (0.1, tau, 3.0)}
assert g[tau] > g[0.1] and g[tau] > g[3.0], "checkpointing too often or too rarely both waste time"
assert 0.8 < g[tau] < 0.95
assert littles_law(100, 0.5) == 50
assert np.isclose(mm1_time_in_system(9, 10), 1.0) and np.isclose(mm1_time_in_system(5, 10), 0.2) and mm1_time_in_system(10, 10) == np.inf, "latency explodes as utilisation approaches 1"
L = 3.0 * np.exp(-np.arange(2000) / 800) + 0.02 * np.random.default_rng(1).standard_normal(2000)
spikes = [400, 1200, 1700]
for s_ in spikes: L[s_] += 0.5
f = detect_spikes(L, 50, 5.0)
assert set(spikes) <= set(f) and len(f) <= 5, "flag the injected spikes and little else"
print("all good")
`,
solution:md`import numpy as np

def young_daly_interval(checkpoint_cost, mtbf):
    return np.sqrt(2 * checkpoint_cost * mtbf)

def waste_fraction(interval, checkpoint_cost, mtbf):
    return checkpoint_cost / interval + interval / (2 * mtbf)

def cluster_mtbf(component_mtbf, n):
    return component_mtbf / n

def simulate_goodput(interval, checkpoint_cost, mtbf, restart_cost, total_work, rng):
    t, done = 0.0, 0.0
    next_fail = rng.exponential(mtbf)
    while done < total_work:
        seg = min(interval, total_work - done)
        need = seg + checkpoint_cost
        if t + need <= next_fail:
            t += need
            done += seg
        else:
            t = next_fail + restart_cost
            next_fail = t + rng.exponential(mtbf)
    return total_work / t

def littles_law(arrival_rate, time_in_system):
    return arrival_rate * time_in_system

def mm1_time_in_system(lam, mu):
    if lam >= mu:
        return np.inf
    return 1 / (mu - lam)

def detect_spikes(losses, window=50, z=4.0):
    losses = np.asarray(losses, float)
    flags = []
    for t in range(window, len(losses)):
        w = losses[t - window:t]
        if losses[t] > w.mean() + z * w.std():
            flags.append(t)
    return flags
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`What is the arithmetic intensity, in FLOP per byte, of multiplying a $256\times4096$ bf16 matrix by a $4096\times4096$ bf16 matrix (each operand and the output moved once)? (1 decimal place)`,a:227.6,tol:0.2,why:md`$2\cdot256\cdot4096^2/(2(256\cdot4096 + 4096^2 + 256\cdot4096))\approx227.6$: still below an H100's ridge of about 295.`},
{t:"num",q:md`Mixed-precision Adam with ZeRO stage 2 (parameters replicated, gradients and optimiser state sharded): how many GB per GPU for 10 billion parameters on 100 GPUs?`,a:21.4,tol:1e-6,why:md`$2N + 14N/P = 20 + 1.4$ GB.`},
{t:"num",q:md`What is the pipeline bubble fraction with 16 stages and 48 micro-batches? (4 decimal places)`,a:0.238095,tol:2e-4,why:md`$15/63$.`},
{t:"num",q:md`Each of 16 workers ring-all-reduces 4 GB. How many GB does each send?`,a:7.5,tol:1e-9,why:md`$2\times15/16\times4$.`},
{t:"num",q:md`Checkpoints take 2 minutes and the cluster's MTBF is 4 hours. What fraction of time is wasted at the optimal interval, to first order? (4 decimal places)`,a:0.129099,tol:2e-4,why:md`$\sqrt{2C/M} = \sqrt{2\times(1/30)/4}\approx0.129$.`},
{t:"mc",q:md`A 70B model does not fit on one GPU even for inference. Which parallelism splits each layer's matrices across GPUs?`,o:["Tensor parallelism","Data parallelism","Pipeline parallelism","Gradient accumulation"],a:0,why:md`Pipeline parallelism splits by layers, data parallelism replicates.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Activation checkpointing trades extra computation for memory","Tensor parallelism needs communication inside every layer","Ring all-reduce has latency that grows linearly with the number of workers","ZeRO stage 3 shards parameters, gradients and optimiser states","MFU includes the FLOPs spent on activation recomputation"],a:[0,1,2,3],why:md`MFU counts only the model's required FLOPs; hardware FLOPs utilisation (HFU) includes recomputation.`},
{t:"proof",q:md`Show that a GPipe schedule with $p$ stages and $m$ micro-batches, where each forward and backward step takes one time unit, has total time $2(m + p - 1)$ and bubble fraction $(p - 1)/(m + p - 1)$.`,sol:md`The forward pass is a diagonal wavefront: stage $s$ processes micro-batch $j$ at time $s + j$, so the last forward (stage $p - 1$, micro-batch $m - 1$) ends at time $m + p - 1$. The backward pass is the mirror image and takes another $m + p - 1$ units. Total: $2(m + p - 1)$.

Each stage does $2m$ units of work, so the busy fraction is $2m/(2(m + p - 1)) = m/(m + p - 1)$ and the idle fraction is $(p - 1)/(m + p - 1)$. ∎`}
]},
project:{hours:24,title:"Profile, parallelise and plan a training run",
brief:md`Treat a real model as a systems problem, using free notebook GPUs or a small rented multi-GPU machine.

**Requirements**

1. **Profiling.** Profile one training step of a GPT-style model (your DE 404 model or nanoGPT) with the PyTorch profiler. Identify the top kernels, classify each as compute- or memory-bound with a roofline estimate, and report MFU.
2. **Kernel work.** Write one fused kernel in Triton (for example fused bias-GELU, a fused softmax, or RMSNorm) and benchmark it against the unfused PyTorch version across sizes; explain the speedup with bytes moved.
3. **Memory.** Measure peak memory with and without activation checkpointing, mixed precision and FSDP (or ZeRO via DeepSpeed), and compare against your analytic predictions.
4. **Parallelism.** On two or more GPUs (or simulated with multiple processes on CPU if no GPUs are available), implement data-parallel training with your own all-reduce calls and gradient bucketing, then compare with PyTorch DDP.
5. **Planning.** Write a plan for a hypothetical 7B-parameter, 2-trillion-token run on a cluster you specify: parallelism layout, memory per GPU, expected MFU, time and cost estimates, checkpoint interval from the failure rate, and a risk list.

**Write-up (five pages):** profiles, the kernel benchmark, the memory table with predictions, the scaling measurements, and the run plan.`,
rubric:["Profile with correct roofline classification and MFU","Working Triton kernel with a bytes-moved explanation","Memory measurements matching predictions","Own data-parallel implementation compared with DDP","A credible, quantified run plan","Clear write-up"]}
});
