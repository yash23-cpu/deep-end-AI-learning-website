## Three things a chip can be waiting on

Every second of a training run is spent in one of three states. The accelerator is doing arithmetic, it is waiting for data to arrive from memory, or it is waiting for the host program to tell it what to do next. Horace He's essay names these **compute**, **memory bandwidth** and **overhead**, and the whole craft of performance engineering is knowing which one you are in, because the remedies are completely different. Buying a faster chip does nothing for a kernel starved of bandwidth; fusing kernels does nothing for a matmul that is already saturating the tensor cores.

The numbers that matter fit on an index card. An NVIDIA H100 (SXM) performs about 989 trillion dense bf16 floating-point operations per second, reads its 80 GB of high-bandwidth memory (HBM) at about 3.35 TB/s, and talks to the seven other GPUs in its server over NVLink at about 900 GB/s in total. Their ratio is the most important number in this course.

## Arithmetic intensity and the roofline

The **arithmetic intensity** of a computation is the number of FLOPs it performs per byte it moves between HBM and the chip. If a kernel has intensity $I$, memory can feed it at most $I\times\text{bandwidth}$ FLOP/s, so the attainable throughput is
$$\text{attainable} = \min(\text{peak FLOP/s},\; I\times\text{bandwidth}).$$
Plotted against $I$ on log–log axes this is the **roofline** (Williams, Waterman and Patterson, 2009): a sloped line, then a flat ceiling. The corner, the **ridge point**, sits at $\text{peak}/\text{bandwidth}\approx295$ FLOP/byte for an H100. Left of the ridge a kernel is memory-bound; right of it, compute-bound.

Multiplying an $m\times k$ matrix by a $k\times n$ matrix costs $2mnk$ FLOPs and moves at least $2(mk + kn + mn)$ bytes in bf16. For square $n\times n$ matrices the intensity is $n/3$, so a $4096$-square matmul at about 1,365 FLOP/byte is comfortably compute-bound. An elementwise operation such as GELU reads and writes each element once for a handful of FLOPs: intensity near 1, hundreds of times below the ridge. That is why **kernel fusion**, computing several elementwise steps while the data is still on chip, is among the cheapest large wins available, and why compilers such as XLA and `torch.compile` exist.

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
