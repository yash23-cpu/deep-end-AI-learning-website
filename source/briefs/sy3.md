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
Collectives are matched by order, not by name. If one worker skips a parameter (an unused branch of the model) or registers buckets in a different order, the ring deadlocks or silently sums the wrong tensors. DDP's `find_unused_parameters` option and its strict bucket ordering exist because of this.
:::

## The large-batch problem

Data parallelism multiplies the batch size by $P$. Does a bigger batch train as well? Goyal et al. (2017) trained ResNet-50 on ImageNet in one hour with batches of 8,192 images on 256 GPUs, matching small-batch accuracy, using two rules: scale the learning rate linearly with the batch size, and warm it up gradually over the first five epochs. Layer-wise adaptive methods, LARS and then LAMB (You et al., 2017, 2019), pushed further; LAMB trained BERT in 76 minutes.

There is a limit. McCandlish et al. (2018) defined the **gradient noise scale**, roughly the ratio of the gradient's variance to its squared norm. Below the corresponding **critical batch size**, doubling the batch halves the number of steps needed; above it, extra examples per step are mostly wasted. The critical batch grows as training proceeds and loss falls, which is why large language-model runs often ramp the batch size up during training. Beyond it, more data parallelism buys throughput but not speed, and the other parallelisms of module 4 take over.

## Beyond lockstep

Synchronous all-reduce every step requires fast interconnect. Several lines of work relax it: gradient compression (1-bit SGD, PowerSGD), which shrinks messages at some cost in accuracy, and local SGD, in which workers take many independent steps between synchronisations. DiLoCo (Douillard et al., 2023) applied the latter to language models, synchronising only every few hundred steps with an outer optimiser, enabling training across poorly connected data centres. These are active research areas with real trade-offs.

## The lab

You will simulate a ring of workers as Python arrays, implement reduce-scatter and all-gather by passing chunks around the ring, and verify both the sum and the exact number of elements each worker sends. Then you will implement the α–β cost model for ring and tree all-reduce, find where each wins, and write DDP's bucketing logic.
