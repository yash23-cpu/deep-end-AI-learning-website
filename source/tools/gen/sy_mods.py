import sys; sys.path.insert(0,'/tmp/gen')
from common import *
LABDIR[0]='/tmp/sylab'
AX="https://arxiv.org/abs/"
SCB="https://jax-ml.github.io/scaling-book/"
mods=[]
mods.append(r'''{id:"sy1",title:"Performance from first principles: FLOPs, bytes and rooflines",
brief:md`x`,
'''+reads(
rd(180,"Austin et al., How to Scale Your Model (2025), parts on rooflines and TPUs/GPUs",SCB,True),
rd(30,"He, Making Deep Learning Go Brrrr From First Principles (2022)","https://horace.io/brrr_intro.html",True),
rd(30,"Chowdhery et al., PaLM: Scaling Language Modeling with Pathways (2022), appendix B on model FLOPs utilisation",AX+"2204.02311",True),
rd(45,"Williams, Waterman and Patterson, Roofline: An Insightful Visual Performance Model for Multicore Architectures (2009)","https://doi.org/10.1145/1498765.1498785",False),
rd(40,"Hong and Kung, I/O Complexity: The Red-Blue Pebble Game (1981)","https://doi.org/10.1145/800076.802486",False))+r'''ex:[
{t:"num",q:md`An H100 delivers about 989 TFLOP/s in dense bf16 and 3.35 TB/s of memory bandwidth. What arithmetic intensity (FLOP per byte) must a kernel reach to be compute-bound? (1 decimal place)`,a:295.2,tol:0.2,why:md`$989/3.35\approx295$. Below this ridge point, the kernel is limited by memory bandwidth.`},
{t:"num",q:md`What is the arithmetic intensity of a $4096\times4096$ by $4096\times4096$ matrix multiplication in bf16, counting each input and the output read or written once? (1 decimal place)`,a:1365.3,tol:0.2,why:md`$2n^3/(2\cdot3n^2) = n/3\approx1365$: far above the ridge, so large matmuls are compute-bound.`},
{t:"num",q:md`A 7-billion-parameter model trains at 3,000 tokens per second per H100. Using $6N$ FLOPs per token and a 989 TFLOP/s peak, what is its model FLOPs utilisation? (3 decimal places)`,a:0.127,tol:0.001,why:md`$3000\times4.2\times10^{10}/9.89\times10^{14}\approx0.127$. Well-tuned large runs reach 0.35 to 0.55.`},
{t:"mc",q:md`Why is decoding one token at a time from a large model usually memory-bound?`,o:["Each weight is read from memory to do only a couple of FLOPs per sequence in the batch, so at small batch sizes the arithmetic intensity is far below the ridge point","Because attention is quadratic","Because the GPU's arithmetic units are slower during inference","Because the KV cache is stored on the CPU"],a:0,why:md`Batching more sequences raises intensity roughly in proportion to the batch size, which is why serving systems batch aggressively.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["MFU counts only the FLOPs the model mathematically requires, not recomputation","Elementwise operations such as GELU are memory-bound on modern accelerators","Kernel fusion helps by avoiding round trips to high-bandwidth memory","Amdahl's law says that a 5% serial fraction limits speedup to 20×","A larger tile in a blocked matrix multiply increases memory traffic"],a:[0,1,2,3],why:md`Larger tiles reuse each loaded element more times, so traffic falls as 1/tile size, up to the limit of fast memory.`},
{t:"proof",q:md`In the blocked multiplication of an $m\times k$ matrix by a $k\times n$ matrix with square $t\times t$ tiles ($t$ dividing every dimension), each output tile is computed by streaming the matching $t\times k$ row panel of $A$ and $k\times t$ column panel of $B$ through fast memory. Prove that the total number of elements loaded is $2mnk/t$, and deduce that with fast memory of size $M$ (which must hold three tiles) the traffic is $\Omega(mnk/\sqrt M)$ for this scheme.`,sol:md`There are $(m/t)(n/t)$ output tiles. Each loads a $t\times k$ panel of $A$ and a $k\times t$ panel of $B$, $2tk$ elements. Total: $(mn/t^2)\cdot2tk = 2mnk/t$.

Fast memory must hold a tile of $A$, a tile of $B$ and the output accumulator, so $3t^2\le M$ and $t\le\sqrt{M/3}$. Hence the traffic is at least $2mnk/\sqrt{M/3} = 2\sqrt3\,mnk/\sqrt M$. ∎

Hong and Kung (1981) proved that *every* schedule for classical matrix multiplication needs $\Omega(mnk/\sqrt M)$ transfers, so tiling is optimal up to a constant. FlashAttention's analysis (DE 404) is an instance of the same reasoning.`}
],
'''+lab("Lab: arithmetic intensity, rooflines, MFU and tiling",r'''1. \`matmul_flops(m, n, k)\`, \`matmul_bytes(m, n, k, bytes_per=2)\` (each operand and the output moved once) and \`arithmetic_intensity(m, n, k, bytes_per=2)\`.
2. \`roofline(peak_flops, bandwidth, intensity)\`: attainable FLOP/s.
3. \`model_flops_per_token(n_params, n_layers, d_model, seq_len)\` $= 6N + 12Lds$ (training, including attention) and \`mfu(tokens_per_sec, flops_per_token, peak_flops)\`.
4. \`blocked_matmul(A, B, t)\`: multiply with $t\times t$ tiles, looping over output tiles and, inside, over the shared dimension; count every element of \`A\` and \`B\` loaded. Return \`(C, loads)\`.
5. \`amdahl(parallel_fraction, speedup)\`.''',"sy1_sol.py","sy1_test.py")+r'''},''')
mods.append(r'''{id:"sy2",title:"Memory: optimiser state, sharding and activation recomputation",
brief:md`x`,
'''+reads(
rd(45,"Rajbhandari, Rasley, Ruwase and He, ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (2020)",AX+"1910.02054",True),
rd(40,"Korthikanti et al., Reducing Activation Recomputation in Large Transformer Models (2022)",AX+"2205.05198",True),
rd(25,"Chen, Xu, Zhang and Guestrin, Training Deep Nets with Sublinear Memory Cost (2016)",AX+"1604.06174",True),
rd(40,"Zhao et al., PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel (2023)",AX+"2304.11277",False),
rd(60,"Austin et al., How to Scale Your Model, part on training memory",SCB,False))+r'''ex:[
{t:"num",q:md`Under ZeRO stage 3 with mixed-precision Adam (16 bytes per parameter), how many gigabytes per GPU does a 7.5-billion-parameter model need across 64 GPUs, before activations?`,a:1.875,tol:1e-6,why:md`$16\times7.5\times10^9/64 = 1.875\times10^9$ bytes. Without sharding it would be 120 GB per GPU.`},
{t:"num",q:md`Using Korthikanti et al.'s estimate $sbh(34 + 5as/h)$ bytes, how many gigabytes of activations does one GPT-3 layer ($h = 12288$, $a = 96$ heads) store for one 2,048-token sequence? (3 decimal places)`,a:2.869,tol:0.001,why:md`$2048\times12288\times(34 + 80) = 2.87\times10^9$ bytes. Over 96 layers that is about 275 GB per sequence, which is why recomputation is essential.`},
{t:"num",q:md`With checkpoints every $k$ layers of a 100-layer chain, peak stored activations are about $100/k + k$ layer-equivalents. What is the minimum?`,a:20,tol:0,why:md`At $k = 10 = \sqrt{100}$: $10 + 10$. Storing everything would take 101.`},
{t:"mc",q:md`What does ZeRO stage 3 (fully sharded data parallelism) cost compared with stage 2?`,o:["Parameters must be all-gathered before each layer's forward and backward pass, adding communication (about 1.5 times plain data parallelism's volume)","It requires more memory","It changes the model's results","It only works with pipeline parallelism"],a:0,why:md`Stage 3 shards parameters too, so they are gathered layer by layer just in time and discarded; prefetching overlaps this with computation.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Adam's two moment estimates are usually the largest part of training memory per parameter","Activation memory grows with batch size and sequence length, model-state memory does not","Selective recomputation of the attention scores removes most activation memory at long sequence lengths","Activation checkpointing changes the gradients slightly","ZeRO stage 1 shards only the optimiser states"],a:[0,1,2,4],why:md`Recomputation reproduces the same activations, so gradients are identical (bit-for-bit if the kernels are deterministic).`},
{t:"proof",q:md`A chain of $L$ layers is checkpointed every $k$ layers, using about $L/k + k$ units of memory. Prove that the minimum over real $k > 0$ is $2\sqrt L$, at $k = \sqrt L$, and that the extra computation is at most one additional forward pass.`,sol:md`By the AM–GM inequality, $L/k + k\ge2\sqrt{(L/k)\cdot k} = 2\sqrt L$, with equality when $L/k = k$, that is $k = \sqrt L$. (Or differentiate: $-L/k^2 + 1 = 0$.)

During the backward pass each segment is recomputed once from its checkpoint, and segments are disjoint, so the recomputation totals at most $L$ layer-forwards, one extra forward pass. Since a backward pass costs about twice a forward, training cost rises by about a third (from $1 + 2$ to $1 + 1 + 2$ forward-equivalents), in exchange for memory falling from $O(L)$ to $O(\sqrt L)$. ∎`}
],
'''+lab("Lab: ZeRO arithmetic, activation memory and gradient checkpointing",r'''1. \`zero_memory_per_gpu(n_params, n_gpus, stage, k=12)\`: bytes per GPU for stages 0–3 with 2-byte parameters, 2-byte gradients and \`k\` bytes of optimiser state per parameter.
2. \`activation_bytes_per_layer(s, b, h, a, recompute="none")\`: Korthikanti et al.'s estimate, $sbh(34 + 5as/h)$; with \`"selective"\`, $34sbh$; with \`"full"\`, only the layer input, $2sbh$.
3. \`checkpoint_memory(L, k)\` $= \lceil L/k\rceil + k$ and \`best_segment(L)\`, the smallest \`k\` minimising it.
4. \`chain_forward(x, Ws)\`: a chain of \`tanh(x @ W)\` layers, returning all activations including the input; \`chain_backward_full(x, Ws, dout)\` returning \`(weight_grads, n_stored)\`.
5. \`chain_backward_checkpointed(x, Ws, dout, k)\`: store only the input and every \`k\`-th activation in the forward pass; in the backward pass, recompute each segment from its checkpoint, last segment first, and free checkpoints as you go. Return \`(weight_grads, peak_stored)\`, where \`peak_stored\` counts checkpoints plus recomputed activations held at once.''',"sy2_sol.py","sy2_test.py")+r'''},''')
mods.append(r'''{id:"sy3",title:"Data parallelism and collective communication",
brief:md`x`,
'''+reads(
rd(40,"Li et al., PyTorch Distributed: Experiences on Accelerating Data Parallel Training (2020)",AX+"2006.15704",True),
rd(30,"Sergeev and Del Balso, Horovod: fast and easy distributed deep learning in TensorFlow (2018)",AX+"1802.05799",True),
rd(30,"Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (2017)",AX+"1706.02677",True),
rd(40,"Patarasuk and Yuan, Bandwidth Optimal All-reduce Algorithms for Clusters of Workstations (2009)","https://doi.org/10.1016/j.jpdc.2008.09.002",False),
rd(40,"Thakur, Rabenseifner and Gropp, Optimization of Collective Communication Operations in MPICH (2005)","https://doi.org/10.1177/1094342005051521",False),
rd(60,"Austin et al., How to Scale Your Model, part on sharding and collectives",SCB,False))+r'''ex:[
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
'''+lab("Lab: ring all-reduce, cost models and gradient bucketing",r'''Simulate $P$ workers as a list of arrays, passing messages around a ring (worker $r$ sends to $r + 1$ mod $P$).

1. \`reduce_scatter(arrays)\`: split each array into $P$ chunks with \`np.array_split\`; in step $s = 0, \ldots, P - 2$, worker $r$ sends its current chunk $(r - s)\bmod P$ to the next worker, which adds it to its own copy. Return \`(owned, sent)\`, where worker $r$ ends owning the fully reduced chunk $(r + 1)\bmod P$ and \`sent\` counts elements each worker sent.
2. \`all_gather(owned)\`: circulate the owned chunks for $P - 1$ steps so every worker has all of them; return \`(full_arrays, sent)\`.
3. \`ring_allreduce(arrays)\`: the two combined, returning \`(results, total_sent)\`.
4. \`allreduce_time(n_bytes, P, alpha, beta, algo="ring")\`: the $\alpha$–$\beta$ cost of a ring, $2(P - 1)\alpha + 2\frac{P - 1}{P}n\beta$, or of recursive doubling (\`"tree"\`), $\log_2P\,(\alpha + n\beta)$.
5. \`bucket_gradients(sizes, bucket_bytes)\`: walking layers from last to first, add each layer's gradient to the current bucket and close the bucket once its total reaches \`bucket_bytes\`. Return the list of buckets as lists of layer indices.''',"sy3_sol.py","sy3_test.py")+r'''},''')
mods.append(r'''{id:"sy4",title:"Model parallelism: tensor, pipeline and sequence",
brief:md`x`,
'''+reads(
rd(40,"Shoeybi et al., Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (2019)",AX+"1909.08053",True),
rd(45,"Narayanan et al., Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (2021)",AX+"2104.04473",True),
rd(30,"Huang et al., GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism (2019)",AX+"1811.06965",True),
rd(30,"Liu, Zaharia and Abbeel, Ring Attention with Blockwise Transformers for Near-Infinite Context (2023)",AX+"2310.01889",False),
rd(30,"Narayanan et al., PipeDream: Generalized Pipeline Parallelism for DNN Training (2019)",AX+"1806.03377",False),
rd(90,"Austin et al., How to Scale Your Model, parts on transformer parallelism",SCB,False))+r'''ex:[
{t:"num",q:md`What fraction of time is idle bubble in a GPipe schedule with 4 stages and 4 micro-batches? (4 decimal places)`,a:0.428571,tol:2e-4,why:md`$(p - 1)/(m + p - 1) = 3/7$. Nearly half the time is wasted.`},
{t:"num",q:md`With 8 stages and 64 micro-batches? (4 decimal places)`,a:0.098592,tol:2e-4,why:md`$7/71$. More micro-batches per batch shrink the bubble, at the cost of more activation memory (GPipe) or a more complex schedule (1F1B).`},
{t:"num",q:md`With Megatron-style tensor parallelism, how many all-reduces does one transformer layer need in the forward pass?`,a:2,tol:0,why:md`One after the attention block's row-parallel output projection and one after the MLP's row-parallel second matrix. The backward pass needs two more.`},
{t:"mc",q:md`Why is tensor parallelism usually confined to the GPUs within one server?`,o:["It communicates activations at every layer, several times per step, so it needs the very high bandwidth of intra-node links such as NVLink; across nodes it would be bandwidth-bound","It needs identical GPUs","It only works for attention","It cannot be combined with data parallelism"],a:0,why:md`Pipeline parallelism, which communicates only at stage boundaries, and data parallelism, which communicates once per step, tolerate slower inter-node links. This hierarchy shapes "3D parallelism".`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Splitting an MLP's first matrix by columns and the second by rows needs no communication between them","Pipeline parallelism splits the layers of the model across devices","The 1F1B schedule reduces the number of micro-batches whose activations must be stored at once","Ring attention changes the attention output slightly","Sequence or context parallelism splits the tokens of one sequence across devices"],a:[0,1,2,4],why:md`Ring attention is exact, using the online-softmax merge of DE 404 module 5.`},
{t:"proof",q:md`Let $X\in\mathbb R^{T\times d}$, $W_1 = [W_1^{(1)}\ \cdots\ W_1^{(P)}]$ split by columns, and $W_2$ split by rows into $W_2^{(1)}, \ldots, W_2^{(P)}$ conformably, and let $\sigma$ act elementwise. Prove that $\sigma(XW_1)W_2 = \sum_{i=1}^P\sigma(XW_1^{(i)})W_2^{(i)}$, and explain why splitting $W_1$ by rows instead would require communication before $\sigma$.`,sol:md`$XW_1 = [XW_1^{(1)}\ \cdots\ XW_1^{(P)}]$ (block columns), and since $\sigma$ acts elementwise, $\sigma(XW_1) = [\sigma(XW_1^{(1)})\ \cdots\ \sigma(XW_1^{(P)})]$. Multiplying a block row by a block column gives $\sum_i\sigma(XW_1^{(i)})W_2^{(i)}$. Each term is computed on one device from the full input $X$ and local weights, and only the final sum needs an all-reduce.

If $W_1$ were split by rows (with $X$ split by columns), each device would hold a partial sum $X^{(i)}W_1^{(i)}$, and $XW_1 = \sum_iX^{(i)}W_1^{(i)}$. Since $\sigma$ is nonlinear, $\sigma(\sum_i\cdot)\ne\sum_i\sigma(\cdot)$, so the partial sums would have to be all-reduced before applying $\sigma$: an extra synchronisation. ∎`}
],
'''+lab("Lab: Megatron tensor parallelism, pipeline bubbles and ring attention",r'''Simulate devices with lists of shards; all functions must reproduce the unsharded computation.

1. \`gelu(x)\` (tanh approximation), \`column_parallel(x, W, P)\` returning each shard's output, and \`row_parallel(x_shards, W, P)\` returning \`(summed_output, number_of_partial_sums)\`. Split with \`np.array_split\`.
2. \`tp_mlp(x, W1, W2, P)\`: column-parallel first layer, local GELU, row-parallel second layer.
3. \`tp_attention(x, Wq, Wk, Wv, Wo, heads, P)\`: causal multi-head attention with heads divided evenly among \`P\` ranks; each rank computes its heads and multiplies by its rows of \`Wo\`; the results are summed.
4. \`gpipe_bubble(p, m)\`, \`gpipe_schedule(p, m)\` (all forwards, then all backwards, each taking one time unit; stage $s$ runs the forward of micro-batch $j$ at time $s + j$, and backwards run in reverse stage order after the last forward), returning \`(time, stage, microbatch, "F" or "B")\` tuples, and \`schedule_bubble(ops, p)\`, the idle fraction of a schedule.
5. \`merge(a, b)\` for online-softmax states \`(m, l, o)\` over rows, and \`ring_attention(Q, K, V, P)\`: non-causal attention with the sequence split into \`P\` blocks; device $r$ keeps its query block and visits key/value blocks $r, r + 1, \ldots$ around the ring, merging partial results.''',"sy4_sol.py","sy4_test.py")+r'''},''')
mods.append(r'''{id:"sy5",title:"Scaling laws as an engineering tool",
brief:md`x`,
'''+reads(
rd(45,"Hoffmann et al., Training Compute-Optimal Large Language Models (Chinchilla, 2022)",AX+"2203.15556",True),
rd(30,"Besiroglu, Erdil, Barnett and You, Chinchilla Scaling: A replication attempt (2024)",AX+"2404.10102",True),
rd(30,"Sardana and Frankle, Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws (2023)",AX+"2401.00448",True),
rd(45,"Yang et al., Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (muP, 2022)",AX+"2203.03466",False),
rd(30,"Wortsman et al., Small-scale proxies for large-scale Transformer training instabilities (2023)",AX+"2309.14322",False),
rd(30,"Hestness et al., Deep Learning Scaling is Predictable, Empirically (2017)",AX+"1712.00409",False))+r'''ex:[
{t:"num",q:md`In the Chinchilla loss $E + A/N^\alpha + B/D^\beta$ with $\alpha = 0.34$ and $\beta = 0.28$, compute-optimal model size grows as $C^{\beta/(\alpha+\beta)}$. What is the exponent? (4 decimal places)`,a:0.451613,tol:2e-4,why:md`$0.28/0.62\approx0.452$, close to the 0.5 that the paper's other two methods found: parameters and data should grow roughly equally with compute.`},
{t:"num",q:md`Using $C = 6ND$ and the rule of thumb of 20 tokens per parameter, what model size in billions is compute-optimal for $10^{24}$ FLOPs? (1 decimal place)`,a:91.3,tol:0.2,why:md`$N = \sqrt{C/120}\approx9.13\times10^{10}$.`},
{t:"num",q:md`With Chinchilla's published fit ($E = 1.69$, $A = 406.4$, $B = 410.7$, $\alpha = 0.34$, $\beta = 0.28$), what loss does it predict for 70 billion parameters and 1.4 trillion tokens? (3 decimal places)`,a:1.937,tol:0.002,why:md`$1.69 + 406.4/(7\times10^{10})^{0.34} + 410.7/(1.4\times10^{12})^{0.28}\approx1.937$.`},
{t:"mc",q:md`Why are many deployed models trained far past the compute-optimal number of tokens?`,o:["Compute-optimality minimises training cost for a given loss; when the model will serve many tokens, a smaller model trained longer reaches the same loss with lower total cost, because inference cost scales with model size","Because more data always lowers the floor E","Because the Chinchilla law is wrong","Because longer training is more stable"],a:0,why:md`Sardana and Frankle make this precise; Llama 3 8B saw about 15 trillion tokens, nearly 2,000 per parameter.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Fitting a pure power law to losses that approach an irreducible floor underestimates the exponent","Besiroglu et al. found that Chinchilla's parametric fit was inconsistent with its other two estimation methods","muP parameterisation lets optimal learning rates found on small models transfer to large ones","Scaling-law extrapolations over several orders of magnitude are exact","Loss spikes and instabilities can be studied on small proxy models"],a:[0,1,2,4],why:md`Extrapolation is uncertain; the replication attempt reported confidence intervals that the original fit's were too narrow to support.`},
{t:"proof",q:md`Minimise $L(N, D) = E + AN^{-\alpha} + BD^{-\beta}$ subject to $6ND = C$. Prove that the optimum is $N^* = G(C/6)^{\beta/(\alpha+\beta)}$ with $G = (\alpha A/(\beta B))^{1/(\alpha+\beta)}$.`,sol:md`Substitute $D = C/(6N)$ to get $f(N) = AN^{-\alpha} + B(C/6)^{-\beta}N^\beta$. Setting $f'(N) = 0$:
$$-\alpha AN^{-\alpha-1} + \beta B(C/6)^{-\beta}N^{\beta-1} = 0\;\Rightarrow\;N^{\alpha+\beta} = \frac{\alpha A}{\beta B}(C/6)^\beta,$$
so $N^* = (\alpha A/(\beta B))^{1/(\alpha+\beta)}(C/6)^{\beta/(\alpha+\beta)}$. Since $f''(N) > 0$ for $N > 0$ (both terms are convex in $N$ for these exponents), this is the minimum, and $D^* = C/(6N^*)$ grows as $C^{\alpha/(\alpha+\beta)}$. ∎`}
],
'''+lab("Lab: compute-optimal allocation, fitting with a floor, and inference-aware sizing",r'''1. \`chinchilla_loss(N, D, E, A, B, alpha, beta)\` and the published constants in \`CHINCHILLA\`.
2. \`compute_optimal(C, E, A, B, alpha, beta)\`: the closed-form \`(N, D)\` under $C = 6ND$.
3. \`fit_power_law(x, y)\`: fit $y = ax^{-b}$ by least squares in log–log space, returning \`(a, b)\`; and \`fit_with_floor(x, y, floors)\`: for each candidate floor $E$ with $y > E$, fit $y - E = ax^{-b}$ the same way and keep the best by squared log error. Return \`(E, a, b)\`.
4. \`tokens_for_loss(target, N, E, A, B, alpha, beta)\`: the data needed to reach \`target\` with \`N\` parameters, or \`np.inf\` if impossible.
5. \`min_cost_for_loss(target, inference_tokens, Ns, E, A, B, alpha, beta)\`: over the candidate sizes \`Ns\`, minimise training cost $6ND$ plus inference cost $2N$ per served token. Return \`(N, D, cost)\`.''',"sy5_sol.py","sy5_test.py")+r'''},''')
mods.append(r'''{id:"sy6",title:"Running at scale: failures, checkpoints, instabilities and serving",
brief:md`x`,
'''+reads(
rd(60,"Grattafiori et al., The Llama 3 Herd of Models (2024), section 3.3 on infrastructure, scaling and efficiency",AX+"2407.21783",True),
rd(40,"Zhang et al., OPT: Open Pre-trained Transformer Language Models (2022), including the training logbook",AX+"2205.01068",True),
rd(30,"Yu et al., Orca: A Distributed Serving System for Transformer-Based Generative Models (2022)","https://www.usenix.org/conference/osdi22/presentation/yu",True),
rd(15,"Young, A first order approximation to the optimum checkpoint interval (1974)","https://doi.org/10.1145/361147.361115",False),
rd(30,"Daly, A higher order estimate of the optimum checkpoint interval for restart dumps (2006)","https://doi.org/10.1016/j.future.2004.11.016",False),
rd(40,"Kwon et al., Efficient Memory Management for Large Language Model Serving with PagedAttention (2023)",AX+"2309.06180",False))+r'''ex:[
{t:"num",q:md`A checkpoint takes 6 minutes to write and the cluster fails on average every 3 hours. What checkpoint interval does Young's formula $\sqrt{2CM}$ give, in minutes? (1 decimal place)`,a:46.5,tol:0.1,why:md`$\sqrt{2\times0.1\times3}\approx0.775$ hours.`},
{t:"num",q:md`Llama 3 405B's pre-training saw 466 job interruptions in 54 days. What was the mean time between interruptions, in hours? (2 decimal places)`,a:2.78,tol:0.01,why:md`$54\times24/466\approx2.78$. About 78% were attributed to hardware, mostly GPUs and their memory.`},
{t:"num",q:md`A server processes requests at 10 per second (exponential service times) and they arrive at 9.5 per second (Poisson). What is the mean time in the system, in seconds, for an M/M/1 queue?`,a:2,tol:1e-9,why:md`$1/(\mu - \lambda) = 1/0.5$. At 90% utilisation it would be 1 second; latency explodes near saturation.`},
{t:"mc",q:md`What does continuous (iteration-level) batching change in LLM serving?`,o:["Requests join and leave the batch at every decoding step instead of waiting for the whole batch to finish, so short requests do not wait for long ones and the GPU stays full","It makes every request the same length","It batches requests across different models","It removes the need for a KV cache"],a:0,why:md`Orca introduced it; with paged KV-cache memory (vLLM), it raised throughput several-fold.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The mean time between failures of a cluster falls in proportion to its number of components","Checkpointing too often wastes time writing checkpoints; too rarely wastes time redoing lost work","Loss spikes in large runs are often handled by rewinding to an earlier checkpoint and skipping the offending data batches","Little's law relates mean concurrency, arrival rate and mean time in system for any stable queue","Bitwise-identical results across different numbers of GPUs are the default"],a:[0,1,2,3],why:md`Different parallel layouts change the order of floating-point reductions, so results usually differ in the last bits unless deterministic algorithms are enforced.`},
{t:"proof",q:md`If checkpoints cost $C$ and failures arrive at rate $1/M$, the fraction of time wasted is approximately $w(\tau) = C/\tau + \tau/(2M)$ for checkpoint interval $\tau$ (checkpoint overhead plus, on average, half an interval of lost work per failure). Prove that $w$ is minimised at $\tau^* = \sqrt{2CM}$, with $w(\tau^*) = \sqrt{2C/M}$.`,sol:md`$w'(\tau) = -C/\tau^2 + 1/(2M)$, which is zero at $\tau^2 = 2CM$. Since $w''(\tau) = 2C/\tau^3 > 0$, this is a minimum. Then
$$w(\tau^*) = \frac C{\sqrt{2CM}} + \frac{\sqrt{2CM}}{2M} = \sqrt{\frac C{2M}} + \sqrt{\frac C{2M}} = \sqrt{\frac{2C}M}. \;∎$$
Both terms are equal at the optimum, a hallmark of balancing two costs. The approximation needs $\tau\ll M$; Daly's higher-order estimate refines it when checkpoints are slow relative to failures. As clusters grow, $M$ shrinks, so fast (asynchronous, in-memory) checkpointing becomes essential.`}
],
'''+lab("Lab: checkpoint intervals, goodput, queues and spike detection",r'''1. \`young_daly_interval(checkpoint_cost, mtbf)\`, \`waste_fraction(interval, checkpoint_cost, mtbf)\` $= C/\tau + \tau/(2M)$, and \`cluster_mtbf(component_mtbf, n)\`.
2. \`simulate_goodput(interval, checkpoint_cost, mtbf, restart_cost, total_work, rng)\`: failures arrive with exponential gaps (\`rng.exponential(mtbf)\`); work proceeds in segments of \`interval\` followed by a checkpoint; a failure before a segment and its checkpoint complete loses that segment and costs \`restart_cost\`. Return useful work divided by elapsed time.
3. \`littles_law(arrival_rate, time_in_system)\` and \`mm1_time_in_system(lam, mu)\` (infinite when unstable).
4. \`detect_spikes(losses, window=50, z=4.0)\`: indices $t\ge$ \`window\` where the loss exceeds the mean of the previous \`window\` values by more than \`z\` of their standard deviations.''',"sy6_sol.py","sy6_test.py")+r'''},''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`What is the arithmetic intensity, in FLOP per byte, of multiplying a $256\times4096$ bf16 matrix by a $4096\times4096$ bf16 matrix (each operand and the output moved once)? (1 decimal place)`,a:227.6,tol:0.2,why:md`$2\cdot256\cdot4096^2/(2(256\cdot4096 + 4096^2 + 256\cdot4096))\approx227.6$: still below an H100's ridge of about 295.`},
{t:"num",q:md`Mixed-precision Adam with ZeRO stage 2 (parameters replicated, gradients and optimiser state sharded): how many GB per GPU for 10 billion parameters on 100 GPUs?`,a:21.4,tol:1e-6,why:md`$2N + 14N/P = 20 + 1.4$ GB.`},
{t:"num",q:md`What is the pipeline bubble fraction with 16 stages and 48 micro-batches? (4 decimal places)`,a:0.238095,tol:2e-4,why:md`$15/63$.`},
{t:"num",q:md`Each of 16 workers ring-all-reduces 4 GB. How many GB does each send?`,a:7.5,tol:1e-9,why:md`$2\times15/16\times4$.`},
{t:"num",q:md`Checkpoints take 2 minutes and the cluster's MTBF is 4 hours. What fraction of time is wasted at the optimal interval, to first order? (4 decimal places)`,a:0.129099,tol:2e-4,why:md`$\sqrt{2C/M} = \sqrt{2\times(1/30)/4}\approx0.129$.`},
{t:"mc",q:md`A 70B model does not fit on one GPU even for inference. Which parallelism splits each layer's matrices across GPUs?`,o:["Tensor parallelism","Data parallelism","Pipeline parallelism","Gradient accumulation"],a:0,why:md`Pipeline parallelism splits by layers, data parallelism replicates.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Activation checkpointing trades extra computation for memory","Tensor parallelism needs communication inside every layer","Ring all-reduce has latency that grows linearly with the number of workers","ZeRO stage 3 shards parameters, gradients and optimiser states","MFU includes the FLOPs spent on activation recomputation"],a:[0,1,2,3],why:md`MFU counts only the model's required FLOPs; hardware FLOPs utilisation (HFU) includes recomputation.`},
{t:"proof",q:md`Show that a GPipe schedule with $p$ stages and $m$ micro-batches, where each forward and backward step takes one time unit, has total time $2(m + p - 1)$ and bubble fraction $(p - 1)/(m + p - 1)$.`,sol:md`The forward pass is a diagonal wavefront: stage $s$ processes micro-batch $j$ at time $s + j$, so the last forward (stage $p - 1$, micro-batch $m - 1$) ends at time $m + p - 1$. The backward pass is the mirror image and takes another $m + p - 1$ units. Total: $2(m + p - 1)$.

Each stage does $2m$ units of work, so the busy fraction is $2m/(2(m + p - 1)) = m/(m + p - 1)$ and the idle fraction is $(p - 1)/(m + p - 1)$. ∎`}
]},'''
project=r'''project:{hours:24,title:"Profile, parallelise and plan a training run",
brief:md`Treat a real model as a systems problem, using free notebook GPUs or a small rented multi-GPU machine.

**Requirements**

1. **Profiling.** Profile one training step of a GPT-style model (your DE 404 model or nanoGPT) with the PyTorch profiler. Identify the top kernels, classify each as compute- or memory-bound with a roofline estimate, and report MFU.
2. **Kernel work.** Write one fused kernel in Triton (for example fused bias-GELU, a fused softmax, or RMSNorm) and benchmark it against the unfused PyTorch version across sizes; explain the speedup with bytes moved.
3. **Memory.** Measure peak memory with and without activation checkpointing, mixed precision and FSDP (or ZeRO via DeepSpeed), and compare against your analytic predictions.
4. **Parallelism.** On two or more GPUs (or simulated with multiple processes on CPU if no GPUs are available), implement data-parallel training with your own all-reduce calls and gradient bucketing, then compare with PyTorch DDP.
5. **Planning.** Write a plan for a hypothetical 7B-parameter, 2-trillion-token run on a cluster you specify: parallelism layout, memory per GPU, expected MFU, time and cost estimates, checkpoint interval from the failure rate, and a risk list.

**Write-up (five pages):** profiles, the kernel benchmark, the memory table with predictions, the scaling measurements, and the run plan.`,
rubric:["Profile with correct roofline classification and MFU","Working Triton kernel with a bytes-moved explanation","Memory measurements matching predictions","Own data-parallel implementation compared with DDP","A credible, quantified run plan","Clear write-up"]}
});'''
head=r'''DE.course({
id:"sys",code:"DE 503",zone:5,order:3,title:"Machine Learning Systems and Scaling",
tagline:"Rooflines and utilisation, memory and sharding, collective communication, tensor, pipeline and sequence parallelism, scaling laws for planning, and keeping thousand-GPU runs alive.",
modeled:[["CMU 10-414/714 Deep Learning Systems","https://dlsyscourse.org/"],["Stanford CS336 Language Modeling from Scratch (systems and parallelism units)","https://stanford-cs336.github.io/spring2025/"],["MIT 6.5940 TinyML and Efficient Deep Learning Computing","https://hanlab.mit.edu/courses/2024-fall-65940"]],
texts:[["Austin et al., How to Scale Your Model (free)","https://jax-ml.github.io/scaling-book/"],["Hennessy and Patterson, Computer Architecture: A Quantitative Approach, 6th ed. (Morgan Kaufmann, 2017)","https://shop.elsevier.com/books/computer-architecture/hennessy/978-0-12-811905-1"]],
prereq:["tf"],
intro:md`Frontier models are as much feats of systems engineering as of machine learning. A training run on tens of thousands of GPUs must keep every one of them busy, fit trillions of bytes of state into memory, move gradients and activations across a network without stalling, survive a hardware failure every few hours, and spend a budget of hundreds of millions of dollars on the right model size. This course teaches the reasoning behind all of that, from first principles: count FLOPs and bytes, know where the bottleneck is, and choose the parallelism that relieves it.

It draws on CMU's Deep Learning Systems, Stanford's CS336 and the *How to Scale Your Model* book, with the original Megatron, ZeRO and GPipe papers as primary sources. It assumes DE 404.

**Format.** Six modules whose labs simulate the systems exactly on a laptop: ring all-reduce passing real messages between simulated workers, Megatron sharding checked against the unsharded computation, gradient checkpointing with identical gradients, ring attention, and failure simulations that confirm the optimal checkpoint interval.`,
modules:[
'''
assemble(head,mods,exam,project,'/home/user/deepend/content/5-3-sys.js')
