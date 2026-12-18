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
