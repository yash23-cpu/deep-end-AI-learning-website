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
