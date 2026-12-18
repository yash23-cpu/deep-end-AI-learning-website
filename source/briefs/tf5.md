## Counting bytes, not FLOPs

A GPU has a small amount of very fast on-chip memory (**SRAM**, tens of megabytes in total across the chip, with bandwidth in the tens of TB/s) and a large amount of slower **high-bandwidth memory** (HBM, tens of gigabytes at a few TB/s). Every kernel reads its inputs from HBM, computes, and writes its outputs back. If a kernel does little arithmetic per byte, its run time is set by memory traffic, and counting its FLOPs tells you almost nothing about how long it takes.

Standard attention runs as a sequence of kernels: compute $S = QK^\top$ and write it to HBM, read it back to apply the mask and softmax and write $P$, read $P$ back to compute $PV$. Each intermediate is $T\times T$ per head. At $T = 32{,}768$ with 32 heads in fp16, one layer's $P$ alone is 64 GiB. Even when it fits, moving it dominates run time: the softmax and masking steps are pure memory traffic.

Dao et al. (2022) observed that attention is **IO-bound**, and designed an algorithm, **FlashAttention**, that is exact, never writes $S$ or $P$ to HBM, and reads $Q$, $K$ and $V$ only a few times. It is now how attention is computed in essentially every training and inference stack.

## The obstacle: softmax needs the whole row

Tiling a matrix product is routine: split it into blocks that fit in SRAM and accumulate. The softmax gets in the way, because normalising row $i$ needs $\sum_je^{s_{ij}}$ over the whole row, and the numerically stable version needs the row's maximum first. That seems to require two passes over all of $S$.

## Online softmax

Milakov and Gimelshein (2018) showed that one pass suffices. Keep a running maximum $m$ and a running sum $\ell$ relative to it. When a new score $s$ arrives:
$$m' = \max(m, s),\qquad\ell' = \ell\,e^{m - m'} + e^{s - m'}.$$
If the maximum increases, the old sum is rescaled to the new reference point. The same trick extends to the output. Keep an accumulator $o$, the softmax-weighted sum of values so far; when the maximum changes, multiply $o$ by $e^{m - m'}$ before adding the new terms. After the last key, divide by $\ell$. The proof in the exercises shows the invariants hold at every step.

Two partial results over disjoint key sets, $(m_1, \ell_1, o_1)$ and $(m_2, \ell_2, o_2)$, can be **merged** by rescaling both to $m = \max(m_1, m_2)$ and adding. The merge is associative and commutative, so key blocks can be processed in any order and in parallel, and the results combined like partial sums. This is a **monoid** (a set with an associative operation and an identity, here the empty state with $m = -\infty$), and recognising that structure is what turns a sequential computation into a parallel one, the same insight behind the parallel scan in module 6.

:::check Why does the online softmax never overflow, even with logits of 1,000?
Every exponential is of a score minus a running maximum that is at least as large, so every factor is at most 1.
:::

## FlashAttention

The forward pass loops over blocks of $B_q$ query rows, loaded into SRAM. For each, it streams blocks of $B_k$ keys and values through SRAM, computes the small score block, updates the running $m$, $\ell$ and $o$, and discards the scores. At the end it writes $O$ and the per-row statistics $m$ and $\ell$. Memory traffic falls from $\Theta(Td + T^2)$ to $\Theta(T^2d^2/M)$, where $M$ is the SRAM size, and Dao et al. prove this is optimal up to constants for a range of $M$. Extra memory is linear in $T$.

For the backward pass, FlashAttention does not store $P$. It recomputes each block of $P$ from $Q$, $K$ and the saved statistics. This means *more* FLOPs than standard attention, yet the backward pass is faster, because the recomputation happens in SRAM and saves the far more expensive HBM reads. Trading cheap arithmetic for scarce memory bandwidth is the theme of this whole course's systems material.

With a causal mask, key blocks entirely in the future of a query block are skipped, halving the work.

## Later versions

**FlashAttention-2** (Dao, 2023) reorganised the loops so the outer loop is over query blocks (parallel across GPU thread blocks), cut non-matrix-multiply FLOPs, which run at a fraction of peak on tensor cores, and reached up to about 73% of theoretical peak on A100s. **FlashAttention-3** (Shah et al., 2024) targeted the H100, overlapping data movement with computation asynchronously and using FP8, and reached about 75% of peak.

For decoding, a single query row cannot keep the GPU busy. **Flash-Decoding** (split-K) splits the KV cache into chunks, computes a partial state for each chunk in parallel, and merges them with the rule above. The lab implements this merge.

:::example A roofline estimate
An H100 does about 989 TFLOP/s in dense bf16 and reads HBM at about 3.35 TB/s. A naive softmax over a $T\times T$ fp16 matrix reads and writes $4T^2$ bytes for about $5T^2$ FLOPs, an intensity near 1 FLOP/byte, roughly 300 times below the ridge point. Its run time is set entirely by memory, so fusing it into the matrix multiply, as FlashAttention does, removes its cost almost entirely.
:::

:::pitfall Exact, but not bit-identical
FlashAttention computes the same mathematical function as standard attention, but sums in a different order, so results differ in the last bits. Floating-point addition is not associative. Tests should compare with a tolerance, and fully reproducible training needs deterministic kernels, which are slower.
:::

## Why this matters beyond attention

FlashAttention changed what was possible: context lengths of 128,000 tokens and beyond became practical partly because the quadratic memory disappeared. The general lesson is to look at a computation's data movement before its arithmetic. The same lens explains kernel fusion, why activation recomputation is often worth it, and why decoding is slow, and it is the starting point for the systems course in the Hadal zone.

## What the lab builds

You write the one-pass softmax statistics and the merge rule, then a tiled attention that matches the naive reference for every block size and with a causal mask, with a test that checks you never form a block larger than $B_q\times B_k$. Finally you implement split-K decoding by merging partial states.
