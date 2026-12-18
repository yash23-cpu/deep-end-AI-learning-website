## Why position must be injected

The previous module proved that self-attention, on its own, is **permutation-equivariant**: shuffle the input tokens and the outputs shuffle the same way. Word order carries meaning, so the model must be told where each token is. How that information is supplied turns out to govern something important beyond grammar: whether a model trained on 4,000-token documents can read 100,000-token ones.

## Absolute encodings

Vaswani et al. added a fixed **sinusoidal** vector to each input embedding: dimension pair $i$ at position $p$ gets $(\sin(p\omega_i), \cos(p\omega_i))$ with $\omega_i = 10000^{-2i/d}$. The frequencies form a geometric ladder, so the encoding works like a clock with many hands, the fast ones resolving nearby positions and the slow ones distinguishing distant ones. GPT-2 and BERT instead **learned** an embedding vector per position. Learned embeddings are simple and work well within the trained range, but position 4,097 simply has no vector if training stopped at 4,096.

Both are **absolute**: they label positions, and any notion of relative distance must be learned from those labels. Yet language mostly cares about relative position ("the word two to the left"), and that should not depend on where in the document the pair falls.

## RoPE: rotate queries and keys

**Rotary position embedding** (Su et al., 2021) encodes position by rotating, not adding. Split each query and key into $d/2$ pairs of coordinates and treat each pair as a point in the plane. At position $m$, rotate pair $i$ by angle $m\theta_i$, with $\theta_i = b^{-2i/d}$ and base $b = 10{,}000$ by default. Because rotations compose and $R(\alpha)^\top = R(-\alpha)$,
$$\langle R(m\theta)q, R(n\theta)k\rangle = q^\top R((n - m)\theta)k.$$
The score depends on positions *only* through their difference, exactly the relative property we wanted, while the implementation is a cheap elementwise operation on $Q$ and $K$ that leaves the attention kernel untouched. Rotations also preserve norms, so RoPE never distorts the magnitude of a query or key. Values are not rotated, because position should affect *which* tokens are attended to, not what is read from them.

Su et al. also show a mild built-in decay: an upper bound on the score shrinks as the distance between the tokens grows. It is used in Llama, Mistral, Qwen, DeepSeek, Gemma and most open models.

:::check Why does RoPE have to be applied after the query and key projections, not to the input embedding?
The relative property needs the rotation applied directly to the vectors whose dot product forms the score. A rotation applied before a learned projection would be scrambled by $W_Q$ and $W_K$, which do not commute with it.
:::

## ALiBi: a distance penalty

**ALiBi** (Press, Smith and Lewis, 2022) uses no position vectors at all. It adds $-m_h\,(i - j)$ to the attention score between query $i$ and key $j$, a penalty growing linearly with distance, with a different slope $m_h$ for each head: $2^{-8/H}, 2^{-16/H}, \ldots, 2^{-8}$. Steep-slope heads focus locally, gentle ones look far back. Its selling point was the paper's title, *Train Short, Test Long*: models trained on 1,024 tokens kept their perplexity on much longer inputs, where sinusoidal and learned encodings fell apart.

## Extending context

Training on long sequences is expensive, because attention cost grows quadratically. The standard recipe is to pre-train at a moderate length and then extend. With RoPE, naively running on longer sequences (**extrapolation**) fails: the slowest-rotating pairs reach angles they never saw during training, and attention scores can become arbitrarily large.

**Position interpolation** (Chen et al., 2023) instead divides every position by the extension factor $s$, squeezing $sL$ positions into the trained range $[0, L)$. Every angle is now one the model has seen, merely at finer spacing, and about 1,000 fine-tuning steps adapt it. The drawback is that high-frequency pairs, which resolve neighbouring tokens, are compressed too, blurring local order.

**NTK-aware scaling** addresses this by raising the base instead: $b' = b\,s^{d/(d-2)}$. This leaves the fastest pair unchanged and slows the slowest by exactly $s$, interpolating smoothly between. **YaRN** (Peng et al., 2023) refines the idea, treating each frequency band differently and adding a temperature correction to the attention logits, and it is what many open long-context models use. Llama 3.1 used a related per-frequency rescaling to reach 128,000 tokens.

:::example Wavelengths tell you what extends
With $d = 128$ and $b = 10{,}000$, the fastest pair has wavelength $2\pi\approx6$ tokens and the slowest about 54,000 tokens. A model trained on 4,096 tokens has seen the fast pairs rotate hundreds of times, so their behaviour at any position is familiar; the slow pairs have covered only a small fraction of a turn. Those slow pairs are the ones that break under extrapolation, and the ones every extension method rescales.
:::

:::pitfall Long context is not long-context ability
A model can accept 128,000 tokens without using them well. **Needle-in-a-haystack** tests (retrieve one planted fact) are now nearly saturated, but benchmarks that require combining information scattered across a long input, such as RULER, show steep drops well before the advertised limit. Evaluate on the task, not the context length.
:::

## No positional encoding at all

Kazemnejad et al. (2023) found that decoder-only transformers with **no** explicit positional encoding (NoPE) can still learn positions, because the causal mask itself breaks the symmetry: position $t$ attends over exactly $t$ tokens, so, for example, attending uniformly to everything yields an average whose behaviour depends on $t$. On some synthetic length-generalisation tasks NoPE even beat RoPE and ALiBi. Some recent models interleave NoPE layers with RoPE layers to get the best of both.

## What the lab builds

You implement RoPE with optional interpolation, verify its relative-position and norm-preserving properties numerically, build ALiBi's slope schedule and bias tensor, and confirm that NTK-aware scaling leaves the highest frequency fixed while stretching the lowest by exactly the extension factor.
