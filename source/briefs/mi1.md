## Opening the black box

Neuroscientists have studied brains by recording single neurons since the 1950s, when Hubel and Wiesel found cells in the cat's visual cortex that fire for edges at particular orientations. Interpretability researchers have a large advantage over them: every weight and every activation of a neural network can be read exactly, copied, and changed at will. What they lack is a theory of which quantities to look at. **Mechanistic interpretability** aims to reverse-engineer trained networks into algorithms a person can understand, and its first step is to find a description of the transformer in which the pieces separate cleanly.

Olah et al.'s "Zoom In" (2020) set out the programme for vision models: networks contain **features** (directions in activation space that represent something), connected by weights into **circuits** (subgraphs that implement something), and similar features and circuits recur across models. They traced curve detectors in InceptionV1 back through the weights, neuron by neuron. Elhage et al.'s "A Mathematical Framework for Transformer Circuits" (2021) did the corresponding groundwork for transformers.

## The residual stream

The key observation is that a transformer's layers never overwrite their input. Each attention layer and each MLP reads from the **residual stream**, computes something, and *adds* its output back. The residual stream at the end is the sum of the embedding and every component's output, and the logits are a linear function of that sum. So the stream is best thought of as a shared communication channel, a bus, into which every component writes and from which every later component reads, each through its own linear projection. Components can communicate only through it.

This makes linear decompositions exact, or nearly so. **Direct logit attribution** splits a logit into the contributions of each component's output, dotted with the unembedding direction of the token; with no layer norm, those contributions sum exactly to the logit, as the lab verifies. In real models the final layer norm's scale is frozen at its observed value to make the decomposition linear again. The **logit lens** (nostalgebraist, 2020) applies the unembedding to the residual stream after each layer, showing how the prediction forms; in GPT-2 the eventual answer often became the top token several layers before the end. The **tuned lens** (Belrose et al., 2023) trains a small affine map per layer, which makes the readout reliable in models where the raw logit lens fails.

## Attention heads as two circuits

An attention head does two separable things. Its **QK circuit**, $W_QW_K^\top$, a bilinear form on the residual stream, decides *where* each position attends. Its **OV circuit**, $W_VW_O$, decides *what* information is moved from the attended position and how it is written into the destination. Both are low-rank, with rank at most the head dimension, so each head reads from and writes to small subspaces of a much larger stream.

For a one-layer attention-only transformer, the proof in this module expands the logits exactly into a **direct path** $W_EW_U$, which acts as a table of bigram statistics, plus one term per head. Each head's term is a set of **skip-trigrams**: "when the current token is A and an earlier token is B, raise the logit of C". The $V\times V$ matrix $W_EW_VW_OW_U$ can be inspected directly; if its eigenvalues are mostly positive, attending to a token raises that token's own logit, and the head is a **copying** head. Elhage et al. found many such heads.

With two layers something new appears: **composition**. A later head's query, key or value can read what an earlier head wrote (Q-, K- and V-composition), so the path expansion contains "virtual attention heads" formed by pairs. Module 6 shows the most important example, the induction head, built by K-composition with a previous-token head.

:::check The residual stream of GPT-2 small has 768 dimensions and each of its 144 heads writes to a 64-dimensional subspace. What does this suggest about how much information each head can communicate, and about crowding in the stream?
Each head's output occupies at most 64 dimensions, and 144 heads plus 12 MLP layers write into the same 768. The stream is heavily shared, so components must write into overlapping subspaces and read selectively. This crowding is one motivation for the superposition hypothesis of module 3.
:::

## MLPs

MLP layers hold about two-thirds of a transformer's parameters and are harder to decompose, because their nonlinearity breaks the linear algebra above. Geva et al. (2021) proposed a useful reading: the first matrix's rows act as **keys** that detect patterns in the input, and the second matrix's columns act as **values** written to the stream when their key matches, so an MLP behaves like a large key–value memory. Factual recall, in module 5, turns out to rely heavily on MLPs in this way.

:::pitfall The logit lens is not the model's belief
Decoding an intermediate residual stream with the final unembedding assumes the stream is already in the output basis. Early layers often are not, so the logit lens can show nonsense that tells you nothing about what those layers represent. Treat it as a cheap first look, not a measurement.
:::

## The lab

You will build an attention-only transformer from its weight matrices, check that direct logit attribution sums exactly to the logits, implement the logit lens, and compute QK and OV circuits and the copying score.
