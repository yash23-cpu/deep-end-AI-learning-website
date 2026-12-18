## Unmixing the features

If a layer's activations are sparse combinations of many more feature directions than the layer has dimensions, then recovering those directions is a classic problem with a classic name: **dictionary learning**. Its most famous instance comes from neuroscience. Olshausen and Field (1996) asked what basis would represent natural image patches as sparsely as possible, learned one, and found localised, oriented, band-pass filters strikingly like the receptive fields of simple cells in the primary visual cortex. Sparse coding became a leading explanation of early visual processing.

Interpretability applies the same idea to network activations. A **sparse autoencoder** (SAE) encodes an activation $x\in\mathbb R^d$ into a code $z$ with many more entries than $d$, few of them nonzero, and decodes it back as a linear combination of learned dictionary directions:
$$z = \sigma\big((x - b_{\text{dec}})W_{\text{enc}} + b_{\text{enc}}\big),\qquad\hat x = zW_{\text{dec}} + b_{\text{dec}}.$$
It is trained to reconstruct $x$ while keeping $z$ sparse. If the superposition hypothesis is right and the training succeeds, each latent should correspond to one feature.

## From one layer to frontier models

Bricken et al.'s "Towards Monosemanticity" (2023) trained SAEs on the MLP activations of a one-layer transformer and found that most latents were far more interpretable than the neurons: features for DNA sequences, Arabic script, base64 strings and HTTP requests, each firing specifically and causally affecting the outputs that made sense. Larger dictionaries split features into finer ones (**feature splitting**), suggesting that the features a dictionary finds depend on its size. Cunningham et al. (2023) reported similar findings independently.

Templeton et al. (2024) scaled the method to Claude 3 Sonnet, a production model, with dictionaries of up to about 34 million latents on the middle layer's residual stream. They found features for highly abstract concepts that responded across languages and between text and images, and features related to safety, such as deception, sycophancy and dangerous code. Features could also be used as controls: clamping a feature representing the Golden Gate Bridge to a high value produced a model that brought the bridge into every answer and, asked what it was, claimed to be the bridge.

## Making SAEs work

The original SAEs used a ReLU encoder with an **L1 penalty** on $z$. The proof in this module shows the cost: L1 shrinks every active latent's value by a constant, so reconstructions are systematically too small. Gao et al. (2024) replaced the penalty with a **TopK** activation that keeps only the $k$ largest pre-activations, which sets the sparsity directly and removes shrinkage; they trained a 16-million-latent SAE on GPT-4 and found clean scaling laws for reconstruction against dictionary size and $k$. Rajamanoharan et al. (2024) proposed **JumpReLU**, a learned threshold per latent. Other practical details matter as much: normalising decoder directions, initialising the encoder as the decoder's transpose, and handling **dead latents**, which never activate and therefore never learn.

The lab gives you what real research never has: ground truth. You will plant 48 feature directions in a 16-dimensional space, generate sparse combinations, train a TopK SAE, and measure how closely its decoder directions match the planted ones.

:::check An SAE reconstructs a layer's activations with 95% of the variance explained. Why might the model still behave very differently when its activations are replaced by the reconstructions?
The remaining 5% may carry information that matters a great deal downstream, and small errors can compound through later layers. The standard check is to splice the reconstruction into the forward pass and measure how much the language-modelling loss rises.
:::

## Honest limitations

SAEs became the field's central tool, and with use came doubts. Reconstructions are imperfect, and the unexplained residual ("dark matter") can matter. Features can be absorbed into one another in ways that make a seemingly clean feature fail to fire where it should. Different random seeds and dictionary sizes find different features, raising the question of which, if any, are the model's own. And in 2025 Google DeepMind's interpretability team reported that SAE features underperformed simple linear probes on a practical task, detecting harmful intent in prompts, and shifted effort elsewhere.

The field's response has been to change what is decomposed. **Transcoders** learn a sparse replacement for an MLP layer, mapping its input to its output, and cross-layer variants can replace a whole model's MLPs. Anthropic's 2025 circuit-tracing work used such replacements to build **attribution graphs** showing how features in one layer drive features in the next on a particular prompt, which modules 5 and 6 return to.

:::pitfall Interpretations are hypotheses
A feature's label, "Golden Gate Bridge", "deception", is a human summary of its top activating examples. Check the label against examples across the whole activation range, not just the top, and test it causally. Many features turn out to mean something narrower or broader than their name.
:::

## The lab

You will implement TopK, derive the SAE's gradients by hand (the decoder bias appears twice), train with Adam and decoder normalisation, and show that the learned dictionary recovers the planted features while a random dictionary does not.
