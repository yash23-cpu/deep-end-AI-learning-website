## An image is worth 16×16 words

By 2020 the transformer (DE 404 covers it in full) had taken over language. Dosovitskiy et al. asked what would happen if you applied it to images with as few changes as possible. The **Vision Transformer** (ViT) cuts the image into non-overlapping $16\times16$ patches, flattens each, projects it linearly to a $d$-dimensional token, adds a learned **position embedding**, prepends a learnable **class token**, and runs a standard transformer encoder. The class token's final state feeds a linear classifier. A $224\times224$ image becomes 196 patch tokens.

The patch embedding is exactly a convolution with kernel size and stride equal to the patch size, so the only "vision-specific" component is this first layer and the position embeddings. Everything else is generic.

## Self-attention in one paragraph

Each token $x_i$ is projected to a query $q_i$, a key $k_i$ and a value $v_i$. Token $i$'s output is a weighted average of all values, with weights from a softmax over query–key similarities:
$$\operatorname{Attn}(Q, K, V) = \operatorname{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}}\Big)V.$$
**Multi-head** attention runs $h$ such operations in parallel on $d/h$-dimensional slices and concatenates the results, letting different heads attend to different relationships. Every patch can attend to every other from the first layer: a global receptive field, at a cost quadratic in the number of tokens.

:::check Why divide by $\sqrt{d_k}$?
If query and key entries are roughly independent with unit variance, $q\cdot k$ has variance $d_k$. Without scaling, the logits grow with dimension, the softmax saturates to nearly one-hot, and its gradients vanish. Dividing by $\sqrt{d_k}$ keeps the logits' variance near 1.
:::

## Position embeddings

Self-attention is **permutation-equivariant** (the proof exercise): shuffle the patches and the outputs shuffle identically. Without position information, a ViT would see an image as a bag of patches. ViT learns a position embedding per patch location. The alternative is a fixed **sinusoidal** embedding: for frequencies $\omega_i$, position $p$ maps to $(\sin p\omega_i, \cos p\omega_i)_i$, and because $\sin$ and $\cos$ of a sum expand into products, the inner product of two embeddings depends only on their offset. For images, MAE and others use a 2-D version: half the dimensions encode the row, half the column. Newer models use rotary embeddings (DE 404), which build the relative-position property into attention directly.

## Inductive bias versus data

ViT has far weaker built-in assumptions than a CNN: no locality, no translation equivariance beyond the patch grid. The consequence is clear in the original results. Trained on ImageNet-1k alone (1.3 million images), ViT-B underperformed comparable ResNets. Pre-trained on ImageNet-21k (14 million) it matched them, and on JFT-300M it surpassed them. Strong priors help when data are scarce; when data are abundant, learned structure wins. That is the bitter lesson of DE 401 module 7 again.

**DeiT** (Touvron et al., 2021) showed that the data hunger was partly a training-recipe problem: with strong augmentation (RandAugment, mixup, CutMix), regularisation (stochastic depth, label smoothing) and distillation from a CNN teacher through an extra token, ViTs trained on ImageNet-1k alone matched efficient CNNs.

:::pitfall Resolution changes break learned position embeddings
A ViT trained at $224\times224$ has position embeddings for a $14\times14$ grid. Fine-tuning at $384\times384$ gives a $24\times24$ grid with no embeddings for the new positions. The standard fix is to interpolate the embedding grid bilinearly in 2-D. Forgetting to do so, or interpolating in the wrong layout, silently scrambles spatial information.
:::

## What ViTs learn

Raghu et al. (2021) compared representations layer by layer. ViTs have more uniform representations across depth and, crucially, some attention heads in the *lowest* layers already attend globally, while others attend locally, a mix no CNN can produce. With enough data, ViTs learn locality where useful rather than having it imposed. Visualising the patch-embedding filters shows Gabor-like edge detectors, much like a CNN's first layer.

## Hierarchical transformers and hybrids

Plain ViT keeps one resolution throughout, which suits classification but not detection or segmentation, which need multi-scale features, and global attention becomes expensive at high resolution. **Swin Transformer** (Liu et al., 2021) computes attention within local windows, shifts the windows between layers so information crosses window boundaries, and merges patches between stages to build a CNN-like pyramid. Cost becomes linear in image size. ConvNeXt (module 1) then showed CNNs could absorb these lessons in turn: today's best systems mix both ideas, and the debate has largely dissolved into "use whatever scales well with your data and hardware".

:::example Counting ViT-B/16's parameters
Each of the 12 blocks has a fused query–key–value projection ($768\times2304$ plus bias), an output projection ($768\times768$ plus bias), an MLP ($768\times3072$ and $3072\times768$ plus biases) and two layer norms: about 7.09 million parameters. Add the patch embedding ($768\cdot16\cdot16\cdot3 + 768$), 197 position embeddings and the class token, a final layer norm and a 1,000-way head, and the total is 86,567,656. Two-thirds of each block's parameters sit in the MLP, a ratio that holds in language models too.
:::

## In the lab

You will implement patchify and its inverse, 1-D and 2-D sinusoidal position embeddings (checking that inner products depend only on offsets), scaled dot-product and multi-head self-attention (checking permutation equivariance), and an exact ViT parameter counter that must reproduce ViT-B/16's 86,567,656.
