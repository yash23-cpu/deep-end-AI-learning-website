## Learning without labels, again

ImageNet has 1.3 million labelled images; the web has billions of unlabelled ones and billions more with captions. **Self-supervised learning** invents a training signal from the data itself, and the resulting representations now beat supervised pre-training for most downstream tasks. Three families dominate: **contrastive** methods, **self-distillation** methods and **masked modelling**. A fourth, **image–text contrastive** learning, uses captions as free, noisy supervision and produced CLIP, the vision component behind much of today's multimodal AI.

## Contrastive learning

The idea: two **views** of the same image (random crops, colour changes, blur) should have similar embeddings, and views of different images dissimilar ones. **SimCLR** (Chen et al., 2020) passes a batch of $N$ images through two random augmentations, encodes all $2N$ views, projects them with a small MLP head, normalises them to the unit sphere, and minimises the **NT-Xent** loss: for each view, cross-entropy over the other $2N - 1$ views, with its partner as the correct answer and similarities divided by a temperature $\tau$.

This is the **InfoNCE** loss of van den Oord et al. (2018), and it has an information-theoretic reading (DE 204): with $N$ candidates, $I(\text{view}_1; \text{view}_2)\ge\log N - \mathcal L_{\text{InfoNCE}}$. Two consequences: the bound saturates at $\log N$, one reason large batches help, and minimising the loss maximises a lower bound on shared information between views, which is information the augmentations didn't destroy.

That last point makes augmentation the real design choice: the representation becomes invariant to whatever the augmentations change. SimCLR's ablations found random cropping plus colour distortion critical. Without colour distortion, the network can match views by their colour histograms and learns little else.

:::check A batch has 4,096 images. At initialisation, embeddings are random and the NT-Xent loss is near its chance value. What is that value, roughly?
Each view chooses among $2N - 1 = 8{,}191$ candidates, so chance is about $\ln8191\approx9.01$ nats (with $\tau = 1$; at small $\tau$, random similarities spread the logits and the initial loss can be higher).
:::

## Avoiding collapse without negatives

Without negatives, the trivial solution maps every image to the same point. **BYOL** (Grill et al., 2020) and **DINO** (Caron et al., 2021) avoid collapse without negatives using a student network trained to match a **teacher** whose weights are an exponential moving average of the student's, plus asymmetries such as a predictor head, stop-gradients, and (in DINO) centring and sharpening of the teacher's outputs. DINO's ViT features turned out to contain explicit object segmentations in their attention maps, without ever seeing a label. **DINOv2** (Oquab et al., 2023) scaled this with a curated dataset of 142 million images and produced general-purpose features that work frozen, with only a linear head, across classification, segmentation and depth estimation.

## Masked image modelling

BERT (DE 403) learns language by predicting masked words. **Masked autoencoders** (MAE; He et al., 2022) do the same for images: mask 75% of the patches at random, encode only the visible 25% with a ViT, and have a light decoder reconstruct the missing pixels. The high ratio matters because images are redundant: with few patches hidden, interpolation from neighbours suffices. Encoding only visible patches makes pre-training three or more times faster. MAE features are excellent after fine-tuning, though weaker than contrastive ones under linear probing: different objectives produce differently organised representations.

## CLIP: language as supervision

**CLIP** (Radford et al., 2021) trains an image encoder and a text encoder jointly on 400 million image–caption pairs from the web. In each batch of $N$ pairs, the $N\times N$ matrix of cosine similarities (divided by a learned temperature) should be high on the diagonal and low elsewhere; the loss is the average of the cross-entropies along rows (image to text) and columns (text to image).

The payoff is **zero-shot classification**: embed the prompts "a photo of a dog", "a photo of a cat", and so on, and classify an image by the most similar prompt. CLIP matched the original ResNet-50's ImageNet accuracy without training on a single ImageNet label, and it was far more robust to distribution shifts such as sketches and renditions. CLIP-style encoders are the eyes of most open multimodal language models and the text conditioning of many image generators (DE 405).

:::pitfall Zero-shot depends on the prompt
CLIP's accuracy moves by several points with the prompt wording: "a photo of a {label}" beats the bare label, and averaging embeddings over dozens of templates ("a blurry photo of a...", "a drawing of a...") helps further. Class names that are ambiguous ("crane": bird or machine?) need disambiguation. Report the prompts you used, or your zero-shot numbers can't be reproduced.
:::

## Evaluating representations

Three standard protocols, from cheapest to most expensive:

- **k-NN**: classify test images by majority vote of their nearest training embeddings. No training at all; it measures the geometry directly.
- **Linear probe**: freeze the encoder and train a linear classifier on its features. It measures how linearly decodable the information is.
- **Fine-tuning**: train the whole network on the downstream task. It measures how good a starting point the representation is.

These can disagree, as MAE versus DINO shows, so report more than one.

:::example Why the temperature matters
In InfoNCE, dividing similarities by $\tau$ scales the gap between the positive and the hardest negative. With $\tau = 0.07$, a negative only 0.1 below the positive in cosine similarity still has weight $e^{-0.1/0.07}\approx0.24$ relative to it; with $\tau = 1$ that weight would be 0.9. Small temperatures focus the gradient on hard negatives, at the risk of instability and of pushing apart near-duplicates that should be close. CLIP learns $\tau$, clamped so that $1/\tau\le100$.
:::

## In the lab

You will implement the symmetric CLIP loss with its gradients, the NT-Xent loss, zero-shot classification by text embeddings, cosine $k$-NN classification and a ridge linear probe.
