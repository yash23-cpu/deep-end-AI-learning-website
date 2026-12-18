## Superhuman and fragile

In 2013 Szegedy et al. reported something unsettling: for almost any correctly classified image, a perturbation too small for a human to notice could make a state-of-the-art network misclassify it with high confidence. These **adversarial examples** are not rare curiosities; they exist for essentially every undefended model, transfer between independently trained models, and survive printing and photographing. They are the sharpest demonstration that high accuracy on a test set does not mean the model sees the way we do. This module covers how to attack models, how to defend them, how they fail under natural shifts, and how to ask what they are looking at.

## Why adversarial examples exist: the linear view

Goodfellow et al. (2015) gave a simple explanation. For a linear score $w^\top x$, a perturbation $\delta = \varepsilon\operatorname{sign}(w)$ changes the score by $\varepsilon\|w\|_1$. Each pixel moves by only $\varepsilon$, but in $d$ dimensions the change accumulates to order $\varepsilon d$. For an image with 150,000 inputs, invisible changes produce enormous changes in the logits. Networks built from ReLUs are piecewise linear, so they inherit this weakness. The smallest $\ell_\infty$ perturbation that reaches a linear decision boundary is $|w^\top x + b|/\|w\|_1$ (the proof exercise), which shrinks as the dimension grows.

## Attacks

The **fast gradient sign method** (FGSM) takes one step of that form on the loss:
$$x' = \operatorname{clip}\big(x + \varepsilon\operatorname{sign}\nabla_x\mathcal L(x, y)\big).$$
**Projected gradient descent** (PGD; Madry et al., 2018) iterates: start at a random point in the $\ell_\infty$ ball of radius $\varepsilon$, take small signed steps up the loss, and after each step project back onto the ball and the valid pixel range. PGD is the standard first-order attack, and a defence evaluated only against FGSM has not been evaluated.

:::pitfall Gradient masking
Many proposed defences made gradients uninformative (through non-differentiable preprocessing, randomness or saturating activations) without making the model robust. Gradient-based attacks then fail, and the defence looks strong. Athalye, Carlini and Wagner (2018) broke most of the defences published at a major conference by working around the masked gradients. Evaluate with strong, adaptive attacks designed for the specific defence; a robust-accuracy number is only as good as the attack that produced it.
:::

## Defence: adversarial training

Madry et al. framed robustness as a min–max problem,
$$\min_\theta\ \mathbb E_{(x, y)}\Big[\max_{\|\delta\|_\infty\le\varepsilon}\mathcal L(\theta, x + \delta, y)\Big],$$
and approximated the inner maximisation with PGD at every training step. **Adversarial training** remains the most reliable empirical defence. Its costs: training is several times slower, clean accuracy usually drops (Tsipras et al., 2019, showed the trade-off can be inherent), and robustness is specific to the threat model, so a model robust to $\ell_\infty$ perturbations of size $8/255$ may fall to rotations or patches. **Certified** defences, such as randomised smoothing (Cohen et al., 2019), instead give provable guarantees within a radius, at a further cost in accuracy.

:::check Why does an adversarially trained model's gradient look more like the object than a standard model's?
Robust models are forced to be insensitive to small, meaningless pixel patterns, so the directions that change their output most are perceptually meaningful ones. Their input gradients look like edges and shapes, and following them can morph a dog into a cat (Tsipras et al., 2019; Santurkar et al., 2019). This is evidence that standard models rely on "non-robust features", patterns that are predictive but imperceptible (Ilyas et al., 2019).
:::

## Natural distribution shift

Worst-case perturbations are one failure mode; ordinary changes in the data are another, and they matter more in deployment. ImageNet models lose much of their accuracy on **ImageNet-C** (blur, noise, weather, compression), on **ImageNet-R** (renditions such as paintings and cartoons) and on **ImageNet-Sketch**. Geirhos et al. (2019) showed that ImageNet CNNs classify largely by **texture**, where humans use shape: an image of a cat with elephant skin is classified as an elephant. Models pre-trained at scale on diverse data, such as CLIP, are markedly more robust to such shifts, a strong argument for data diversity over architectural cleverness.

## Interpretability: what is the model looking at?

**Saliency maps** colour each pixel by its influence on the output. The simplest is the input gradient $\partial f/\partial x$, which is noisy and only local.

**Integrated gradients** (Sundararajan et al., 2017) integrates the gradient along the straight path from a **baseline** $x'$ (often a black image) to the input:
$$\text{IG}_i(x) = (x_i - x'_i)\int_0^1\frac{\partial f(x' + \alpha(x - x'))}{\partial x_i}\,d\alpha.$$
By the fundamental theorem of calculus for path integrals, the attributions satisfy **completeness**: they sum exactly to $f(x) - f(x')$. For a linear model they reduce to weight times input. **Occlusion** is more direct: slide a grey patch over the image and record how much the score drops. It is model-agnostic and easy to interpret, but costs one forward pass per patch.

:::example Sanity checks for saliency maps
Adebayo et al. (2018) proposed a simple test: randomise the network's weights, layer by layer from the top, and see whether the saliency map changes. Several popular methods, including guided backpropagation, produced nearly the same maps for a trained network and a random one: they were essentially edge detectors on the input, explaining nothing about the model. A visually convincing explanation is not necessarily a faithful one. The Hadal zone's interpretability course (DE 505) takes this lesson into the study of language models' internal mechanisms.
:::

## In the lab

You will implement FGSM and PGD, the closed-form flip distance of a linear classifier (and verify that FGSM just above it flips the prediction while just below it cannot), integrated gradients with a completeness check, and occlusion maps.
