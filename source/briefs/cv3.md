## A label for every pixel

**Semantic segmentation** assigns a class to every pixel: road, car, pedestrian, sky. **Instance segmentation** also separates individual objects of the same class (this car versus that car), and **panoptic segmentation** does both for every pixel. These are **dense prediction** tasks: the output has the same spatial size as the input. Depth estimation, optical flow and image restoration share the same structure.

A classification network throws spatial resolution away on purpose: strides and pooling shrink a $224\times224$ input to a $7\times7$ map, so that deep features see the whole image. Dense prediction needs both: deep, context-rich features to know *what* is there, and fine resolution to know exactly *where*.

## Fully convolutional networks

Long, Shelhamer and Darrell (2015) observed that a classification CNN with its fully connected layers replaced by $1\times1$ convolutions is **fully convolutional**: it accepts any input size and outputs a coarse map of class scores. Upsample that map back to the input resolution and train with per-pixel cross-entropy, and you have a segmentation network that can start from ImageNet-pretrained weights. To recover detail, FCN fused predictions from earlier, finer layers with the coarse ones.

## Upsampling

Three ways to increase resolution inside a network:

- **Interpolation**: nearest-neighbour or **bilinear** upsampling, a fixed linear map with no parameters, often followed by a convolution.
- **Transposed convolution** (sometimes misnamed "deconvolution"): each input pixel scatters a copy of the learned kernel, scaled by its value, into the output at stride spacing, and overlapping contributions add. It is exactly the **adjoint** (transpose) of the strided convolution with the same weights, which is also how the gradient of a convolution with respect to its input is computed.
- **Pixel shuffle**: predict $s^2$ channels per position and rearrange them into an $s\times$ larger grid.

:::pitfall Checkerboard artefacts
When the kernel size is not divisible by the stride, a transposed convolution's scattered kernels overlap unevenly: some output pixels receive more contributions than others, producing a characteristic checkerboard pattern (Odena et al., 2016). Bilinear upsampling followed by a convolution avoids it, which is why many generative models and decoders use that instead.
:::

## Encoder–decoder architectures and U-Net

**U-Net** (Ronneberger et al., 2015) pairs a contracting encoder with an expanding decoder of the same depth and adds **skip connections** that concatenate each encoder stage's features into the decoder stage of the same resolution. The decoder then combines deep semantic features with the encoder's precise spatial detail. Designed for biomedical images with very little training data, U-Net became one of the most reused architectures in deep learning. It is the backbone of most diffusion models (DE 405), where the "segmentation map" being predicted is the noise in an image.

## Dilated convolutions

Another route keeps resolution high throughout. A **dilated** (atrous) convolution spaces its kernel taps $d$ pixels apart, so a $3\times3$ kernel with dilation $d$ covers a $(2d + 1)\times(2d + 1)$ region with only 9 weights. Stacking dilations 1, 2, 4, 8 grows the receptive field exponentially without any downsampling (Yu and Koltun, 2016). DeepLab combined dilated convolutions at several rates in parallel to capture context at multiple scales.

:::check Why not just remove all the strides from a ResNet to keep full resolution?
The receptive field would stay small: without striding, each $3\times3$ layer adds only 2 pixels, so 50 layers see about 100 pixels, and compute grows with the number of positions, which in the late stages is hundreds of times more than in the strided network. Dilation restores the receptive field at the same compute as the undilated layer, though the high-resolution cost remains.
:::

## Instance segmentation and foundation models

**Mask R-CNN** (He et al., 2017) adds a small fully convolutional mask head to Faster R-CNN (module 2), predicting a $28\times28$ binary mask inside each detected box, and replaced crude region pooling with **RoIAlign**, which samples features with bilinear interpolation instead of rounding coordinates. That small change improved mask accuracy markedly, a lesson in how quantisation errors compound.

**Segment Anything** (Kirillov et al., 2023) trained a promptable segmentation model on over a billion masks, using the model itself to help annotate (a "data engine"). Given points, boxes or text, it segments almost anything, zero-shot: segmentation joined the foundation-model paradigm.

## Losses and metrics

Per-pixel cross-entropy is the default loss. When the foreground is tiny, as with a tumour in a scan, it is dominated by background pixels, so **Dice loss**, one minus a soft version of
$$\text{Dice} = \frac{2|P\cap T|}{|P| + |T|},$$
is often added: it measures overlap directly and is insensitive to the amount of background.

The standard metric is **mean IoU**: for each class, IoU computed from the dataset-wide confusion matrix as $\text{TP}/(\text{TP} + \text{FP} + \text{FN})$, averaged over classes. Dice and IoU are monotone functions of each other for a single mask (the proof exercise).

:::example Why mean IoU and not pixel accuracy
In a street scene, road and sky may cover 70% of the pixels. A model that labels everything "road" or "sky" correctly and misses every pedestrian can score high pixel accuracy, while its pedestrian IoU of zero drags mean IoU down. Averaging over classes makes rare, safety-critical classes count.
:::

## In the lab

You will implement transposed convolution and verify that it is the adjoint of convolution, bilinear upsampling with half-pixel centres, Dice loss with its gradient, the segmentation confusion matrix and mean IoU, and the dilated kernel-size formula.
