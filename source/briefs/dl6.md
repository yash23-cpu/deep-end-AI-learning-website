## Why fully connected layers fail on images

A $224\times224$ colour image has 150,528 numbers. A fully connected layer to just 1,000 hidden units would need 150 million weights, and it would have to learn separately that an edge in the top-left corner means the same thing as an edge in the bottom-right. Images have structure that such a layer ignores:

- **Locality**: nearby pixels are strongly related, distant ones much less so.
- **Translation equivariance**: a cat is a cat wherever it appears, so the same feature detector should be applied everywhere.

A **convolutional layer** builds both in. Each output unit looks only at a small window of the input, the **kernel** (typically $3\times3$), and the same kernel weights are used at every position. The layer is still linear: its matrix is sparse (locality) with heavily repeated entries (weight sharing). Parameters drop from millions to $C_{\text{in}}C_{\text{out}}k^2$, independent of image size.

## The operation

For input $x$ with $C$ channels and a filter bank $w$ of shape $F\times C\times k\times k$,
$$y[f, i, j] = b_f + \sum_{c=0}^{C-1}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1}w[f, c, u, v]\;x[c, si + u - p, sj + v - p],$$
with stride $s$ and zero padding $p$. (Strictly this is cross-correlation; deep learning calls it convolution, and since the kernels are learned, the flip doesn't matter.) The output size along each axis is
$$\Big\lfloor\frac{n + 2p - k}s\Big\rfloor + 1.$$
"Same" padding $p = (k - 1)/2$ with stride 1 preserves the size; stride 2 halves it.

:::check A $3\times3$ convolution with stride 2 and padding 1 meets a $32\times32$ input. What size is the output, and how many parameters does it have if it maps 64 channels to 128?
$\lfloor(32 + 2 - 3)/2\rfloor + 1 = 16$, so $16\times16$. Parameters: $64\cdot128\cdot9 + 128 = 73{,}856$, the same whatever the image size.
:::

## im2col: convolution as matrix multiplication

Looping over output positions in Python is hopelessly slow. The standard trick, **im2col**, copies every input patch into a row of a matrix of shape $(N\cdot H_o\cdot W_o)\times(C\cdot k^2)$. The convolution then becomes a single matrix multiplication with the $F\times(Ck^2)$ reshaped filters, which BLAS libraries and GPUs execute at near-peak speed. The cost is memory: each input value is copied up to $k^2$ times. Production libraries also use FFT-based and Winograd algorithms, and cuDNN picks among them per layer.

The backward pass mirrors the forward. The filter gradient is $G^\top\cdot\text{cols}$, a single matrix product with the upstream gradient $G$; the input gradient multiplies $G$ by the filters to get patch gradients, then scatters each one back to the input positions it came from, **adding** where patches overlap (**col2im**). The input gradient is itself a convolution, with the kernel flipped: the "transposed convolution" that generative models use to upsample.

## Pooling and receptive fields

**Max pooling** takes the maximum over each $k\times k$ window, typically $2\times2$ with stride 2. It halves the resolution, keeps the strongest response, and makes the output slightly invariant to small shifts. Its gradient goes only to the position that achieved the maximum. Many modern networks replace pooling with strided convolutions and end with **global average pooling** over the whole map.

The **receptive field** of a unit is the region of the input that can affect it. Each $k\times k$ layer adds $(k - 1)\times$ the current **jump** (the product of all earlier strides). Two stacked $3\times3$ layers see $5\times5$ with $18C^2$ weights instead of $25C^2$, and three see $7\times7$; VGG (Simonyan and Zisserman, 2015) built entire networks from $3\times3$ layers on this principle. Strides and pooling grow the receptive field geometrically, so deep layers see the whole image.

:::pitfall Theoretical versus effective receptive field
The receptive field computed from kernel sizes is an upper bound. Luo et al. (2016) showed that the influence within it is roughly Gaussian and concentrated near the centre, so the **effective** receptive field is much smaller than the theoretical one. If your task needs global context, check that the network actually uses it.
:::

## Equivariance and invariance

Convolution commutes with translation (the proof exercise): shift the input and the feature maps shift the same way. That is **equivariance**. Pooling and global averaging then build **invariance**: the final prediction ignores where the object was. With strides, equivariance holds only for shifts by multiples of the stride, and small shifts can change a CNN's output surprisingly (Azulay and Weiss, 2019; Zhang, 2019). Other symmetries, such as rotation, are not built in at all; group-equivariant CNNs (Cohen and Welling, 2016) extend the idea to them.

:::example A short history in four networks
**LeNet-5** (LeCun et al., 1998) read cheques with two convolutional layers. **AlexNet** (Krizhevsky, Sutskever and Hinton, 2012) won ImageNet by a wide margin with five convolutional layers, ReLUs, dropout and two GPUs, and started the deep learning era. **VGG** (2014) went to 19 layers of $3\times3$ convolutions. **ResNet** (2015) went to 152 layers with residual connections and surpassed reported human-level top-5 error on ImageNet classification. DE 402 continues the story through vision transformers, which drop convolution's built-in assumptions and learn them from data instead.
:::

## In the lab

You will implement im2col, convolution as one matrix product, its full backward pass by col2im (checked against finite differences), max pooling with correct tie-breaking, and receptive-field arithmetic. The tests compare your convolution with a direct quadruple loop for several strides and paddings, and confirm translation equivariance.
