## From AlexNet to ConvNeXt

DE 401 built a convolutional network from its parts. This module follows how the parts were assembled into architectures between 2012 and 2022, because each step taught a lesson that outlived the network that introduced it. Read the papers in order; they are short, and the progression is one of the best case studies in empirical deep learning.

**AlexNet** (2012) proved that a large CNN trained on GPUs with ReLUs, dropout and data augmentation beats hand-engineered features by a wide margin: 15.3% top-5 error on ImageNet against 26.2% for the runner-up. **VGG** (2014) showed that depth matters and that stacks of $3\times3$ convolutions are a simple, uniform way to get it. **GoogLeNet/Inception** (2014) ran $1\times1$, $3\times3$ and $5\times5$ convolutions in parallel and used $1\times1$ convolutions to reduce channels first, winning ImageNet 2014 with about twelve times fewer parameters than AlexNet. **ResNet** (2015) made depth trainable with residual connections and became the default backbone for half a decade.

## Cost: parameters and multiply–adds

Two numbers characterise a layer's cost. A $k\times k$ convolution from $C_{\text{in}}$ to $C_{\text{out}}$ channels has $C_{\text{in}}C_{\text{out}}k^2$ weights, and producing an $H\times W$ output takes $C_{\text{in}}C_{\text{out}}k^2HW$ multiply–adds (MACs; one MAC is two FLOPs). Parameters are independent of image size; compute is proportional to it. Early layers, at high resolution, dominate compute; late layers, with many channels, dominate parameters.

**Bottleneck blocks** (ResNet-50 and deeper) reduce channels with a $1\times1$ convolution, apply the $3\times3$ convolution at the reduced width, and expand again with another $1\times1$. With 256 channels in and out and 64 inside, the block costs $17\cdot64^2\approx70{,}000$ weights, against 1.18 million for two plain $3\times3$ layers at width 256.

:::check Where does a ResNet-50 spend its compute, roughly: in the early high-resolution stages or the late low-resolution ones?
Each stage halves the resolution (a quarter of the positions) and doubles the channels (four times the cost per position for a $C\to C$ convolution), so per-layer compute is roughly constant across stages. ResNet's designers chose this deliberately, so that no stage is a bottleneck. Parameters, however, are concentrated in the late stages.
:::

## Efficient convolutions

**Depthwise-separable convolutions** (Xception, MobileNets) factor a full convolution into a **depthwise** convolution, one $k\times k$ filter per channel with no mixing across channels, and a **pointwise** $1\times1$ convolution that mixes channels. The cost ratio is $1/C_{\text{out}} + 1/k^2$, about $1/8$ to $1/9$ for $3\times3$ kernels (the proof exercise). MobileNetV2 added **inverted residuals**: expand with $1\times1$, filter depthwise, project back down, with the residual connection between the thin ends.

**Grouped convolutions** (ResNeXt) sit in between, splitting the channels into $g$ groups that are convolved separately, which cuts cost by $g$.

:::pitfall FLOPs are not latency
Depthwise convolutions have few FLOPs but low arithmetic intensity: they do little computation per byte of memory moved, so on GPUs they often run far below peak. A network with half the FLOPs can be slower. Measure latency on your target hardware; DE 503 makes this precise with the roofline model.
:::

## Folding batch normalisation

At inference, batch normalisation is a fixed per-channel affine map, $y = \gamma(z - \mu)/\sqrt{\sigma^2 + \epsilon} + \beta$. Since the preceding convolution is also affine, the two compose into one convolution with weights scaled by $s = \gamma/\sqrt{\sigma^2 + \epsilon}$ and bias $(b - \mu)s + \beta$. Every deployment toolchain performs this fusion, which removes the normalisation's cost entirely.

## Scaling a network: EfficientNet

How should a network grow when you have more compute: deeper, wider, or with higher-resolution inputs? Tan and Le (2019) found that scaling all three together beats scaling any one, and proposed **compound scaling**: depth $\times\alpha^\phi$, width $\times\beta^\phi$, resolution $\times\gamma^\phi$, with $\alpha\beta^2\gamma^2\approx2$ so that each unit of $\phi$ roughly doubles FLOPs (width and resolution enter squared). Starting from a small network found by architecture search, EfficientNet-B0 to B7 set accuracy-per-FLOP records in 2019.

## ConvNeXt: the CNN strikes back

After vision transformers (module 4) overtook ResNets, Liu et al. (2022) asked how much of the gain came from attention and how much from everything else that changed: training recipes, stage ratios, larger kernels, fewer activations and normalisations, layer norm instead of batch norm, inverted bottlenecks. Modernising a ResNet step by step with these changes, they reached Swin-transformer accuracy with a pure CNN. The lesson generalises: when comparing architectures, control the training recipe, or you will attribute to the architecture what belongs to the optimiser and the augmentation.

:::example Reading an architecture table
When a paper reports "ResNet-50: 76.1% top-1, 25.6M parameters, 4.1 GFLOPs", check the training recipe before comparing. Wightman et al. (2021, "ResNet strikes back") trained the same ResNet-50 to 80.4% with a modern recipe (longer training, stronger augmentation, a different loss). Many reported gains of new architectures over "ResNet-50" were really gains over a 2015 training recipe.
:::

## In the lab

You will write parameter and MAC calculators, implement depthwise, pointwise and separable convolutions and prove numerically that a separable convolution equals a full convolution with a rank-structured kernel, count bottleneck parameters, fold batch normalisation into a convolution exactly, and compute EfficientNet's compound-scaling multipliers.
