DE.course({
id:"cv",code:"DE 402",zone:4,order:2,title:"Computer Vision",
tagline:"Modern convolutional networks, detection and segmentation, vision transformers, self-supervised and multimodal representation learning, and the robustness and interpretability of vision models.",
modeled:[["Stanford CS231n Deep Learning for Computer Vision","https://cs231n.stanford.edu/"],["Michigan EECS 498/598 Deep Learning for Computer Vision","https://web.eecs.umich.edu/~justincj/teaching/eecs498/"]],
texts:[["Torralba, Isola and Freeman, Foundations of Computer Vision (MIT Press, free online)","https://visionbook.mit.edu/"],["Szeliski, Computer Vision: Algorithms and Applications, 2nd ed. (free PDF)","https://szeliski.org/Book/"],["Prince, Understanding Deep Learning (free PDF)","https://udlbook.github.io/udlbook/"]],
prereq:["dl"],
intro:md`Vision was where deep learning first proved itself, in 2012, and it remains a proving ground for new ideas: residual connections, normalisation, attention for images, contrastive and masked self-supervision, and the joint image–text models that let today's assistants see. This course goes from the architectures that won ImageNet to the representations behind CLIP and DINOv2.

It follows Stanford's CS231n and Michigan's EECS 498, with Torralba, Isola and Freeman's *Foundations of Computer Vision* and Szeliski as references and the original papers throughout. You need DE 401, especially convolution and backpropagation.

**Format.** Six modules, each with a lab tested against exact answers: depthwise-separable convolutions and batch-norm folding, the full detection-evaluation pipeline with the Hungarian algorithm, transposed convolution as an adjoint, multi-head attention and an exact ViT parameter count, the CLIP and SimCLR losses, and adversarial attacks and attribution.`,
modules:[
{id:"cv1",title:"Modern convolutional architectures",
brief:md`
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
`,
read:[
{min:45,t:"Simonyan and Zisserman, Very Deep Convolutional Networks for Large-Scale Image Recognition (VGG, 2015)",u:"https://arxiv.org/abs/1409.1556",req:true},
{min:45,t:"Szegedy et al., Going Deeper with Convolutions (GoogLeNet, 2015)",u:"https://arxiv.org/abs/1409.4842",req:true},
{min:45,t:"Tan and Le, EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks (2019)",u:"https://arxiv.org/abs/1905.11946",req:true},
{min:45,t:"Liu et al., A ConvNet for the 2020s (ConvNeXt, 2022)",u:"https://arxiv.org/abs/2201.03545",req:true},
{min:30,t:"Howard et al., MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications (2017)",u:"https://arxiv.org/abs/1704.04861",req:false},
{min:120,t:"Prince, Understanding Deep Learning, ch. 10–11 (convolutional networks; residual networks)",u:"https://udlbook.github.io/udlbook/",req:false}],
ex:[
{t:"num",q:md`By what factor does a depthwise-separable $3\times3$ convolution reduce multiply–adds compared with a full $3\times3$ convolution with 256 output channels? (2 decimal places)`,a:8.694340,tol:0.01,why:md`The ratio of full to separable cost is $1/(1/C_{\text{out}} + 1/k^2) = 1/(1/256 + 1/9)\approx8.69$.`},
{t:"num",q:md`How many weights does a ResNet bottleneck block with 64 internal channels (expansion 4, so 256 channels in and out) have, ignoring biases and batch normalisation?`,a:69632,tol:0,why:md`$1\times1$ from 256 to 64: $16{,}384$. $3\times3$ from 64 to 64: $36{,}864$. $1\times1$ from 64 to 256: $16{,}384$. Total $17\cdot64^2 = 69{,}632$, against $2\cdot9\cdot256^2\approx1.18$ million for two plain $3\times3$ layers at width 256.`},
{t:"num",q:md`EfficientNet scales depth by $\alpha = 1.2$, width by $\beta = 1.1$ and resolution by $\gamma = 1.15$ per unit of $\phi$. By what factor do FLOPs grow per unit of $\phi$? (2 decimal places)`,a:1.92027,tol:0.01,why:md`FLOPs scale linearly with depth and quadratically with width and resolution: $1.2\times1.1^2\times1.15^2\approx1.92$, chosen to be about 2.`},
{t:"mc",q:md`Why do Inception modules and ResNet bottlenecks put $1\times1$ convolutions before their $3\times3$ convolutions?`,o:["To reduce the number of channels cheaply before the expensive spatial convolution","To enlarge the receptive field","To replace batch normalisation","To make the network translation-invariant"],a:0,why:md`A $1\times1$ convolution is a per-pixel linear map across channels. Shrinking 256 channels to 64 first cuts the $3\times3$ layer's cost sixteenfold.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["ResNet-50 is built from bottleneck blocks","Inference-time batch normalisation can be folded into the preceding convolution","A depthwise convolution mixes information across channels","ConvNeXt showed that a modernised CNN can match hierarchical vision transformers","Global average pooling has learnable parameters"],a:[0,1,3],why:md`Depthwise convolutions act on each channel separately; the following $1\times1$ (pointwise) convolution does the mixing. Global average pooling is parameter-free, which is one reason it replaced large fully connected heads.`},
{t:"proof",q:md`A depthwise convolution with filters $d_c\in\mathbb R^{k\times k}$ followed by a pointwise convolution with weights $P\in\mathbb R^{F\times C}$ is applied to a $C$-channel input. Prove that the result equals a full convolution with kernel $W_{f, c} = P_{fc}d_c$, and that the ratio of multiply–adds (separable over full) is $\frac1F + \frac1{k^2}$.`,sol:md`The depthwise output is $u_c = x_c\star d_c$. The pointwise output is $y_f = \sum_cP_{fc}u_c = \sum_cP_{fc}(x_c\star d_c) = \sum_cx_c\star(P_{fc}d_c)$ by linearity of convolution, which is a full convolution with kernel $W_{f, c} = P_{fc}d_c$.

Per output position, the depthwise stage costs $Ck^2$ multiply–adds and the pointwise stage $CF$, against $CFk^2$ for a full convolution. The ratio is
$$\frac{Ck^2 + CF}{CFk^2} = \frac1F + \frac1{k^2}.$$
So separable convolutions represent exactly the full kernels whose $k\times k$ slices are scalar multiples of one filter per input channel: a strong low-rank restriction that costs surprisingly little accuracy. ∎`}
],
lab:{title:"Lab: depthwise-separable convolutions, bottlenecks, batch-norm folding and compound scaling",pkgs:["numpy"],
prompt:md`Arrays are \`(N, C, H, W)\`.

1. \`conv_params(cin, cout, k, groups=1, bias=True)\` and \`conv_macs(cin, cout, k, hout, wout, groups=1)\`.
2. \`depthwise_conv(x, wd)\`: \`wd\` has shape \`(C, k, k)\`, stride 1, "same" zero padding. Loop over kernel offsets, not pixels.
3. \`pointwise_conv(x, wp)\` with \`wp\` of shape \`(F, C)\`; \`separable_conv(x, wd, wp)\`; and \`separable_as_full(wd, wp)\`, the equivalent full kernel of shape \`(F, C, k, k)\`.
4. \`bottleneck_params(c, expansion=4)\`: weights in a $1\times1$, $3\times3$, $1\times1$ bottleneck block with \`c * expansion\` channels in and out.
5. \`fold_batchnorm(w, b, gamma, beta, mean, var, eps=1e-5)\`: the weights and bias of a single convolution equal to convolution followed by inference-mode batch normalisation.
6. \`efficientnet_multipliers(phi, alpha=1.2, beta=1.1, gamma=1.15)\`: return the depth, width, resolution and FLOP multipliers.`,
starter:md`import numpy as np

def conv_params(cin, cout, k, groups=1, bias=True):
    pass

def conv_macs(cin, cout, k, hout, wout, groups=1):
    pass

def depthwise_conv(x, wd):
    pass

def pointwise_conv(x, wp):
    pass

def separable_conv(x, wd, wp):
    pass

def separable_as_full(wd, wp):
    pass

def bottleneck_params(c, expansion=4):
    pass

def fold_batchnorm(w, b, gamma, beta, mean, var, eps=1e-5):
    pass

def efficientnet_multipliers(phi, alpha=1.2, beta=1.1, gamma=1.15):
    pass
`,
tests:md`import numpy as np
assert conv_params(64, 128, 3) == 73856 and conv_params(64, 128, 3, bias=False) == 73728
assert conv_params(64, 64, 3, groups=64, bias=False) == 576, "a depthwise 3x3 convolution has one 3x3 filter per channel"
assert conv_macs(64, 128, 3, 56, 56) == 64 * 9 * 128 * 56 * 56
full = conv_macs(256, 256, 3, 14, 14)
sep = conv_macs(256, 256, 3, 14, 14, groups=256) + conv_macs(256, 256, 1, 14, 14)
assert abs(full / sep - 1 / (1 / 256 + 1 / 9)) < 1e-9, "the depthwise-separable saving is 1 / (1/C_out + 1/k^2)"
def ref_conv(x, w):
    N, C, H, W = x.shape; F, _, k, _ = w.shape; p = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    o = np.zeros((N, F, H, W))
    for i in range(H):
        for j in range(W):
            o[:, :, i, j] = np.einsum("nckl,fckl->nf", xp[:, :, i:i + k, j:j + k], w)
    return o
rng = np.random.default_rng(0)
x = rng.normal(size=(2, 3, 6, 5)); wd = rng.normal(size=(3, 3, 3)); wp = rng.normal(size=(4, 3))
assert np.allclose(depthwise_conv(x, wd)[:, 1], ref_conv(x[:, 1:2], wd[1][None, None])[:, 0]), "depthwise: each channel convolved with its own filter, same padding"
assert np.allclose(separable_conv(x, wd, wp), ref_conv(x, separable_as_full(wd, wp))), "a separable convolution equals a full convolution with a rank-1 (per output-input pair) kernel"
assert bottleneck_params(64) == 17 * 64 * 64, "1x1 down, 3x3, 1x1 up, with expansion 4 and no biases"
w = rng.normal(size=(4, 3, 3, 3)); b = rng.normal(size=4)
gamma, beta, mean, var = rng.normal(size=4), rng.normal(size=4), rng.normal(size=4), rng.random(4) + 0.5
y = ref_conv(x, w) + b[None, :, None, None]
bn = gamma[None, :, None, None] * (y - mean[None, :, None, None]) / np.sqrt(var[None, :, None, None] + 1e-5) + beta[None, :, None, None]
wf, bf = fold_batchnorm(w, b, gamma, beta, mean, var)
assert np.allclose(ref_conv(x, wf) + bf[None, :, None, None], bn), "folding inference-time batch norm into the convolution must not change the output"
d, wdt, r, fl = efficientnet_multipliers(3)
assert abs(d - 1.728) < 1e-9 and abs(r - 1.15 ** 3) < 1e-12
assert abs(fl - 1.92 ** 3) < 0.05 * 1.92 ** 3 and 1.9 < (1.2 * 1.1 ** 2 * 1.15 ** 2) < 2.0, "compound scaling roughly doubles FLOPs per unit of phi"
print("all good")
`,
solution:md`import numpy as np

def conv_params(cin, cout, k, groups=1, bias=True):
    return cin // groups * k * k * cout + (cout if bias else 0)

def conv_macs(cin, cout, k, hout, wout, groups=1):
    return cin // groups * k * k * cout * hout * wout

def depthwise_conv(x, wd):
    N, C, H, W = x.shape
    k = wd.shape[-1]
    p = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    out = np.zeros((N, C, H, W))
    for u in range(k):
        for v in range(k):
            out += xp[:, :, u:u + H, v:v + W] * wd[None, :, u, v, None, None]
    return out

def pointwise_conv(x, wp):
    return np.einsum("nchw,fc->nfhw", x, wp)

def separable_conv(x, wd, wp):
    return pointwise_conv(depthwise_conv(x, wd), wp)

def separable_as_full(wd, wp):
    return wp[:, :, None, None] * wd[None, :, :, :]

def bottleneck_params(c, expansion=4):
    return expansion * c * c + 9 * c * c + c * expansion * c

def fold_batchnorm(w, b, gamma, beta, mean, var, eps=1e-5):
    s = gamma / np.sqrt(var + eps)
    return w * s[:, None, None, None], (b - mean) * s + beta

def efficientnet_multipliers(phi, alpha=1.2, beta=1.1, gamma=1.15):
    return alpha ** phi, beta ** phi, gamma ** phi, (alpha * beta ** 2 * gamma ** 2) ** phi
`}},
{id:"cv2",title:"Object detection",
brief:md`
## From "what" to "what and where"

Classification assigns one label to an image. **Object detection** must find every object of interest, draw a box around each, and label it: a variable-sized set of outputs, with many objects of different sizes, often overlapping. Detection powers autonomous driving, robotics, medical screening and the "grounding" abilities of multimodal models. It also introduces evaluation machinery that every vision practitioner needs.

## Measuring overlap: IoU

A predicted box is judged by its **intersection over union** with a ground-truth box,
$$\text{IoU}(A, B) = \frac{|A\cap B|}{|A\cup B|},$$
which is 1 for a perfect match and 0 for disjoint boxes. For axis-aligned boxes $[x_1, y_1, x_2, y_2]$ the intersection is $\max(0, \min x_2 - \max x_1)\times\max(0, \min y_2 - \max y_1)$. A detection typically counts as correct if its IoU with an unmatched ground-truth box of the same class is at least 0.5.

## Two families of detectors

**Two-stage detectors.** R-CNN (Girshick et al., 2014) classified about 2,000 region proposals from a classical algorithm with a CNN, one crop at a time. Fast R-CNN shared the convolutional computation across proposals, and **Faster R-CNN** (Ren et al., 2015) replaced the proposal algorithm with a **region proposal network**: at each feature-map position, a set of reference boxes called **anchors**, of several sizes and aspect ratios, is scored for "objectness" and refined. The best proposals are then pooled to a fixed size and classified. Mask R-CNN (module 3) adds a mask head.

**One-stage detectors.** **YOLO** (Redmon et al., 2016) and SSD predict class scores and box offsets densely, in a single pass, trading some accuracy for real-time speed. They face a severe imbalance: tens of thousands of anchors per image, almost all background. **Focal loss** (RetinaNet, Lin et al., 2017) multiplies cross-entropy by $(1 - p_t)^\gamma$, shrinking the loss of easy, confidently classified examples so the rare hard ones dominate the gradient.

Both families regress box offsets relative to anchors, in a parameterisation that makes the targets well scaled:
$$t_x = \frac{x - x_a}{w_a},\quad t_y = \frac{y - y_a}{h_a},\quad t_w = \ln\frac w{w_a},\quad t_h = \ln\frac h{h_a},$$
where $(x, y)$ is the box centre. Log-space width and height make doubling and halving symmetric.

**Feature pyramid networks** (Lin et al., 2017) handle scale by predicting from several resolutions of a top-down feature hierarchy: small objects from fine maps, large objects from coarse ones.

## Non-maximum suppression

Dense detectors fire many overlapping boxes for each object. **Non-maximum suppression** (NMS) keeps the highest-scoring box, deletes all remaining boxes that overlap it by more than a threshold (often 0.5 to 0.7), and repeats. It is simple and effective, but the threshold is a compromise: too low and adjacent objects in a crowd are merged, too high and duplicates survive.

:::check NMS with threshold 0.5 processes boxes scored 0.95, 0.9 and 0.8, where the first two overlap with IoU 0.8 and the third overlaps neither. What survives?
The 0.95 box is kept and the 0.9 box suppressed; the 0.8 box is kept. Note that NMS runs per class: a dog box doesn't suppress an overlapping person box.
:::

## Evaluation: average precision

Detection quality is a ranking problem. Sort all detections of a class by score, mark each as a true or false positive by greedy matching (each ground truth can be matched once, by the highest-scoring detection that overlaps it enough), and trace precision against recall. **Average precision** is the area under the precision–recall curve, after replacing each precision by the maximum precision at any higher recall (the "interpolated" envelope, which removes the zig-zags). **mAP** averages AP over classes. PASCAL VOC used IoU 0.5; COCO averages over IoU thresholds from 0.5 to 0.95 in steps of 0.05, rewarding precise localisation.

:::pitfall Duplicates are false positives
A second detection of an already-matched object counts as a false positive, even if its IoU is 0.9. This is why NMS matters for AP, and why detectors that skip NMS must learn to produce exactly one box per object.
:::

## DETR: detection as set prediction

Carion et al. (2020) removed anchors and NMS entirely. **DETR** feeds CNN features to a transformer whose decoder has a fixed number of learned **object queries**, say 100, each producing one box and class (possibly "no object"). Training needs a loss on *sets*: the predictions are matched one-to-one to the ground truths by the **Hungarian algorithm**, minimising a cost that combines class probability and box distance, and the loss is computed on the matched pairs. Because each object is matched to only one query, duplicates are penalised directly, and the network learns not to produce them. DETR was elegant but slow to train; Deformable DETR and DINO-DETR fixed this, and DETR-style detectors now lead the benchmarks.

:::example The Hungarian algorithm
Given an $n\times n$ cost matrix, find the permutation minimising total cost. Brute force examines $n!$ permutations; Kuhn's Hungarian method (1955), refined by Munkres, solves it in $O(n^3)$ by maintaining dual potentials $u_i$ and $v_j$ with $u_i + v_j\le C_{ij}$, and growing the matching along shortest augmenting paths in the "tight" edges. It is linear programming duality (DE 202) in combinatorial form, and you will implement it in the lab.
:::

## In the lab

You will implement vectorised IoU, greedy NMS, detection-to-ground-truth matching, all-point interpolated AP, the $O(n^3)$ Hungarian algorithm (checked against brute force) and the Faster R-CNN box encoding and decoding.
`,
read:[
{min:45,t:"Ren, He, Girshick and Sun, Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks (2015)",u:"https://arxiv.org/abs/1506.01497",req:true},
{min:45,t:"Redmon, Divvala, Girshick and Farhadi, You Only Look Once: Unified, Real-Time Object Detection (2016)",u:"https://arxiv.org/abs/1506.02640",req:true},
{min:45,t:"Carion et al., End-to-End Object Detection with Transformers (DETR, 2020)",u:"https://arxiv.org/abs/2005.12872",req:true},
{min:30,t:"Lin, Goyal, Girshick, He and Dollár, Focal Loss for Dense Object Detection (2017)",u:"https://arxiv.org/abs/1708.02002",req:false},
{min:60,t:"Torralba, Isola and Freeman, Foundations of Computer Vision, chapter on object recognition and detection",u:"https://visionbook.mit.edu/",req:false}],
ex:[
{t:"num",q:md`What is the IoU of the boxes $[0, 0, 4, 4]$ and $[2, 2, 6, 6]$ (corners $x_1, y_1, x_2, y_2$)? (4 decimal places)`,a:0.142857,tol:2e-4,why:md`The intersection is $2\times2 = 4$ and the union $16 + 16 - 4 = 28$, so $1/7$.`},
{t:"num",q:md`Detections ranked by score are true positive, false positive, true positive, and there are 2 ground-truth objects. What is the all-point interpolated average precision? (4 decimal places)`,a:0.833333,tol:2e-4,why:md`Recall reaches 0.5 at precision 1, then 1.0 at precision $2/3$. AP $= 0.5\times1 + 0.5\times2/3\approx0.8333$.`},
{t:"num",q:md`An anchor has width 20. A ground-truth box with the same centre has width 40. What is the width regression target $t_w = \ln(w/w_a)$? (4 decimal places)`,a:0.693147,tol:2e-4,why:md`$\ln2\approx0.6931$. Log-space targets make the regression symmetric for doubling and halving.`},
{t:"mc",q:md`Why does DETR match predictions to ground-truth boxes with the Hungarian algorithm?`,o:["So that each object is assigned to exactly one prediction, which makes duplicate detections costly and removes the need for non-maximum suppression","To speed up the convolutional backbone","Because anchor boxes require it","To compute the IoU faster"],a:0,why:md`A one-to-one matching turns detection into set prediction: the loss penalises duplicates directly, so the network learns not to produce them.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Non-maximum suppression is needed because dense detectors fire many overlapping boxes per object","Two-stage detectors first propose regions, then classify and refine them","COCO's headline mAP averages AP over IoU thresholds from 0.5 to 0.95","A predicted box with IoU 0.5 counts as a true positive whatever its class","Focal loss down-weights the many easy background examples"],a:[0,1,2,4],why:md`Matching is done per class. A correct box with the wrong label is a false positive for the predicted class and a miss for the true one.`},
{t:"proof",q:md`Greedy non-maximum suppression repeatedly keeps the highest-scoring remaining box and deletes every remaining box whose IoU with it exceeds $\theta$. Prove that (a) every pair of kept boxes has IoU at most $\theta$, and (b) every deleted box has IoU above $\theta$ with some kept box of score at least its own.`,sol:md`(a) Let $a$ and $b$ be kept, with $a$ kept first. When $a$ was kept, $b$ was still remaining (it was kept later). If $\text{IoU}(a, b) > \theta$, $b$ would have been deleted in that step. So $\text{IoU}(a, b)\le\theta$.

(b) A box $c$ is deleted only in the step that keeps some box $a$, and only if $\text{IoU}(a, c) > \theta$. Since $a$ was the highest-scoring remaining box and $c$ was remaining, $\text{score}(a)\ge\text{score}(c)$.

So the kept set is a maximal set of mutually non-overlapping boxes chosen in score order. The same argument shows why NMS fails in crowds: two genuinely different people whose boxes overlap by more than $\theta$ cannot both survive. ∎`}
],
lab:{title:"Lab: IoU, NMS, average precision, Hungarian matching and box encoding",pkgs:["numpy"],
prompt:md`Boxes are \`[x1, y1, x2, y2]\` with \`x1 < x2\` and \`y1 < y2\`.

1. \`box_iou(A, B)\`: the pairwise IoU matrix, vectorised.
2. \`nms(boxes, scores, thr)\`: greedy NMS returning kept indices in order of decreasing score (break ties by index). Suppress boxes with IoU strictly greater than \`thr\`.
3. \`match_detections(pred, scores, gt, thr)\`: in decreasing score order, match each prediction to the unmatched ground-truth box of highest IoU if that IoU is at least \`thr\`. Return a boolean true-positive array in the original prediction order.
4. \`average_precision(scores, is_tp, n_gt)\`: all-point interpolated AP (make precision monotone from the right, then sum over recall steps).
5. \`hungarian(C)\`: a minimum-cost perfect matching for a square cost matrix in $O(n^3)$; return \`assign\` with row \`i\` matched to column \`assign[i]\`.
6. \`encode_boxes(boxes, anchors)\` and \`decode_boxes(deltas, anchors)\`: the Faster R-CNN parameterisation $(t_x, t_y, t_w, t_h)$.`,
starter:md`import numpy as np

def box_iou(A, B):
    pass

def nms(boxes, scores, thr):
    pass

def match_detections(pred, scores, gt, thr):
    pass

def average_precision(scores, is_tp, n_gt):
    pass

def hungarian(C):
    pass

def encode_boxes(boxes, anchors):
    pass

def decode_boxes(deltas, anchors):
    pass
`,
tests:md`import numpy as np
from itertools import permutations
assert abs(box_iou([0, 0, 2, 2], [1, 1, 3, 3])[0, 0] - 1 / 7) < 1e-12, "overlap 1, union 7"
assert box_iou([0, 0, 1, 1], [2, 2, 3, 3])[0, 0] == 0
rng = np.random.default_rng(0)
P = np.c_[rng.random((5, 2)) * 10, np.zeros((5, 2))]; P[:, 2:] = P[:, :2] + 1 + rng.random((5, 2)) * 5
Q = np.c_[rng.random((3, 2)) * 10, np.zeros((3, 2))]; Q[:, 2:] = Q[:, :2] + 1 + rng.random((3, 2)) * 5
M = box_iou(P, Q)
assert M.shape == (5, 3) and np.allclose(M, box_iou(Q, P).T) and np.all((M >= 0) & (M <= 1))
boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [0.5, 0, 10.5, 10], [21, 21, 31, 31]], float)
scores = np.array([0.9, 0.8, 0.7, 0.95, 0.3])
assert nms(boxes, scores, 0.5) == [3, 2], "keep the best box in each cluster, in order of score"
assert nms(boxes, scores, 0.99) == [3, 0, 1, 2, 4]
gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
tp = match_detections(boxes, scores, gt, 0.5)
assert tp.tolist() == [False, False, True, True, False], "each ground-truth box can be matched once, by the highest-scoring detection"
assert abs(average_precision([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0], 2) - (0.5 * 1 + 0.5 * 2 / 3)) < 1e-12, "all-point interpolated AP"
assert abs(average_precision([0.9, 0.8], [1, 1], 4) - 0.5) < 1e-12, "missed ground truths cap recall"
for s in range(5):
    C = np.random.default_rng(s).random((6, 6))
    a = hungarian(C)
    best = min(sum(C[i, p[i]] for i in range(6)) for p in permutations(range(6)))
    assert sorted(a.tolist()) == list(range(6)) and abs(C[np.arange(6), a].sum() - best) < 1e-12, "Hungarian must find the minimum-cost assignment"
C = np.random.default_rng(9).random((40, 40))
a = hungarian(C)
assert sorted(a.tolist()) == list(range(40)), "a 40x40 problem should run quickly (O(n^3))"
anchors = np.array([[0, 0, 10, 20], [5, 5, 15, 9]], float); bx = np.array([[1, 2, 12, 18], [4, 6, 20, 10]], float)
d = encode_boxes(bx, anchors)
assert np.allclose(decode_boxes(d, anchors), bx), "decode must invert encode"
assert np.allclose(encode_boxes(anchors, anchors), 0)
print("all good")
`,
solution:md`import numpy as np

def box_iou(A, B):
    A = np.asarray(A, float).reshape(-1, 4); B = np.asarray(B, float).reshape(-1, 4)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda Z: (Z[:, 2] - Z[:, 0]) * (Z[:, 3] - Z[:, 1])
    return inter / (area(A)[:, None] + area(B)[None, :] - inter)

def nms(boxes, scores, thr):
    order = list(np.argsort(-np.asarray(scores), kind="stable"))
    keep = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if order:
            ious = box_iou(boxes[i], boxes[order])[0]
            order = [j for j, o in zip(order, ious) if o <= thr]
    return keep

def match_detections(pred, scores, gt, thr):
    order = np.argsort(-np.asarray(scores), kind="stable")
    used = np.zeros(len(gt), bool)
    tp = np.zeros(len(pred), bool)
    if len(gt) == 0:
        return tp
    ious = box_iou(pred, gt)
    for i in order:
        cand = np.where(~used, ious[i], -1)
        j = int(np.argmax(cand))
        if cand[j] >= thr:
            used[j] = True
            tp[i] = True
    return tp

def average_precision(scores, is_tp, n_gt):
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(is_tp, float)[order]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / (ctp + cfp)
    mrec = np.r_[0, rec, 1]
    mpre = np.r_[0, prec, 0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

def hungarian(C):
    C = np.asarray(C, float)
    n = C.shape[0]
    INF = float("inf")
    u = np.zeros(n + 1); v = np.zeros(n + 1)
    p = np.zeros(n + 1, int); way = np.zeros(n + 1, int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, INF)
        used = np.zeros(n + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF; j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assign = np.zeros(n, int)
    for j in range(1, n + 1):
        assign[p[j] - 1] = j - 1
    return assign

def encode_boxes(boxes, anchors):
    def cwh(b): return (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    x, y, w, h = cwh(np.asarray(boxes, float)); xa, ya, wa, ha = cwh(np.asarray(anchors, float))
    return np.stack([(x - xa) / wa, (y - ya) / ha, np.log(w / wa), np.log(h / ha)], axis=1)

def decode_boxes(deltas, anchors):
    a = np.asarray(anchors, float)
    xa, ya, wa, ha = (a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2, a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    x = deltas[:, 0] * wa + xa; y = deltas[:, 1] * ha + ya
    w = np.exp(deltas[:, 2]) * wa; h = np.exp(deltas[:, 3]) * ha
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)
`}},
{id:"cv3",title:"Dense prediction: segmentation and upsampling",
brief:md`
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
`,
read:[
{min:45,t:"Long, Shelhamer and Darrell, Fully Convolutional Networks for Semantic Segmentation (2015)",u:"https://arxiv.org/abs/1411.4038",req:true},
{min:30,t:"Ronneberger, Fischer and Brox, U-Net: Convolutional Networks for Biomedical Image Segmentation (2015)",u:"https://arxiv.org/abs/1505.04597",req:true},
{min:45,t:"He, Gkioxari, Dollár and Girshick, Mask R-CNN (2017)",u:"https://arxiv.org/abs/1703.06870",req:true},
{min:20,t:"Odena, Dumoulin and Olah, Deconvolution and Checkerboard Artifacts (Distill, 2016)",u:"https://distill.pub/2016/deconv-checkerboard/",req:true},
{min:45,t:"Kirillov et al., Segment Anything (2023)",u:"https://arxiv.org/abs/2304.02643",req:false},
{min:30,t:"Yu and Koltun, Multi-Scale Context Aggregation by Dilated Convolutions (2016)",u:"https://arxiv.org/abs/1511.07122",req:false}],
ex:[
{t:"num",q:md`What is the effective kernel size of a $3\times3$ convolution with dilation 4?`,a:9,tol:0,why:md`$k + (k - 1)(d - 1) = 3 + 2\cdot3 = 9$, with only 9 weights.`},
{t:"num",q:md`Three classes have IoUs 0.8, 0.6 and 0.4. What is the mean IoU?`,a:0.6,tol:1e-9,why:md`The unweighted mean over classes, so rare classes count as much as common ones.`},
{t:"num",q:md`A predicted mask has IoU 0.5 with the true mask. What is its Dice coefficient? (4 decimal places)`,a:0.666667,tol:2e-4,why:md`$\text{Dice} = 2\,\text{IoU}/(1 + \text{IoU}) = 1/1.5$.`},
{t:"mc",q:md`What do U-Net's skip connections from the encoder to the decoder provide?`,o:["Fine spatial detail lost during downsampling, so boundaries can be placed precisely","A larger receptive field","Regularisation by noise","Translation invariance"],a:0,why:md`The decoder knows *what* is present from deep, coarse features; the skips tell it *where*, at full resolution.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Transposed convolution is the adjoint of convolution","Strided transposed convolutions can produce checkerboard artefacts","Pixel accuracy is a good headline metric when most pixels are background","Dilated convolution enlarges the receptive field without reducing resolution","Instance segmentation distinguishes individual objects of the same class"],a:[0,1,3,4],why:md`Predicting "background" everywhere can score 95% pixel accuracy. Mean IoU and Dice are standard because they weight each class's overlap.`},
{t:"proof",q:md`For a predicted mask $P$ and true mask $T$ (sets of pixels), prove that $\text{Dice} = \frac{2|P\cap T|}{|P| + |T|}$ and $\text{IoU} = \frac{|P\cap T|}{|P\cup T|}$ satisfy $\text{Dice} = \frac{2\,\text{IoU}}{1 + \text{IoU}}$, so that the two rank predictions identically.`,sol:md`Let $a = |P\cap T|$ and $b = |P\cup T|$. By inclusion–exclusion, $|P| + |T| = |P\cup T| + |P\cap T| = a + b$. So
$$\text{Dice} = \frac{2a}{a + b} = \frac{2(a/b)}{1 + a/b} = \frac{2\,\text{IoU}}{1 + \text{IoU}}.$$
The map $u\mapsto2u/(1 + u)$ is strictly increasing on $[0, 1]$, so for a single mask the two metrics order predictions identically. (Averaged over many images or classes they can differ, because the map is nonlinear.) ∎`}
],
lab:{title:"Lab: transposed convolution, bilinear upsampling, Dice loss and mean IoU",pkgs:["numpy"],
prompt:md`1. \`conv_transpose2d(x, w, stride=1, pad=0)\`: \`x\` is \`(N, C, H, W)\` and \`w\` is \`(C, F, k, k)\`. Each input pixel scatters \`x * w\` into the output at stride spacing; the full output is $((H - 1)s + k)$ on each side, then \`pad\` is cropped from each border. The tests check that it is the adjoint of an ordinary convolution with the same weights.
2. \`bilinear_upsample(x, s)\`: integer scale factor \`s\`, with half-pixel centres (source coordinate $(i + 0.5)/s - 0.5$, clamped to the image), as in PyTorch's \`align_corners=False\`.
3. \`dice_loss(p, t, eps=1.0)\`: $1 - (2\sum pt + \epsilon)/(\sum p + \sum t + \epsilon)$ and its gradient with respect to \`p\`.
4. \`confusion_matrix(y, yhat, K)\` (rows are true classes), \`per_class_iou(cm)\` (NaN for classes absent from both) and \`mean_iou(cm)\`.
5. \`dilated_kernel_size(k, d)\`.`,
starter:md`import numpy as np

def conv_transpose2d(x, w, stride=1, pad=0):
    pass

def bilinear_upsample(x, s):
    pass

def dice_loss(p, t, eps=1.0):
    pass

def confusion_matrix(y, yhat, K):
    pass

def per_class_iou(cm):
    pass

def mean_iou(cm):
    pass

def dilated_kernel_size(k, d):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
def conv(x, w, s, p):
    N, C, H, W = x.shape; F, _, k, _ = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    Ho, Wo = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    o = np.zeros((N, F, Ho, Wo))
    for i in range(Ho):
        for j in range(Wo):
            o[:, :, i, j] = np.einsum("nckl,fckl->nf", xp[:, :, i * s:i * s + k, j * s:j * s + k], w)
    return o
for s, p in [(1, 0), (2, 1), (2, 0)]:
    w = rng.normal(size=(3, 2, 3, 3))
    x = rng.normal(size=(2, 2, 7, 7))
    y = conv(x, w, s, p)
    g = rng.normal(size=y.shape)
    z = conv_transpose2d(g, w, s, p)
    assert z.shape == x.shape, f"transposed conv should map back to the input shape (stride {s}, pad {p})"
    assert abs(np.sum(y * g) - np.sum(x * z)) < 1e-9, "transposed convolution is the adjoint of convolution: <conv(x), g> = <x, convT(g)>"
img = rng.normal(size=(1, 2, 4, 5))
up = bilinear_upsample(img, 2)
assert up.shape == (1, 2, 8, 10)
assert np.allclose(bilinear_upsample(np.full((1, 1, 3, 3), 7.0), 3), 7), "upsampling a constant image gives the same constant"
r = np.arange(4.0)[None, None, None, :] * np.ones((1, 1, 2, 1))
u = bilinear_upsample(r, 2)[0, 0, 0]
assert np.allclose(u, [0, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3]), "half-pixel centres, clamped at the borders"
t = (rng.random((16, 16)) < 0.2).astype(float)
assert dice_loss(t, t)[0] < 1e-12 and abs(dice_loss(1 - t, t, eps=0)[0] - 1) < 1e-12
p = rng.random((16, 16))
L, gr = dice_loss(p, t)
e = np.zeros_like(p); e[3, 4] = 1e-6
assert abs((dice_loss(p + e, t)[0] - dice_loss(p - e, t)[0]) / 2e-6 - gr[3, 4]) < 1e-8, "dice gradient"
y = np.array([[0, 0, 1], [1, 2, 2]]); yh = np.array([[0, 1, 1], [1, 2, 0]])
cm = confusion_matrix(y, yh, 3)
assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]], "rows are true classes, columns predictions"
assert np.allclose(per_class_iou(cm), [1 / 3, 2 / 3, 1 / 2]) and abs(mean_iou(cm) - 0.5) < 1e-12
cm4 = np.zeros((4, 4), int); cm4[:3, :3] = cm
assert abs(mean_iou(cm4) - 0.5) < 1e-12, "classes absent from both truth and prediction are ignored"
assert dilated_kernel_size(3, 1) == 3 and dilated_kernel_size(3, 2) == 5 and dilated_kernel_size(3, 4) == 9
print("all good")
`,
solution:md`import numpy as np

def conv_transpose2d(x, w, stride=1, pad=0):
    N, C, H, W = x.shape
    _, F, k, _ = w.shape
    Ho, Wo = (H - 1) * stride + k, (W - 1) * stride + k
    out = np.zeros((N, F, Ho, Wo))
    for i in range(k):
        for j in range(k):
            out[:, :, i:i + stride * H:stride, j:j + stride * W:stride] += np.einsum("nchw,cf->nfhw", x, w[:, :, i, j])
    return out[:, :, pad:Ho - pad, pad:Wo - pad]

def bilinear_upsample(x, s):
    N, C, H, W = x.shape
    def coords(n):
        src = (np.arange(n * s) + 0.5) / s - 0.5
        src = np.clip(src, 0, n - 1)
        i0 = np.floor(src).astype(int); i1 = np.minimum(i0 + 1, n - 1)
        return i0, i1, src - i0
    y0, y1, wy = coords(H); x0, x1, wx = coords(W)
    top = x[:, :, y0, :] * (1 - wy)[None, None, :, None] + x[:, :, y1, :] * wy[None, None, :, None]
    return top[:, :, :, x0] * (1 - wx) + top[:, :, :, x1] * wx

def dice_loss(p, t, eps=1.0):
    inter = np.sum(p * t); den = np.sum(p) + np.sum(t)
    loss = 1 - (2 * inter + eps) / (den + eps)
    grad = -(2 * t * (den + eps) - (2 * inter + eps)) / (den + eps) ** 2
    return float(loss), grad

def confusion_matrix(y, yhat, K):
    cm = np.zeros((K, K), int)
    np.add.at(cm, (np.ravel(y), np.ravel(yhat)), 1)
    return cm

def per_class_iou(cm):
    tp = np.diag(cm).astype(float)
    den = cm.sum(axis=0) + cm.sum(axis=1) - tp
    return np.where(den > 0, tp / np.where(den > 0, den, 1), np.nan)

def mean_iou(cm):
    return float(np.nanmean(per_class_iou(cm)))

def dilated_kernel_size(k, d):
    return k + (k - 1) * (d - 1)
`}},
{id:"cv4",title:"Vision transformers",
brief:md`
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
`,
read:[
{min:60,t:"Dosovitskiy et al., An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT, 2021)",u:"https://arxiv.org/abs/2010.11929",req:true},
{min:45,t:"Touvron et al., Training data-efficient image transformers and distillation through attention (DeiT, 2021)",u:"https://arxiv.org/abs/2012.12877",req:true},
{min:45,t:"Liu et al., Swin Transformer: Hierarchical Vision Transformer using Shifted Windows (2021)",u:"https://arxiv.org/abs/2103.14030",req:false},
{min:90,t:"Prince, Understanding Deep Learning, ch. 12 (transformers)",u:"https://udlbook.github.io/udlbook/",req:true},
{min:30,t:"Raghu et al., Do Vision Transformers See Like Convolutional Neural Networks? (2021)",u:"https://arxiv.org/abs/2108.08810",req:false}],
ex:[
{t:"num",q:md`How many patch tokens does a $224\times224$ image produce with $16\times16$ patches?`,a:196,tol:0,why:md`$(224/16)^2 = 14^2 = 196$, plus one class token in the original ViT.`},
{t:"num",q:md`How many entries does one head's attention matrix have for 197 tokens?`,a:38809,tol:0,why:md`$197^2 = 38{,}809$. Quadrupling the resolution in each direction multiplies the tokens by 16 and the attention cost by 256.`},
{t:"num",q:md`How many parameters, in millions, does ViT-B/16 have (12 layers, width 768, MLP width 3072, 1,000 classes)? (1 decimal place)`,a:86.567656,tol:0.1,why:md`About 7.09 million per block, times 12, plus the patch embedding, position embeddings and head: 86.6 million. The lab derives it exactly.`},
{t:"mc",q:md`Why did the original ViT underperform ResNets when trained from scratch on ImageNet-1k alone, yet outperform them after pre-training on 300 million images?`,o:["It lacks convolution's built-in locality and translation equivariance, so it must learn them from data","Transformers cannot be trained with SGD","Its patches lose colour information","Attention cannot represent local features"],a:0,why:md`Weaker inductive biases cost data efficiency but pay off at scale. DeiT later closed much of the small-data gap with strong augmentation, regularisation and distillation.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Self-attention without position information is permutation-equivariant","Global self-attention's cost grows quadratically with the number of tokens","Swin restricts attention to local windows that shift between layers","ViT's patch embedding is equivalent to a convolution with kernel size and stride equal to the patch size","Vision transformers cannot be trained to good accuracy on ImageNet-1k alone"],a:[0,1,2,3],why:md`DeiT reached about 81.8% top-1 on ImageNet-1k with its base model trained on ImageNet-1k only, with heavy augmentation and regularisation, and more with distillation.`},
{t:"proof",q:md`Prove that self-attention without positional encodings is permutation-equivariant: if $\Pi$ is a permutation matrix, then $\operatorname{SA}(\Pi X) = \Pi\operatorname{SA}(X)$, where $\operatorname{SA}(X) = \operatorname{softmax}\big(XW_Q(XW_K)^\top/\sqrt d\big)XW_V$ with softmax applied row-wise.`,sol:md`With $Q = XW_Q$, $K = XW_K$ and $V = XW_V$, permuting the rows of $X$ gives $\Pi Q$, $\Pi K$ and $\Pi V$. The score matrix becomes $\Pi QK^\top\Pi^\top/\sqrt d$: rows and columns permuted the same way. Row-wise softmax commutes with permuting rows, and permuting the entries within each row permutes the softmax outputs the same way, so
$$\operatorname{softmax}(\Pi S\Pi^\top) = \Pi\operatorname{softmax}(S)\Pi^\top.$$
Then $\operatorname{SA}(\Pi X) = \Pi\operatorname{softmax}(S)\Pi^\top\Pi V = \Pi\operatorname{softmax}(S)V = \Pi\operatorname{SA}(X)$, using $\Pi^\top\Pi = I$. The MLP and layer norm act on each token separately, so the whole transformer is permutation-equivariant. An image transformer therefore needs position embeddings to know where each patch came from. ∎`}
],
lab:{title:"Lab: patches, sinusoidal position embeddings, multi-head attention and a ViT parameter count",pkgs:["numpy"],
prompt:md`1. \`patchify(img, p)\` for a \`(C, H, W)\` image: patches in row-major order, each flattened in (row, column, channel) order; and \`unpatchify(patches, p, C, H, W)\`.
2. \`sincos_1d(pos, dim)\`: for frequencies $\omega_i = 10000^{-i/(d/2)}$, $i = 0, \ldots, d/2 - 1$, the first half of the columns is $\sin(\text{pos}\cdot\omega_i)$ and the second half $\cos(\text{pos}\cdot\omega_i)$. \`sincos_2d(h, w, dim)\`: half the dimensions encode the row and half the column, for the \`h * w\` grid positions in row-major order.
3. \`softmax(z, axis=-1)\` (stable) and \`attention(Q, K, V)\`, which must also work on stacked heads of shape \`(heads, n, d)\`.
4. \`mhsa(x, Wqkv, Wo, heads)\`: \`x @ Wqkv\` gives $Q$, $K$ and $V$ side by side; split each into \`heads\` contiguous blocks of columns, attend per head, concatenate and project with \`Wo\`.
5. \`vit_params(img, patch, dim, depth, mlp_ratio, classes, channels=3)\`: the exact parameter count of a ViT with a class token, learned position embeddings, pre-norm blocks (two layer norms, a fused QKV projection with bias, an output projection, a two-layer MLP), a final layer norm and a linear head.`,
starter:md`import numpy as np

def patchify(img, p):
    pass

def unpatchify(patches, p, C, H, W):
    pass

def sincos_1d(pos, dim):
    pass

def sincos_2d(h, w, dim):
    pass

def softmax(z, axis=-1):
    pass

def attention(Q, K, V):
    pass

def mhsa(x, Wqkv, Wo, heads):
    pass

def vit_params(img, patch, dim, depth, mlp_ratio, classes, channels=3):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
img = rng.normal(size=(3, 8, 12))
P = patchify(img, 4)
assert P.shape == (6, 48), "(H/p)(W/p) patches, each of p*p*C values"
assert np.allclose(P[4].reshape(4, 4, 3), img[:, 4:8, 4:8].transpose(1, 2, 0)), "patches are ordered row by row; each is flattened in (row, column, channel) order"
assert np.allclose(unpatchify(P, 4, 3, 8, 12), img), "unpatchify must invert patchify"
E = sincos_1d(np.arange(50), 64)
assert E.shape == (50, 64) and np.all(np.abs(E) <= 1)
G = E @ E.T
assert np.allclose(G[3, 10], G[20, 27]) and np.allclose(G[0, 5], G[30, 35]), "sinusoidal embeddings: the inner product depends only on the offset"
assert G[0, 1] > G[0, 10], "nearby positions are more similar"
E2 = sincos_2d(4, 6, 32)
assert E2.shape == (24, 32) and np.allclose(E2[7, :16], sincos_1d([1], 16)[0]) and np.allclose(E2[7, 16:], sincos_1d([1], 16)[0])
Q = rng.normal(size=(5, 8)); K = rng.normal(size=(7, 8)); V = rng.normal(size=(7, 3))
S = Q @ K.T / np.sqrt(8); A = np.exp(S) / np.exp(S).sum(1, keepdims=True)
assert np.allclose(attention(Q, K, V), A @ V), "softmax(QK^T / sqrt(d)) V"
assert np.all(np.isfinite(attention(1e3 * Q, K, V))), "use a stable softmax"
d, n = 16, 6
x = rng.normal(size=(n, d)); Wqkv = rng.normal(size=(d, 3 * d)) / 4; Wo = rng.normal(size=(d, d)) / 4
perm = rng.permutation(n)
assert np.allclose(mhsa(x[perm], Wqkv, Wo, 4), mhsa(x, Wqkv, Wo, 4)[perm]), "self-attention without positions is permutation-equivariant"
q, k, v = np.split(x @ Wqkv, 3, axis=1)
assert np.allclose(mhsa(x, Wqkv, Wo, 1), attention(q, k, v) @ Wo), "one head is plain attention"
h2 = np.concatenate([attention(q[:, :8], k[:, :8], v[:, :8]), attention(q[:, 8:], k[:, 8:], v[:, 8:])], axis=1) @ Wo
assert np.allclose(mhsa(x, Wqkv, Wo, 2), h2), "heads split the feature dimension into contiguous blocks"
assert vit_params(224, 16, 768, 12, 4, 1000) == 86567656, "ViT-B/16 has about 86.6 million parameters"
print("all good")
`,
solution:md`import numpy as np

def patchify(img, p):
    C, H, W = img.shape
    x = img.reshape(C, H // p, p, W // p, p).transpose(1, 3, 2, 4, 0)
    return x.reshape((H // p) * (W // p), p * p * C)

def unpatchify(patches, p, C, H, W):
    x = patches.reshape(H // p, W // p, p, p, C).transpose(4, 0, 2, 1, 3)
    return x.reshape(C, H, W)

def sincos_1d(pos, dim):
    omega = 1.0 / 10000 ** (np.arange(dim // 2) / (dim / 2))
    a = np.outer(pos, omega)
    return np.concatenate([np.sin(a), np.cos(a)], axis=1)

def sincos_2d(h, w, dim):
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return np.concatenate([sincos_1d(ys.ravel(), dim // 2), sincos_1d(xs.ravel(), dim // 2)], axis=1)

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def attention(Q, K, V):
    return softmax(Q @ K.swapaxes(-1, -2) / np.sqrt(Q.shape[-1])) @ V

def mhsa(x, Wqkv, Wo, heads):
    n, d = x.shape
    q, k, v = np.split(x @ Wqkv, 3, axis=1)
    sh = lambda t: t.reshape(n, heads, d // heads).transpose(1, 0, 2)
    o = attention(sh(q), sh(k), sh(v))
    return o.transpose(1, 0, 2).reshape(n, d) @ Wo

def vit_params(img, patch, dim, depth, mlp_ratio, classes, channels=3):
    n = (img // patch) ** 2
    embed = patch * patch * channels * dim + dim
    tokens = dim + (n + 1) * dim
    hidden = mlp_ratio * dim
    block = 2 * dim + (3 * dim * dim + 3 * dim) + (dim * dim + dim) + 2 * dim + (dim * hidden + hidden) + (hidden * dim + dim)
    return embed + tokens + depth * block + 2 * dim + dim * classes + classes
`}},
{id:"cv5",title:"Self-supervised and multimodal representation learning",
brief:md`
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
`,
read:[
{min:45,t:"Chen, Kornblith, Norouzi and Hinton, A Simple Framework for Contrastive Learning of Visual Representations (SimCLR, 2020)",u:"https://arxiv.org/abs/2002.05709",req:true},
{min:60,t:"Radford et al., Learning Transferable Visual Models From Natural Language Supervision (CLIP, 2021)",u:"https://arxiv.org/abs/2103.00020",req:true},
{min:45,t:"He et al., Masked Autoencoders Are Scalable Vision Learners (MAE, 2022)",u:"https://arxiv.org/abs/2111.06377",req:true},
{min:45,t:"Caron et al., Emerging Properties in Self-Supervised Vision Transformers (DINO, 2021)",u:"https://arxiv.org/abs/2104.14294",req:false},
{min:45,t:"Oquab et al., DINOv2: Learning Robust Visual Features without Supervision (2023)",u:"https://arxiv.org/abs/2304.07193",req:false},
{min:45,t:"van den Oord, Li and Vinyals, Representation Learning with Contrastive Predictive Coding (2018)",u:"https://arxiv.org/abs/1807.03748",req:false}],
ex:[
{t:"num",q:md`InfoNCE with a batch of 1,024 (one positive and 1,023 negatives per example) can certify at most how many nats of mutual information? (4 decimal places)`,a:6.931472,tol:2e-4,why:md`$I\ge\log N - \mathcal L$ and $\mathcal L\ge0$, so the bound never exceeds $\ln1024\approx6.93$ nats. Large batches matter partly for this reason.`},
{t:"num",q:md`CLIP was trained with batches of 32,768. What is its loss at chance, when every image matches every caption equally well? (4 decimal places)`,a:10.397208,tol:2e-4,why:md`$\ln32768\approx10.397$.`},
{t:"num",q:md`With temperature $\tau = 0.07$, what is the logit of a pair of unit embeddings with cosine similarity 1? (4 decimal places)`,a:14.285714,tol:2e-4,why:md`$1/0.07\approx14.29$. The temperature sets how sharply the softmax separates similar from dissimilar pairs; CLIP learns it.`},
{t:"mc",q:md`Why can masked autoencoders hide 75% of an image's patches and still learn good features?`,o:["Images are highly redundant, so a high masking ratio is needed to make reconstruction a hard task that requires understanding the content","The encoder sees the masked patches anyway","The loss ignores the masked patches","Masking acts like dropout on the labels"],a:0,why:md`With few patches masked, interpolating from neighbours suffices. Text is far less redundant, which is why BERT masks only about 15% of tokens.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Contrastive learning needs negatives, or another mechanism, to prevent all embeddings collapsing to one point","BYOL and DINO avoid explicit negatives using a slowly updated teacher network and asymmetric architecture","CLIP classifies zero-shot by comparing an image's embedding with text embeddings of class-name prompts","A linear probe measures how linearly separable frozen features are","SimCLR works about equally well with any choice of augmentations"],a:[0,1,2,3],why:md`SimCLR's ablations showed that the combination of random cropping and colour distortion was critical; without colour distortion, the network can match views by colour histograms alone.`},
{t:"proof",q:md`In InfoNCE, each anchor has one positive with similarity $s^+$ and $N - 1$ negatives with similarities $s_j^-$, and the loss is $-\log\frac{e^{s^+/\tau}}{e^{s^+/\tau} + \sum_je^{s_j^-/\tau}}$. Prove that if $s^+\ge s_j^- + m$ for every $j$, then the loss is at most $\log\big(1 + (N - 1)e^{-m/\tau}\big)$, and interpret the role of $\tau$.`,sol:md`Dividing numerator and denominator by $e^{s^+/\tau}$,
$$\mathcal L = \log\Big(1 + \sum_je^{(s_j^- - s^+)/\tau}\Big).$$
Each exponent is at most $-m/\tau$, and $\log$ is increasing, so $\mathcal L\le\log\big(1 + (N - 1)e^{-m/\tau}\big)$.

A small temperature makes the bound, and the loss, very sensitive to the margin: the loss is dominated by the hardest negatives, those with $s_j^-$ close to $s^+$. A large temperature spreads the penalty over all negatives. This is why the temperature acts as a hard-negative mining knob, and why it is tuned or learned. ∎`}
],
lab:{title:"Lab: the CLIP loss, NT-Xent, zero-shot classification, k-NN and linear probes",pkgs:["numpy"],
prompt:md`1. \`l2_normalize(x)\` along the last axis.
2. \`clip_loss(img, txt, tau)\`: the symmetric contrastive loss on already-normalised embeddings, the average of image-to-text and text-to-image cross-entropies on the similarity matrix divided by \`tau\`, with matching pairs on the diagonal. Return \`(loss, d_img, d_txt)\`.
3. \`nt_xent(z, tau)\`: SimCLR's loss for \`2N\` normalised embeddings, where rows \`i\` and \`i + N\` are two views of the same image. Exclude each row's similarity with itself.
4. \`zero_shot_classify(img_emb, class_emb)\`: the class with the highest cosine similarity.
5. \`knn_classify(train_emb, train_y, test_emb, k)\`: majority vote among the \`k\` most cosine-similar training points (ties to the lower class index).
6. \`linear_probe(train_emb, train_y, test_emb, lam)\`: ridge regression on one-hot labels with a bias column; predict the argmax.`,
starter:md`import numpy as np

def l2_normalize(x):
    pass

def _ce_rows(logits):
    pass

def clip_loss(img, txt, tau):
    pass

def nt_xent(z, tau):
    pass

def zero_shot_classify(img_emb, class_emb):
    pass

def knn_classify(train_emb, train_y, test_emb, k):
    pass

def linear_probe(train_emb, train_y, test_emb, lam):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
x = l2_normalize(rng.normal(size=(5, 8)))
assert np.allclose(np.linalg.norm(x, axis=1), 1)
N, d = 64, 32
a = l2_normalize(rng.normal(size=(N, d))); b = l2_normalize(rng.normal(size=(N, d)))
L, _, _ = clip_loss(a, b, 1.0)
assert abs(L - np.log(N)) < 0.15, f"for unrelated embeddings and tau = 1 the loss is close to log N = {np.log(N):.3f}: got {L}"
assert clip_loss(a, a, 0.01)[0] < 1e-3, "perfectly aligned pairs at low temperature give near-zero loss"
img = l2_normalize(rng.normal(size=(6, 5))); txt = l2_normalize(rng.normal(size=(6, 5)))
L, gi, gt = clip_loss(img, txt, 0.1)
for M, G, which in ((img, gi, 0), (txt, gt, 1)):
    e = np.zeros_like(M); e[2, 3] = 1e-6
    args_p = (M + e, txt) if which == 0 else (img, M + e)
    args_m = (M - e, txt) if which == 0 else (img, M - e)
    num = (clip_loss(*args_p, 0.1)[0] - clip_loss(*args_m, 0.1)[0]) / 2e-6
    assert abs(num - G[2, 3]) < 1e-6, "CLIP loss gradient (with respect to the normalised embeddings)"
z = l2_normalize(rng.normal(size=(8, 64)))
zz = np.vstack([z, z])
assert nt_xent(zz, 0.05) < 1e-3, "identical views: NT-Xent near zero"
S = zz @ zz.T / 0.5
ref = np.mean([np.log(sum(np.exp(S[i, j]) for j in range(16) if j != i)) - S[i, (i + 8) % 16] for i in range(16)])
assert abs(nt_xent(zz, 0.5) - ref) < 1e-10, "NT-Xent: each of the 2N views has one positive and 2N - 2 negatives; exclude self-similarity"
protos = l2_normalize(rng.normal(size=(4, 16)))
yt = rng.integers(0, 4, 200)
emb = protos[yt] + 0.2 * rng.normal(size=(200, 16))
assert np.mean(zero_shot_classify(emb, protos) == yt) > 0.9, "zero-shot: nearest class embedding by cosine similarity"
assert np.mean(knn_classify(emb[:150], yt[:150], emb[150:], 5) == yt[150:]) > 0.9, "k-NN on cosine similarity"
assert np.mean(linear_probe(emb[:150], yt[:150], emb[150:], 1e-3) == yt[150:]) > 0.9, "linear probe"
v = knn_classify(np.array([[1, 0], [0.9, 0.1], [0, 1.0]]), np.array([0, 0, 1]), np.array([[0.1, 1.0]]), 1)
assert v.tolist() == [1]
print("all good")
`,
solution:md`import numpy as np

def l2_normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def _ce_rows(logits):
    Z = logits - logits.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    n = len(logits)
    G = np.exp(logP); G[np.arange(n), np.arange(n)] -= 1
    return -np.mean(np.diag(logP)), G / n

def clip_loss(img, txt, tau):
    S = img @ txt.T / tau
    l1, g1 = _ce_rows(S)
    l2, g2 = _ce_rows(S.T)
    dS = (g1 + g2.T) / 2
    return float((l1 + l2) / 2), dS @ txt / tau, dS.T @ img / tau

def nt_xent(z, tau):
    n2 = len(z); n = n2 // 2
    S = z @ z.T / tau
    np.fill_diagonal(S, -np.inf)
    pos = np.r_[np.arange(n, n2), np.arange(n)]
    m = S.max(axis=1, keepdims=True)
    logZ = m[:, 0] + np.log(np.exp(S - m).sum(axis=1))
    return float(np.mean(logZ - S[np.arange(n2), pos]))

def zero_shot_classify(img_emb, class_emb):
    return np.argmax(l2_normalize(img_emb) @ l2_normalize(class_emb).T, axis=1)

def knn_classify(train_emb, train_y, test_emb, k):
    S = l2_normalize(test_emb) @ l2_normalize(train_emb).T
    idx = np.argsort(-S, axis=1, kind="stable")[:, :k]
    votes = train_y[idx]
    K = train_y.max() + 1
    counts = np.stack([np.sum(votes == c, axis=1) for c in range(K)], axis=1)
    return np.argmax(counts, axis=1)

def linear_probe(train_emb, train_y, test_emb, lam):
    K = train_y.max() + 1
    X = np.c_[train_emb, np.ones(len(train_emb))]
    Y = np.eye(K)[train_y]
    W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
    return np.argmax(np.c_[test_emb, np.ones(len(test_emb))] @ W, axis=1)
`}},
{id:"cv6",title:"Robustness and interpretability of vision models",
brief:md`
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
`,
read:[
{min:30,t:"Szegedy et al., Intriguing properties of neural networks (2014)",u:"https://arxiv.org/abs/1312.6199",req:true},
{min:30,t:"Goodfellow, Shlens and Szegedy, Explaining and Harnessing Adversarial Examples (2015)",u:"https://arxiv.org/abs/1412.6572",req:true},
{min:45,t:"Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks (2018)",u:"https://arxiv.org/abs/1706.06083",req:true},
{min:45,t:"Sundararajan, Taly and Yan, Axiomatic Attribution for Deep Networks (2017)",u:"https://arxiv.org/abs/1703.01365",req:true},
{min:30,t:"Adebayo et al., Sanity Checks for Saliency Maps (2018)",u:"https://arxiv.org/abs/1810.03292",req:false},
{min:30,t:"Geirhos et al., ImageNet-trained CNNs are biased towards texture (2019)",u:"https://arxiv.org/abs/1811.12231",req:false},
{min:30,t:"Hendrycks and Dietterich, Benchmarking Neural Network Robustness to Common Corruptions and Perturbations (2019)",u:"https://arxiv.org/abs/1903.12261",req:false}],
ex:[
{t:"num",q:md`A linear classifier has $w = (3, -4)$ and $b = 1$. What is the smallest $\ell_\infty$ perturbation that moves $x = (2, 1)$ onto the decision boundary? (4 decimal places)`,a:0.428571,tol:2e-4,why:md`$|w^\top x + b|/\|w\|_1 = 3/7$.`},
{t:"num",q:md`A linear model on 1,000 inputs has weights of magnitude 1. An FGSM perturbation with $\varepsilon = 0.01$ changes the logit by how much at most?`,a:10,tol:1e-9,why:md`$\varepsilon\|w\|_1 = 0.01\times1000 = 10$. Imperceptible per-pixel changes add up across many dimensions: Goodfellow et al.'s linearity explanation.`},
{t:"num",q:md`A model outputs 5.0 at an input and 1.5 at the baseline. What do the integrated-gradients attributions sum to?`,a:3.5,tol:1e-9,why:md`Completeness: attributions sum to $f(x) - f(x')$.`},
{t:"mc",q:md`What is adversarial training in the sense of Madry et al.?`,o:["Training on worst-case perturbed inputs found by PGD inside an ε-ball, a min–max problem","Training two networks against each other","Adding random noise to the inputs","Removing the examples that are easiest to attack"],a:0,why:md`It minimises the maximum loss over the threat model. It is the most reliable empirical defence, at several times the training cost and usually some clean accuracy.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Adversarial examples often transfer between independently trained models","Some popular saliency methods produce similar maps for a trained network and for one with randomised weights","ImageNet classifiers keep their accuracy under natural distribution shifts such as renditions and sketches","Accumulation of small changes across many input dimensions helps explain adversarial vulnerability","A model robust to small ℓ∞ perturbations is robust to all perturbations"],a:[0,1,3],why:md`Accuracy falls sharply on ImageNet-R, ImageNet-Sketch and ImageNet-C. Robustness is specific to a threat model: ℓ∞ robustness says little about rotations or patches.`},
{t:"proof",q:md`For a linear classifier $f(x) = w^\top x + b$ with $f(x)\ne0$, prove that the smallest $\|\delta\|_\infty$ such that $f(x + \delta) = 0$ is $|f(x)|/\|w\|_1$, and give the minimising $\delta$.`,sol:md`We need $w^\top\delta = -f(x)$. By Hölder's inequality, $|w^\top\delta|\le\|w\|_1\|\delta\|_\infty$, so any such $\delta$ has $\|\delta\|_\infty\ge|f(x)|/\|w\|_1$.

The bound is attained by $\delta = -\frac{f(x)}{\|w\|_1}\operatorname{sign}(w)$: then $\|\delta\|_\infty = |f(x)|/\|w\|_1$ and $w^\top\delta = -\frac{f(x)}{\|w\|_1}\sum_i|w_i| = -f(x)$.

This minimiser is exactly an FGSM step, which is why FGSM is optimal against linear models. Because $\|w\|_1$ grows with the dimension, high-dimensional linear models are fragile under $\ell_\infty$ perturbations. ∎`}
],
lab:{title:"Lab: FGSM, PGD, integrated gradients and occlusion",pkgs:["numpy"],
prompt:md`1. \`fgsm(x, grad, eps, lo=0.0, hi=1.0)\`: one signed-gradient step, clipped to the valid range.
2. \`pgd(x, loss_grad, eps, alpha, steps, rng, lo=0.0, hi=1.0)\`: start at a uniformly random point in the $\ell_\infty$ ball (drawn with \`rng.uniform\`), take \`steps\` signed steps of size \`alpha\` up the loss, and after each step project onto the ball around \`x\` and clip to the valid range.
3. \`linf_flip_distance(w, b, x)\`: the minimal $\ell_\infty$ distance to a linear decision boundary.
4. \`integrated_gradients(grad_f, x, baseline, steps=50)\`: the midpoint Riemann sum of the path integral.
5. \`occlusion_map(f, x, patch, fill=0.0)\`: for each non-overlapping \`patch × patch\` square of a 2-D input, the drop in \`f\` when that square is replaced by \`fill\`.`,
starter:md`import numpy as np

def fgsm(x, grad, eps, lo=0.0, hi=1.0):
    pass

def pgd(x, loss_grad, eps, alpha, steps, rng, lo=0.0, hi=1.0):
    pass

def linf_flip_distance(w, b, x):
    pass

def integrated_gradients(grad_f, x, baseline, steps=50):
    pass

def occlusion_map(f, x, patch, fill=0.0):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
d = 100
w = rng.normal(size=d); b = -0.5
sig = lambda z: 1 / (1 + np.exp(-z))
x = np.clip(0.5 + 0.1 * rng.normal(size=d), 0, 1)
y = 1.0 if w @ x + b > 0 else 0.0
grad = lambda z: (sig(w @ z + b) - y) * w
dist = linf_flip_distance(w, b, x)
assert abs(dist - abs(w @ x + b) / np.abs(w).sum()) < 1e-12
assert dist < 0.1, f"in 100 dimensions a tiny L-infinity budget flips a linear classifier: {dist}"
xa = fgsm(x, grad(x), dist * 1.05, -10, 10)
assert ((w @ xa + b > 0) != (y == 1)) and np.max(np.abs(xa - x)) <= dist * 1.05 + 1e-12, "FGSM just above the flip distance flips the prediction"
xb = fgsm(x, grad(x), dist * 0.95, -10, 10)
assert (w @ xb + b > 0) == (y == 1), "and just below it cannot"
assert np.all(fgsm(np.array([0.99, 0.01]), np.array([1.0, -1.0]), 0.1) == np.array([1.0, 0.0])), "clip to the valid pixel range"
W1 = rng.normal(size=(2, 16)); w2 = rng.normal(size=16)
f2 = lambda z: w2 @ np.tanh(z @ W1)
g2 = lambda z: W1 @ (w2 * (1 - np.tanh(z @ W1) ** 2))
x0 = np.array([0.3, -0.2])
xp = pgd(x0, g2, 0.2, 0.05, 40, np.random.default_rng(1), -5, 5)
assert np.max(np.abs(xp - x0)) <= 0.2 + 1e-12, "PGD must stay inside the eps-ball"
grid = max(f2(x0 + np.array([u, v])) for u in np.linspace(-0.2, 0.2, 41) for v in np.linspace(-0.2, 0.2, 41))
assert f2(xp) > grid - 0.02, "PGD (ascending the loss) should find nearly the best point in the ball"
xi = rng.normal(size=2); base = np.zeros(2)
ig = integrated_gradients(g2, xi, base, 200)
assert abs(ig.sum() - (f2(xi) - f2(base))) < 1e-3, "completeness: attributions sum to f(x) - f(baseline)"
lin = integrated_gradients(lambda z: w, x, np.zeros(d), 10)
assert np.allclose(lin, w * x), "for a linear model, integrated gradients are weight times input"
img = rng.random((8, 8)); Wm = rng.normal(size=(8, 8))
om = occlusion_map(lambda z: np.sum(Wm * z), img, 4)
assert om.shape == (2, 2) and abs(om[1, 0] - np.sum((Wm * img)[4:8, 0:4])) < 1e-12, "occlusion of a patch in a linear model removes exactly that patch's contribution"
print("all good")
`,
solution:md`import numpy as np

def fgsm(x, grad, eps, lo=0.0, hi=1.0):
    return np.clip(x + eps * np.sign(grad), lo, hi)

def pgd(x, loss_grad, eps, alpha, steps, rng, lo=0.0, hi=1.0):
    xa = np.clip(x + rng.uniform(-eps, eps, x.shape), lo, hi)
    for _ in range(steps):
        xa = xa + alpha * np.sign(loss_grad(xa))
        xa = np.clip(np.clip(xa, x - eps, x + eps), lo, hi)
    return xa

def linf_flip_distance(w, b, x):
    return float(abs(w @ x + b) / np.sum(np.abs(w)))

def integrated_gradients(grad_f, x, baseline, steps=50):
    alphas = (np.arange(steps) + 0.5) / steps
    g = np.mean([grad_f(baseline + a * (x - baseline)) for a in alphas], axis=0)
    return (x - baseline) * g

def occlusion_map(f, x, patch, fill=0.0):
    H, W = x.shape
    base = f(x)
    out = np.zeros((H // patch, W // patch))
    for i in range(H // patch):
        for j in range(W // patch):
            z = x.copy()
            z[i * patch:(i + 1) * patch, j * patch:(j + 1) * patch] = fill
            out[i, j] = base - f(z)
    return out
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`How many weights does a depthwise-separable $3\times3$ convolution from 128 to 256 channels have, without biases?`,a:33920,tol:0,why:md`Depthwise $128\cdot9 = 1152$ plus pointwise $128\cdot256 = 32{,}768$, against $294{,}912$ for a full convolution.`},
{t:"num",q:md`What is the IoU of $[0, 0, 10, 10]$ and $[5, 0, 15, 10]$? (4 decimal places)`,a:0.333333,tol:2e-4,why:md`Intersection 50, union 150.`},
{t:"num",q:md`How many patch tokens does a $384\times384$ image produce with $16\times16$ patches?`,a:576,tol:0,why:md`$24^2 = 576$, nearly three times as many as at 224, and about 8.6 times the attention cost.`},
{t:"num",q:md`A mask has IoU 0.6 with the ground truth. What is its Dice coefficient?`,a:0.75,tol:1e-9,why:md`$2(0.6)/1.6 = 0.75$.`},
{t:"num",q:md`What is the InfoNCE loss at chance with a batch of 256? (4 decimal places)`,a:5.545177,tol:2e-4,why:md`$\ln256\approx5.5452$.`},
{t:"mc",q:md`You have 5,000 labelled images and no pre-trained model. Which architecture is the safer choice, and why?`,o:["A CNN, because its locality and translation-equivariance priors make it far more data-efficient","A ViT, because it has fewer parameters","A ViT, because attention is always more expressive","Either: inductive biases don't matter for small data"],a:0,why:md`With little data, built-in priors matter most. In practice you would also start from a pre-trained backbone if at all possible.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Batch normalisation can be folded into the preceding convolution at inference","COCO mAP averages over IoU thresholds from 0.5 to 0.95","Transposed convolution is the adjoint of convolution","Integrated gradients satisfy completeness","Adversarially trained models are usually more accurate on clean data than standard models"],a:[0,1,2,3],why:md`Adversarial training usually costs some clean accuracy, the robustness–accuracy trade-off studied by Tsipras et al. (2019).`},
{t:"proof",q:md`A detector's scores rank every true positive above every false positive, and it detects $k$ of the $n$ ground-truth objects. Prove that its all-point interpolated AP equals $k/n$.`,sol:md`Going down the ranking, the first $k$ detections are true positives, so precision is 1 at recalls $1/n, 2/n, \ldots, k/n$. The remaining detections are false positives: recall stays at $k/n$ while precision falls. The interpolated precision (the maximum precision at any recall at least $r$) is therefore 1 for every $r\le k/n$, and recall never exceeds $k/n$, so the area under the interpolated curve is $1\cdot k/n = k/n$.

So AP rewards ranking quality and recall, and a perfectly ranked detector loses AP only for the objects it never finds. ∎`}
]},
project:{hours:20,title:"Build and stress-test an image classifier",
brief:md`Train, compare and attack vision models on a real dataset, and write up what each does well and badly.

**Data.** CIFAR-10 for training and evaluation, CIFAR-10-C (Hendrycks and Dietterich) for corruption robustness, and CIFAR-10.1 (Recht et al.) for a fresh test set.

**Requirements**

1. **From scratch.** Train a ResNet-18-style CNN and a small ViT (patch size 4, about the same parameter count) in PyTorch, with the same budget of epochs and augmentation. Report accuracy with confidence intervals across three seeds, and explain the gap using inductive biases.
2. **Transfer.** Extract frozen features from a pre-trained CLIP or DINOv2 model and train a linear probe and a $k$-NN classifier on them; then fine-tune the full model. Compare all three with your from-scratch models.
3. **Robustness.** Evaluate every model on CIFAR-10.1 and on CIFAR-10-C at all severities. Run PGD at $\varepsilon = 8/255$; then adversarially train your CNN and report the trade-off between clean and robust accuracy.
4. **Calibration.** Report ECE (DE 303) before and after temperature scaling for each model.
5. **Interpretability.** Compute integrated-gradients and occlusion maps for ten test images, and run the randomisation sanity check of Adebayo et al.: do the maps change when you randomise the weights?

**Write-up (four pages):** a results table with uncertainty, robustness and calibration plots, the attribution sanity check, and a short essay on which model you would deploy and why.`,
rubric:["CNN and ViT trained comparably from scratch, with seeds and confidence intervals","Linear probe, k-NN and fine-tuning on a pre-trained backbone","Distribution-shift, corruption and adversarial evaluation, including adversarial training","Calibration before and after temperature scaling","Attribution maps with the randomisation sanity check","Clear, honest write-up with a justified deployment choice"]}
});
