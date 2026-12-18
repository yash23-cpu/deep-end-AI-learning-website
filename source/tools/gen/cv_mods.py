import sys; sys.path.insert(0,'/tmp/gen')
from common import *
LABDIR[0]='/tmp/cvlab'
UDL="https://udlbook.github.io/udlbook/"
SZ="https://szeliski.org/Book/"
FCV="https://visionbook.mit.edu/"
N231="https://cs231n.github.io/"
mods=[]
mods.append(r'''{id:"cv1",title:"Modern convolutional architectures",
brief:md`x`,
'''+reads(
rd(45,"Simonyan and Zisserman, Very Deep Convolutional Networks for Large-Scale Image Recognition (VGG, 2015)","https://arxiv.org/abs/1409.1556",True),
rd(45,"Szegedy et al., Going Deeper with Convolutions (GoogLeNet, 2015)","https://arxiv.org/abs/1409.4842",True),
rd(45,"Tan and Le, EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks (2019)","https://arxiv.org/abs/1905.11946",True),
rd(45,"Liu et al., A ConvNet for the 2020s (ConvNeXt, 2022)","https://arxiv.org/abs/2201.03545",True),
rd(30,"Howard et al., MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications (2017)","https://arxiv.org/abs/1704.04861",False),
rd(120,"Prince, Understanding Deep Learning, ch. 10–11 (convolutional networks; residual networks)",UDL,False))+r'''ex:[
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
'''+lab("Lab: depthwise-separable convolutions, bottlenecks, batch-norm folding and compound scaling",r'''Arrays are \`(N, C, H, W)\`.

1. \`conv_params(cin, cout, k, groups=1, bias=True)\` and \`conv_macs(cin, cout, k, hout, wout, groups=1)\`.
2. \`depthwise_conv(x, wd)\`: \`wd\` has shape \`(C, k, k)\`, stride 1, "same" zero padding. Loop over kernel offsets, not pixels.
3. \`pointwise_conv(x, wp)\` with \`wp\` of shape \`(F, C)\`; \`separable_conv(x, wd, wp)\`; and \`separable_as_full(wd, wp)\`, the equivalent full kernel of shape \`(F, C, k, k)\`.
4. \`bottleneck_params(c, expansion=4)\`: weights in a $1\times1$, $3\times3$, $1\times1$ bottleneck block with \`c * expansion\` channels in and out.
5. \`fold_batchnorm(w, b, gamma, beta, mean, var, eps=1e-5)\`: the weights and bias of a single convolution equal to convolution followed by inference-mode batch normalisation.
6. \`efficientnet_multipliers(phi, alpha=1.2, beta=1.1, gamma=1.15)\`: return the depth, width, resolution and FLOP multipliers.''',"cv1_sol.py","cv1_test.py")+r'''},''')
mods.append(r'''{id:"cv2",title:"Object detection",
brief:md`x`,
'''+reads(
rd(45,"Ren, He, Girshick and Sun, Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks (2015)","https://arxiv.org/abs/1506.01497",True),
rd(45,"Redmon, Divvala, Girshick and Farhadi, You Only Look Once: Unified, Real-Time Object Detection (2016)","https://arxiv.org/abs/1506.02640",True),
rd(45,"Carion et al., End-to-End Object Detection with Transformers (DETR, 2020)","https://arxiv.org/abs/2005.12872",True),
rd(30,"Lin, Goyal, Girshick, He and Dollár, Focal Loss for Dense Object Detection (2017)","https://arxiv.org/abs/1708.02002",False),
rd(60,"Torralba, Isola and Freeman, Foundations of Computer Vision, chapter on object recognition and detection",FCV,False))+r'''ex:[
{t:"num",q:md`What is the IoU of the boxes $[0, 0, 4, 4]$ and $[2, 2, 6, 6]$ (corners $x_1, y_1, x_2, y_2$)? (4 decimal places)`,a:0.142857,tol:2e-4,why:md`The intersection is $2\times2 = 4$ and the union $16 + 16 - 4 = 28$, so $1/7$.`},
{t:"num",q:md`Detections ranked by score are true positive, false positive, true positive, and there are 2 ground-truth objects. What is the all-point interpolated average precision? (4 decimal places)`,a:0.833333,tol:2e-4,why:md`Recall reaches 0.5 at precision 1, then 1.0 at precision $2/3$. AP $= 0.5\times1 + 0.5\times2/3\approx0.8333$.`},
{t:"num",q:md`An anchor has width 20. A ground-truth box with the same centre has width 40. What is the width regression target $t_w = \ln(w/w_a)$? (4 decimal places)`,a:0.693147,tol:2e-4,why:md`$\ln2\approx0.6931$. Log-space targets make the regression symmetric for doubling and halving.`},
{t:"mc",q:md`Why does DETR match predictions to ground-truth boxes with the Hungarian algorithm?`,o:["So that each object is assigned to exactly one prediction, which makes duplicate detections costly and removes the need for non-maximum suppression","To speed up the convolutional backbone","Because anchor boxes require it","To compute the IoU faster"],a:0,why:md`A one-to-one matching turns detection into set prediction: the loss penalises duplicates directly, so the network learns not to produce them.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Non-maximum suppression is needed because dense detectors fire many overlapping boxes per object","Two-stage detectors first propose regions, then classify and refine them","COCO's headline mAP averages AP over IoU thresholds from 0.5 to 0.95","A predicted box with IoU 0.5 counts as a true positive whatever its class","Focal loss down-weights the many easy background examples"],a:[0,1,2,4],why:md`Matching is done per class. A correct box with the wrong label is a false positive for the predicted class and a miss for the true one.`},
{t:"proof",q:md`Greedy non-maximum suppression repeatedly keeps the highest-scoring remaining box and deletes every remaining box whose IoU with it exceeds $\theta$. Prove that (a) every pair of kept boxes has IoU at most $\theta$, and (b) every deleted box has IoU above $\theta$ with some kept box of score at least its own.`,sol:md`(a) Let $a$ and $b$ be kept, with $a$ kept first. When $a$ was kept, $b$ was still remaining (it was kept later). If $\text{IoU}(a, b) > \theta$, $b$ would have been deleted in that step. So $\text{IoU}(a, b)\le\theta$.

(b) A box $c$ is deleted only in the step that keeps some box $a$, and only if $\text{IoU}(a, c) > \theta$. Since $a$ was the highest-scoring remaining box and $c$ was remaining, $\text{score}(a)\ge\text{score}(c)$.

So the kept set is a maximal set of mutually non-overlapping boxes chosen in score order. The same argument shows why NMS fails in crowds: two genuinely different people whose boxes overlap by more than $\theta$ cannot both survive. ∎`}
],
'''+lab("Lab: IoU, NMS, average precision, Hungarian matching and box encoding",r'''Boxes are \`[x1, y1, x2, y2]\` with \`x1 < x2\` and \`y1 < y2\`.

1. \`box_iou(A, B)\`: the pairwise IoU matrix, vectorised.
2. \`nms(boxes, scores, thr)\`: greedy NMS returning kept indices in order of decreasing score (break ties by index). Suppress boxes with IoU strictly greater than \`thr\`.
3. \`match_detections(pred, scores, gt, thr)\`: in decreasing score order, match each prediction to the unmatched ground-truth box of highest IoU if that IoU is at least \`thr\`. Return a boolean true-positive array in the original prediction order.
4. \`average_precision(scores, is_tp, n_gt)\`: all-point interpolated AP (make precision monotone from the right, then sum over recall steps).
5. \`hungarian(C)\`: a minimum-cost perfect matching for a square cost matrix in $O(n^3)$; return \`assign\` with row \`i\` matched to column \`assign[i]\`.
6. \`encode_boxes(boxes, anchors)\` and \`decode_boxes(deltas, anchors)\`: the Faster R-CNN parameterisation $(t_x, t_y, t_w, t_h)$.''',"cv2_sol.py","cv2_test.py")+r'''},''')
mods.append(r'''{id:"cv3",title:"Dense prediction: segmentation and upsampling",
brief:md`x`,
'''+reads(
rd(45,"Long, Shelhamer and Darrell, Fully Convolutional Networks for Semantic Segmentation (2015)","https://arxiv.org/abs/1411.4038",True),
rd(30,"Ronneberger, Fischer and Brox, U-Net: Convolutional Networks for Biomedical Image Segmentation (2015)","https://arxiv.org/abs/1505.04597",True),
rd(45,"He, Gkioxari, Dollár and Girshick, Mask R-CNN (2017)","https://arxiv.org/abs/1703.06870",True),
rd(20,"Odena, Dumoulin and Olah, Deconvolution and Checkerboard Artifacts (Distill, 2016)","https://distill.pub/2016/deconv-checkerboard/",True),
rd(45,"Kirillov et al., Segment Anything (2023)","https://arxiv.org/abs/2304.02643",False),
rd(30,"Yu and Koltun, Multi-Scale Context Aggregation by Dilated Convolutions (2016)","https://arxiv.org/abs/1511.07122",False))+r'''ex:[
{t:"num",q:md`What is the effective kernel size of a $3\times3$ convolution with dilation 4?`,a:9,tol:0,why:md`$k + (k - 1)(d - 1) = 3 + 2\cdot3 = 9$, with only 9 weights.`},
{t:"num",q:md`Three classes have IoUs 0.8, 0.6 and 0.4. What is the mean IoU?`,a:0.6,tol:1e-9,why:md`The unweighted mean over classes, so rare classes count as much as common ones.`},
{t:"num",q:md`A predicted mask has IoU 0.5 with the true mask. What is its Dice coefficient? (4 decimal places)`,a:0.666667,tol:2e-4,why:md`$\text{Dice} = 2\,\text{IoU}/(1 + \text{IoU}) = 1/1.5$.`},
{t:"mc",q:md`What do U-Net's skip connections from the encoder to the decoder provide?`,o:["Fine spatial detail lost during downsampling, so boundaries can be placed precisely","A larger receptive field","Regularisation by noise","Translation invariance"],a:0,why:md`The decoder knows *what* is present from deep, coarse features; the skips tell it *where*, at full resolution.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Transposed convolution is the adjoint of convolution","Strided transposed convolutions can produce checkerboard artefacts","Pixel accuracy is a good headline metric when most pixels are background","Dilated convolution enlarges the receptive field without reducing resolution","Instance segmentation distinguishes individual objects of the same class"],a:[0,1,3,4],why:md`Predicting "background" everywhere can score 95% pixel accuracy. Mean IoU and Dice are standard because they weight each class's overlap.`},
{t:"proof",q:md`For a predicted mask $P$ and true mask $T$ (sets of pixels), prove that $\text{Dice} = \frac{2|P\cap T|}{|P| + |T|}$ and $\text{IoU} = \frac{|P\cap T|}{|P\cup T|}$ satisfy $\text{Dice} = \frac{2\,\text{IoU}}{1 + \text{IoU}}$, so that the two rank predictions identically.`,sol:md`Let $a = |P\cap T|$ and $b = |P\cup T|$. By inclusion–exclusion, $|P| + |T| = |P\cup T| + |P\cap T| = a + b$. So
$$\text{Dice} = \frac{2a}{a + b} = \frac{2(a/b)}{1 + a/b} = \frac{2\,\text{IoU}}{1 + \text{IoU}}.$$
The map $u\mapsto2u/(1 + u)$ is strictly increasing on $[0, 1]$, so for a single mask the two metrics order predictions identically. (Averaged over many images or classes they can differ, because the map is nonlinear.) ∎`}
],
'''+lab("Lab: transposed convolution, bilinear upsampling, Dice loss and mean IoU",r'''1. \`conv_transpose2d(x, w, stride=1, pad=0)\`: \`x\` is \`(N, C, H, W)\` and \`w\` is \`(C, F, k, k)\`. Each input pixel scatters \`x * w\` into the output at stride spacing; the full output is $((H - 1)s + k)$ on each side, then \`pad\` is cropped from each border. The tests check that it is the adjoint of an ordinary convolution with the same weights.
2. \`bilinear_upsample(x, s)\`: integer scale factor \`s\`, with half-pixel centres (source coordinate $(i + 0.5)/s - 0.5$, clamped to the image), as in PyTorch's \`align_corners=False\`.
3. \`dice_loss(p, t, eps=1.0)\`: $1 - (2\sum pt + \epsilon)/(\sum p + \sum t + \epsilon)$ and its gradient with respect to \`p\`.
4. \`confusion_matrix(y, yhat, K)\` (rows are true classes), \`per_class_iou(cm)\` (NaN for classes absent from both) and \`mean_iou(cm)\`.
5. \`dilated_kernel_size(k, d)\`.''',"cv3_sol.py","cv3_test.py")+r'''},''')
mods.append(r'''{id:"cv4",title:"Vision transformers",
brief:md`x`,
'''+reads(
rd(60,"Dosovitskiy et al., An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT, 2021)","https://arxiv.org/abs/2010.11929",True),
rd(45,"Touvron et al., Training data-efficient image transformers and distillation through attention (DeiT, 2021)","https://arxiv.org/abs/2012.12877",True),
rd(45,"Liu et al., Swin Transformer: Hierarchical Vision Transformer using Shifted Windows (2021)","https://arxiv.org/abs/2103.14030",False),
rd(90,"Prince, Understanding Deep Learning, ch. 12 (transformers)",UDL,True),
rd(30,"Raghu et al., Do Vision Transformers See Like Convolutional Neural Networks? (2021)","https://arxiv.org/abs/2108.08810",False))+r'''ex:[
{t:"num",q:md`How many patch tokens does a $224\times224$ image produce with $16\times16$ patches?`,a:196,tol:0,why:md`$(224/16)^2 = 14^2 = 196$, plus one class token in the original ViT.`},
{t:"num",q:md`How many entries does one head's attention matrix have for 197 tokens?`,a:38809,tol:0,why:md`$197^2 = 38{,}809$. Quadrupling the resolution in each direction multiplies the tokens by 16 and the attention cost by 256.`},
{t:"num",q:md`How many parameters, in millions, does ViT-B/16 have (12 layers, width 768, MLP width 3072, 1,000 classes)? (1 decimal place)`,a:86.567656,tol:0.1,why:md`About 7.09 million per block, times 12, plus the patch embedding, position embeddings and head: 86.6 million. The lab derives it exactly.`},
{t:"mc",q:md`Why did the original ViT underperform ResNets when trained from scratch on ImageNet-1k alone, yet outperform them after pre-training on 300 million images?`,o:["It lacks convolution's built-in locality and translation equivariance, so it must learn them from data","Transformers cannot be trained with SGD","Its patches lose colour information","Attention cannot represent local features"],a:0,why:md`Weaker inductive biases cost data efficiency but pay off at scale. DeiT later closed much of the small-data gap with strong augmentation, regularisation and distillation.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Self-attention without position information is permutation-equivariant","Global self-attention's cost grows quadratically with the number of tokens","Swin restricts attention to local windows that shift between layers","ViT's patch embedding is equivalent to a convolution with kernel size and stride equal to the patch size","Vision transformers cannot be trained to good accuracy on ImageNet-1k alone"],a:[0,1,2,3],why:md`DeiT reached about 81.8% top-1 on ImageNet-1k with its base model trained on ImageNet-1k only, with heavy augmentation and regularisation, and more with distillation.`},
{t:"proof",q:md`Prove that self-attention without positional encodings is permutation-equivariant: if $\Pi$ is a permutation matrix, then $\operatorname{SA}(\Pi X) = \Pi\operatorname{SA}(X)$, where $\operatorname{SA}(X) = \operatorname{softmax}\big(XW_Q(XW_K)^\top/\sqrt d\big)XW_V$ with softmax applied row-wise.`,sol:md`With $Q = XW_Q$, $K = XW_K$ and $V = XW_V$, permuting the rows of $X$ gives $\Pi Q$, $\Pi K$ and $\Pi V$. The score matrix becomes $\Pi QK^\top\Pi^\top/\sqrt d$: rows and columns permuted the same way. Row-wise softmax commutes with permuting rows, and permuting the entries within each row permutes the softmax outputs the same way, so
$$\operatorname{softmax}(\Pi S\Pi^\top) = \Pi\operatorname{softmax}(S)\Pi^\top.$$
Then $\operatorname{SA}(\Pi X) = \Pi\operatorname{softmax}(S)\Pi^\top\Pi V = \Pi\operatorname{softmax}(S)V = \Pi\operatorname{SA}(X)$, using $\Pi^\top\Pi = I$. The MLP and layer norm act on each token separately, so the whole transformer is permutation-equivariant. An image transformer therefore needs position embeddings to know where each patch came from. ∎`}
],
'''+lab("Lab: patches, sinusoidal position embeddings, multi-head attention and a ViT parameter count",r'''1. \`patchify(img, p)\` for a \`(C, H, W)\` image: patches in row-major order, each flattened in (row, column, channel) order; and \`unpatchify(patches, p, C, H, W)\`.
2. \`sincos_1d(pos, dim)\`: for frequencies $\omega_i = 10000^{-i/(d/2)}$, $i = 0, \ldots, d/2 - 1$, the first half of the columns is $\sin(\text{pos}\cdot\omega_i)$ and the second half $\cos(\text{pos}\cdot\omega_i)$. \`sincos_2d(h, w, dim)\`: half the dimensions encode the row and half the column, for the \`h * w\` grid positions in row-major order.
3. \`softmax(z, axis=-1)\` (stable) and \`attention(Q, K, V)\`, which must also work on stacked heads of shape \`(heads, n, d)\`.
4. \`mhsa(x, Wqkv, Wo, heads)\`: \`x @ Wqkv\` gives $Q$, $K$ and $V$ side by side; split each into \`heads\` contiguous blocks of columns, attend per head, concatenate and project with \`Wo\`.
5. \`vit_params(img, patch, dim, depth, mlp_ratio, classes, channels=3)\`: the exact parameter count of a ViT with a class token, learned position embeddings, pre-norm blocks (two layer norms, a fused QKV projection with bias, an output projection, a two-layer MLP), a final layer norm and a linear head.''',"cv4_sol.py","cv4_test.py")+r'''},''')
mods.append(r'''{id:"cv5",title:"Self-supervised and multimodal representation learning",
brief:md`x`,
'''+reads(
rd(45,"Chen, Kornblith, Norouzi and Hinton, A Simple Framework for Contrastive Learning of Visual Representations (SimCLR, 2020)","https://arxiv.org/abs/2002.05709",True),
rd(60,"Radford et al., Learning Transferable Visual Models From Natural Language Supervision (CLIP, 2021)","https://arxiv.org/abs/2103.00020",True),
rd(45,"He et al., Masked Autoencoders Are Scalable Vision Learners (MAE, 2022)","https://arxiv.org/abs/2111.06377",True),
rd(45,"Caron et al., Emerging Properties in Self-Supervised Vision Transformers (DINO, 2021)","https://arxiv.org/abs/2104.14294",False),
rd(45,"Oquab et al., DINOv2: Learning Robust Visual Features without Supervision (2023)","https://arxiv.org/abs/2304.07193",False),
rd(45,"van den Oord, Li and Vinyals, Representation Learning with Contrastive Predictive Coding (2018)","https://arxiv.org/abs/1807.03748",False))+r'''ex:[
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
'''+lab("Lab: the CLIP loss, NT-Xent, zero-shot classification, k-NN and linear probes",r'''1. \`l2_normalize(x)\` along the last axis.
2. \`clip_loss(img, txt, tau)\`: the symmetric contrastive loss on already-normalised embeddings, the average of image-to-text and text-to-image cross-entropies on the similarity matrix divided by \`tau\`, with matching pairs on the diagonal. Return \`(loss, d_img, d_txt)\`.
3. \`nt_xent(z, tau)\`: SimCLR's loss for \`2N\` normalised embeddings, where rows \`i\` and \`i + N\` are two views of the same image. Exclude each row's similarity with itself.
4. \`zero_shot_classify(img_emb, class_emb)\`: the class with the highest cosine similarity.
5. \`knn_classify(train_emb, train_y, test_emb, k)\`: majority vote among the \`k\` most cosine-similar training points (ties to the lower class index).
6. \`linear_probe(train_emb, train_y, test_emb, lam)\`: ridge regression on one-hot labels with a bias column; predict the argmax.''',"cv5_sol.py","cv5_test.py")+r'''},''')
mods.append(r'''{id:"cv6",title:"Robustness and interpretability of vision models",
brief:md`x`,
'''+reads(
rd(30,"Szegedy et al., Intriguing properties of neural networks (2014)","https://arxiv.org/abs/1312.6199",True),
rd(30,"Goodfellow, Shlens and Szegedy, Explaining and Harnessing Adversarial Examples (2015)","https://arxiv.org/abs/1412.6572",True),
rd(45,"Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks (2018)","https://arxiv.org/abs/1706.06083",True),
rd(45,"Sundararajan, Taly and Yan, Axiomatic Attribution for Deep Networks (2017)","https://arxiv.org/abs/1703.01365",True),
rd(30,"Adebayo et al., Sanity Checks for Saliency Maps (2018)","https://arxiv.org/abs/1810.03292",False),
rd(30,"Geirhos et al., ImageNet-trained CNNs are biased towards texture (2019)","https://arxiv.org/abs/1811.12231",False),
rd(30,"Hendrycks and Dietterich, Benchmarking Neural Network Robustness to Common Corruptions and Perturbations (2019)","https://arxiv.org/abs/1903.12261",False))+r'''ex:[
{t:"num",q:md`A linear classifier has $w = (3, -4)$ and $b = 1$. What is the smallest $\ell_\infty$ perturbation that moves $x = (2, 1)$ onto the decision boundary? (4 decimal places)`,a:0.428571,tol:2e-4,why:md`$|w^\top x + b|/\|w\|_1 = 3/7$.`},
{t:"num",q:md`A linear model on 1,000 inputs has weights of magnitude 1. An FGSM perturbation with $\varepsilon = 0.01$ changes the logit by how much at most?`,a:10,tol:1e-9,why:md`$\varepsilon\|w\|_1 = 0.01\times1000 = 10$. Imperceptible per-pixel changes add up across many dimensions: Goodfellow et al.'s linearity explanation.`},
{t:"num",q:md`A model outputs 5.0 at an input and 1.5 at the baseline. What do the integrated-gradients attributions sum to?`,a:3.5,tol:1e-9,why:md`Completeness: attributions sum to $f(x) - f(x')$.`},
{t:"mc",q:md`What is adversarial training in the sense of Madry et al.?`,o:["Training on worst-case perturbed inputs found by PGD inside an ε-ball, a min–max problem","Training two networks against each other","Adding random noise to the inputs","Removing the examples that are easiest to attack"],a:0,why:md`It minimises the maximum loss over the threat model. It is the most reliable empirical defence, at several times the training cost and usually some clean accuracy.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Adversarial examples often transfer between independently trained models","Some popular saliency methods produce similar maps for a trained network and for one with randomised weights","ImageNet classifiers keep their accuracy under natural distribution shifts such as renditions and sketches","Accumulation of small changes across many input dimensions helps explain adversarial vulnerability","A model robust to small ℓ∞ perturbations is robust to all perturbations"],a:[0,1,3],why:md`Accuracy falls sharply on ImageNet-R, ImageNet-Sketch and ImageNet-C. Robustness is specific to a threat model: ℓ∞ robustness says little about rotations or patches.`},
{t:"proof",q:md`For a linear classifier $f(x) = w^\top x + b$ with $f(x)\ne0$, prove that the smallest $\|\delta\|_\infty$ such that $f(x + \delta) = 0$ is $|f(x)|/\|w\|_1$, and give the minimising $\delta$.`,sol:md`We need $w^\top\delta = -f(x)$. By Hölder's inequality, $|w^\top\delta|\le\|w\|_1\|\delta\|_\infty$, so any such $\delta$ has $\|\delta\|_\infty\ge|f(x)|/\|w\|_1$.

The bound is attained by $\delta = -\frac{f(x)}{\|w\|_1}\operatorname{sign}(w)$: then $\|\delta\|_\infty = |f(x)|/\|w\|_1$ and $w^\top\delta = -\frac{f(x)}{\|w\|_1}\sum_i|w_i| = -f(x)$.

This minimiser is exactly an FGSM step, which is why FGSM is optimal against linear models. Because $\|w\|_1$ grows with the dimension, high-dimensional linear models are fragile under $\ell_\infty$ perturbations. ∎`}
],
'''+lab("Lab: FGSM, PGD, integrated gradients and occlusion",r'''1. \`fgsm(x, grad, eps, lo=0.0, hi=1.0)\`: one signed-gradient step, clipped to the valid range.
2. \`pgd(x, loss_grad, eps, alpha, steps, rng, lo=0.0, hi=1.0)\`: start at a uniformly random point in the $\ell_\infty$ ball (drawn with \`rng.uniform\`), take \`steps\` signed steps of size \`alpha\` up the loss, and after each step project onto the ball around \`x\` and clip to the valid range.
3. \`linf_flip_distance(w, b, x)\`: the minimal $\ell_\infty$ distance to a linear decision boundary.
4. \`integrated_gradients(grad_f, x, baseline, steps=50)\`: the midpoint Riemann sum of the path integral.
5. \`occlusion_map(f, x, patch, fill=0.0)\`: for each non-overlapping \`patch × patch\` square of a 2-D input, the drop in \`f\` when that square is replaced by \`fill\`.''',"cv6_sol.py","cv6_test.py")+r'''},''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`How many weights does a depthwise-separable $3\times3$ convolution from 128 to 256 channels have, without biases?`,a:33920,tol:0,why:md`Depthwise $128\cdot9 = 1152$ plus pointwise $128\cdot256 = 32{,}768$, against $294{,}912$ for a full convolution.`},
{t:"num",q:md`What is the IoU of $[0, 0, 10, 10]$ and $[5, 0, 15, 10]$? (4 decimal places)`,a:0.333333,tol:2e-4,why:md`Intersection 50, union 150.`},
{t:"num",q:md`How many patch tokens does a $384\times384$ image produce with $16\times16$ patches?`,a:576,tol:0,why:md`$24^2 = 576$, nearly three times as many as at 224, and about 8.6 times the attention cost.`},
{t:"num",q:md`A mask has IoU 0.6 with the ground truth. What is its Dice coefficient?`,a:0.75,tol:1e-9,why:md`$2(0.6)/1.6 = 0.75$.`},
{t:"num",q:md`What is the InfoNCE loss at chance with a batch of 256? (4 decimal places)`,a:5.545177,tol:2e-4,why:md`$\ln256\approx5.5452$.`},
{t:"mc",q:md`You have 5,000 labelled images and no pre-trained model. Which architecture is the safer choice, and why?`,o:["A CNN, because its locality and translation-equivariance priors make it far more data-efficient","A ViT, because it has fewer parameters","A ViT, because attention is always more expressive","Either: inductive biases don't matter for small data"],a:0,why:md`With little data, built-in priors matter most. In practice you would also start from a pre-trained backbone if at all possible.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Batch normalisation can be folded into the preceding convolution at inference","COCO mAP averages over IoU thresholds from 0.5 to 0.95","Transposed convolution is the adjoint of convolution","Integrated gradients satisfy completeness","Adversarially trained models are usually more accurate on clean data than standard models"],a:[0,1,2,3],why:md`Adversarial training usually costs some clean accuracy, the robustness–accuracy trade-off studied by Tsipras et al. (2019).`},
{t:"proof",q:md`A detector's scores rank every true positive above every false positive, and it detects $k$ of the $n$ ground-truth objects. Prove that its all-point interpolated AP equals $k/n$.`,sol:md`Going down the ranking, the first $k$ detections are true positives, so precision is 1 at recalls $1/n, 2/n, \ldots, k/n$. The remaining detections are false positives: recall stays at $k/n$ while precision falls. The interpolated precision (the maximum precision at any recall at least $r$) is therefore 1 for every $r\le k/n$, and recall never exceeds $k/n$, so the area under the interpolated curve is $1\cdot k/n = k/n$.

So AP rewards ranking quality and recall, and a perfectly ranked detector loses AP only for the objects it never finds. ∎`}
]},'''
project=r'''project:{hours:20,title:"Build and stress-test an image classifier",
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
});'''
head=r'''DE.course({
id:"cv",code:"DE 402",zone:4,order:2,title:"Computer Vision",
tagline:"Modern convolutional networks, detection and segmentation, vision transformers, self-supervised and multimodal representation learning, and the robustness and interpretability of vision models.",
modeled:[["Stanford CS231n Deep Learning for Computer Vision","https://cs231n.stanford.edu/"],["Michigan EECS 498/598 Deep Learning for Computer Vision","https://web.eecs.umich.edu/~justincj/teaching/eecs498/"]],
texts:[["Torralba, Isola and Freeman, Foundations of Computer Vision (MIT Press, free online)","https://visionbook.mit.edu/"],["Szeliski, Computer Vision: Algorithms and Applications, 2nd ed. (free PDF)","https://szeliski.org/Book/"],["Prince, Understanding Deep Learning (free PDF)","https://udlbook.github.io/udlbook/"]],
prereq:["dl"],
intro:md`Vision was where deep learning first proved itself, in 2012, and it remains a proving ground for new ideas: residual connections, normalisation, attention for images, contrastive and masked self-supervision, and the joint image–text models that let today's assistants see. This course goes from the architectures that won ImageNet to the representations behind CLIP and DINOv2.

It follows Stanford's CS231n and Michigan's EECS 498, with Torralba, Isola and Freeman's *Foundations of Computer Vision* and Szeliski as references and the original papers throughout. You need DE 401, especially convolution and backpropagation.

**Format.** Six modules, each with a lab tested against exact answers: depthwise-separable convolutions and batch-norm folding, the full detection-evaluation pipeline with the Hungarian algorithm, transposed convolution as an adjoint, multi-head attention and an exact ViT parameter count, the CLIP and SimCLR losses, and adversarial attacks and attribution.`,
modules:[
'''
assemble(head,mods,exam,project,'/home/user/deepend/content/4-2-cv.js')
