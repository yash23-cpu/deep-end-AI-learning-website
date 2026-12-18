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
