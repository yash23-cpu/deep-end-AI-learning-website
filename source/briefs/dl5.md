## The generalisation puzzle, revisited

A ResNet-50 has 25 million parameters and is trained on 1.3 million images until it classifies nearly all of them correctly. DE 303's theory says this should overfit badly, and Zhang et al. (2017) showed that such networks *can*: they fit random labels perfectly. Yet on real labels they generalise. Regularisation in deep learning is therefore less about restricting capacity than about steering training toward the solutions that generalise, from among the many that fit. Some regularisers are explicit (penalties, noise, augmented data); others are implicit in the optimiser itself.

## Weight decay, and why AdamW exists

The oldest regulariser is the $\ell_2$ penalty $\frac\lambda2\|\theta\|^2$ of ridge regression. With plain SGD, adding it to the loss is the same as shrinking the weights by a factor $(1 - \eta\lambda)$ before each gradient step, which is why it is called **weight decay**.

With Adam the two are not the same. An $\ell_2$ term added to the loss enters the gradient, and Adam divides the gradient by $\sqrt{\hat v}$: weights that have seen large gradients get *less* decay, and weights with tiny gradients get decayed by about $\eta$ per step whatever $\lambda$ is. Loshchilov and Hutter (2019) proposed **decoupled** weight decay:
$$\theta\leftarrow\theta - \eta\Big(\frac{\hat m}{\sqrt{\hat v} + \epsilon} + \lambda\theta\Big).$$
**AdamW** generalises better and makes $\lambda$ and $\eta$ easier to tune independently. It is the default optimiser for transformers, typically with $\lambda$ around 0.1, and with biases and normalisation parameters exempted.

:::check In the lab, a weight's loss gradient is always zero. What do AdamW and Adam-with-L2 do to it over 100 steps with $\eta = 10^{-3}$?
AdamW multiplies it by $(1 - \eta\lambda)^{100}$, a tiny shrinkage for $\lambda = 0.01$. Adam with L2 sees a gradient of $\lambda w$, normalises it to about $\pm1$, and moves the weight by about $\eta$ per step, 0.1 in total, whether $\lambda$ is $10^{-2}$ or $10^{-4}$. The penalty's strength has been normalised away.
:::

## Dropout

**Dropout** (Srivastava et al., 2014) sets each unit to zero with probability $p$ during training. In the "inverted" form every library uses, survivors are scaled by $1/(1 - p)$ so that expected activations are unchanged and nothing needs to change at test time. Dropout prevents units from **co-adapting**, relying on specific other units being present, and it approximately trains an exponentially large ensemble of subnetworks with shared weights, averaged at test time. For linear regression, dropout on the inputs is exactly a ridge penalty weighted by each feature's scale, as the proof exercise shows.

Dropout was essential for AlexNet's fully connected layers. It is less used now: large models trained for one epoch on huge datasets rarely overfit in the classical sense, and many recent LLMs use no dropout at all.

## Data augmentation

The most effective regulariser for vision is **data augmentation**: train on random crops, flips, colour jitter and so on, label unchanged. It encodes invariances you know the task has, multiplying the effective dataset. Stronger variants mix examples: **mixup** (Zhang et al., 2018) trains on convex combinations $\lambda x_i + (1 - \lambda)x_j$ with labels mixed in the same proportion, and **CutMix** pastes a patch of one image into another. In language modelling the analogous lever is simply more, and more diverse, data.

## Label smoothing

Cross-entropy with one-hot targets is minimised only as the true-class logit goes to infinity, so the network is pushed toward ever more extreme, overconfident outputs. **Label smoothing** (Szegedy et al., 2016) replaces the target by $(1 - \varepsilon)$ on the true class plus $\varepsilon/K$ spread uniformly. The optimal logits become finite, calibration usually improves, and representations of different classes become more tightly clustered (Müller et al., 2019). It is a small, cheap change used in many vision and translation models.

:::pitfall Label smoothing and distillation don't mix
Müller et al. found that teachers trained with label smoothing make worse teachers for knowledge distillation: the smoothing erases the information about which wrong classes are similar to the right one, which is exactly what distillation transfers (DE 404 and the Hadal zone return to distillation).
:::

## Early stopping and implicit regularisation

**Early stopping** monitors validation loss and keeps the best checkpoint. For least squares trained by gradient descent from zero, stopping after $t$ steps behaves much like ridge with $\lambda\approx1/(\eta t)$: the large-singular-value directions are fitted first, and the small ones, where noise lives, later.

More broadly, the optimiser is itself a regulariser. Gradient descent on an underdetermined linear problem converges to the **minimum-norm** solution (DE 303's double descent lab); on separable logistic regression it converges in direction to the **maximum-margin** separator (Soudry et al., 2018). Small batches and large learning rates bias SGD toward **flat** regions of the loss, and flat minima are associated with better generalisation (Keskar et al., 2017), though "flatness" depends on how you parameterise the network, and the link is debated.

:::example A regularisation checklist for a new problem
In roughly the order to try them: more data or augmentation; AdamW with weight decay around 0.05 to 0.1; early stopping on a validation set; dropout of 0.1 to 0.3 in the widest layers; label smoothing of 0.1 for classification. Change one at a time, with two seeds, and keep a log of what helped.
:::

## In the lab

You will implement inverted dropout with its backward pass, Adam with L2 and AdamW side by side (and test the difference the check above describes), label-smoothed cross-entropy with its gradient and finite optimum, patience-based early stopping, and mixup.
