## The bitter lesson

Sutton's 2019 essay "The Bitter Lesson" draws a conclusion from seventy years of AI research: methods that exploit ever more computation, chiefly search and learning, eventually beat methods that encode human knowledge, and by a large margin. Chess, Go, speech recognition and computer vision all followed this pattern. The last decade of deep learning made it quantitative. Loss falls **predictably** as models, data and compute grow, following power laws over many orders of magnitude. That predictability is why organisations spend hundreds of millions of dollars on a single training run: they can forecast the result from small experiments.

## Counting compute

For a dense transformer with $N$ parameters trained on $D$ tokens, training costs about
$$C\approx6ND\ \text{floating-point operations}.$$
The forward pass costs about $2N$ per token (one multiply and one add per parameter), and the backward pass about twice that, since it computes gradients with respect to both activations and weights. Training a 70-billion-parameter model on 1.4 trillion tokens takes about $5.9\times10^{23}$ FLOPs. A modern accelerator sustains perhaps $4\times10^{14}$ useful FLOP/s, so that is about 47 accelerator-years: spread over a few thousand chips, a matter of weeks once communication and failures are accounted for. (This approximation ignores attention's cost, which matters for long contexts.)

## Scaling laws

**Kaplan et al. (2020)** trained hundreds of language models and found that test loss follows power laws in each resource when the others are not limiting:
$$L(N)\approx\Big(\frac{N_c}N\Big)^{\alpha_N},\qquad L(D)\approx\Big(\frac{D_c}D\Big)^{\alpha_D},\qquad L(C)\approx\Big(\frac{C_c}C\Big)^{\alpha_C},$$
with small exponents (around 0.05 to 0.1 for $N$ and $D$ in their parameterisation). Architecture details such as depth versus width mattered little at fixed $N$. Hestness et al. (2017) had seen similar power laws across translation, speech and vision.

**Hoffmann et al. (2022)**, the "Chinchilla" paper, fitted a joint form with an irreducible term,
$$L(N, D) = E + \frac A{N^\alpha} + \frac B{D^\beta},$$
and asked: for a fixed compute budget $C = 6ND$, how should it be split? The proof exercise shows the optimum balances the marginal returns, giving $N_{\text{opt}}\propto C^{\beta/(\alpha+\beta)}$. With their estimates ($\alpha\approx0.34$, $\beta\approx0.28$), and two other fitting methods, they concluded that parameters and tokens should grow roughly **equally**, about **20 tokens per parameter**. Many earlier models were badly undertrained: the 280-billion-parameter Gopher was beaten by the 70-billion-parameter Chinchilla trained on four times as many tokens with the same compute.

:::check Why does $E$ matter when fitting a scaling law?
$E$ estimates the entropy of the data itself: the loss of a perfect model, which no scale can beat. Fitting a pure power law to losses that are approaching $E$ makes the curve look flatter than it is, so the fitted exponent is badly underestimated. The lab demonstrates this, then fits $E$ explicitly.
:::

:::pitfall Scaling-law fits are fragile
Kaplan et al.'s recommendation to grow parameters much faster than data came largely from using one learning-rate schedule length for every run, which undertrained the runs with more data. Besiroglu et al. (2024) tried to replicate Chinchilla's third fitting method from its published data and found the reported parameters inconsistent with it, though their corrected fit supports the 20-tokens rule. Exponents depend on data, architecture, tokenizer and fitting procedure. Treat any published constants as estimates with wide error bars.
:::

## Beyond compute-optimal

Compute-optimal training minimises the cost of *training* to a given loss. But a model that will serve billions of requests should be cheaper to *run*, which means smaller. Llama 3's 8-billion-parameter model was trained on about 15 trillion tokens, roughly 1,900 tokens per parameter, nearly a hundred times past the Chinchilla ratio, and kept improving. Data, not compute, is increasingly the binding constraint: estimates of the stock of high-quality public text suggest it may be exhausted within a few years at current growth rates, which drives work on data filtering, synthetic data and repeated epochs (Muennighoff et al., 2023, found up to about four epochs are nearly as good as fresh data).

## Batch size and the gradient noise scale

How large can the batch be before it stops helping? McCandlish et al. (2018) modelled each SGD step as making progress proportional to the true gradient minus a noise penalty. The key quantity is the **gradient noise scale**
$$B_{\text{simple}} = \frac{\operatorname{tr}(\Sigma)}{\|G\|^2},$$
where $G$ is the true gradient and $\Sigma$ the covariance of per-example gradients. Below roughly $B_{\text{simple}}$, doubling the batch nearly halves the number of steps; well above it, larger batches waste compute. The noise scale grows as the loss falls (gradients shrink while noise doesn't), which is why large runs often increase the batch size during training.

## The loss landscape

What do these optimisation problems look like? Li et al. (2018) plotted loss along random, filter-normalised directions: residual networks have smooth, nearly convex-looking basins, while deep plain networks are chaotic. Full-batch gradient descent on neural networks shows the **edge of stability** phenomenon (Cohen et al., 2021): the sharpness of the loss rises until it reaches $2/\eta$, the stability limit of gradient descent, and then hovers there, while the loss still decreases. Classical optimisation theory, which assumes a step well below that limit, doesn't describe what actually happens.

:::example Predicting a big run from small ones
GPT-4's technical report (OpenAI, 2023) showed the final loss of the full model predicted accurately by a power law fitted to runs using up to 10,000 times less compute. Predicting specific *capabilities* is harder. Benchmark scores can jump abruptly with scale, although Schaeffer et al. (2023) argue that many apparent "emergent" jumps are artefacts of discontinuous metrics such as exact-match accuracy, and vanish under smoother ones.
:::

## In the lab

You will compute training FLOPs, fit power laws in log-log space with and without an irreducible floor, derive compute-optimal model and data sizes and check them numerically, and estimate the gradient noise scale from per-example gradients.
