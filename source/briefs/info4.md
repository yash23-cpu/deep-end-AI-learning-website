## Channels and capacity

A **discrete memoryless channel** takes an input symbol $x$ and produces an output $y$ with probability $W(y\mid x)$, independently for each use. Shannon's second question was: how many bits per channel use can be sent *reliably*, with error probability as small as we like?

For a given input distribution $p(x)$, each use conveys $I(X; Y)$ bits about the input. The **capacity** is the best that the sender can arrange:
$$C = \max_{p(x)}I(X; Y).$$
$I(X; Y)$ is concave in $p(x)$ for a fixed channel, so this is a convex optimisation problem with a unique optimal value.

**Two channels to know by heart.**

- **Binary symmetric channel** (BSC) with crossover probability $p$: each bit is flipped with probability $p$. Then $I(X; Y) = H(Y) - H(Y\mid X) = H(Y) - h(p)\le1 - h(p)$, with equality for a uniform input. So $C = 1 - h(p)$. At $p = 0.11$, capacity is half a bit per use; at $p = 0.5$, it is zero.
- **Binary erasure channel** (BEC) with erasure probability $e$: each bit arrives intact or is replaced by a symbol "?" that says it was lost. Erased bits carry nothing and the rest carry everything, so $C = 1 - e$. Erasures are much less harmful than flips at the same rate, because the receiver *knows* which bits are missing.

## The noisy-channel coding theorem

**Theorem (Shannon, 1948).** For every rate $R < C$ there exist codes that send $R$ bits per channel use with error probability tending to zero as the block length grows. For $R > C$, the error probability is bounded away from zero for every code.

The achievability proof is famous for its audacity: choose the codebook **at random**. Draw $2^{nR}$ codewords of length $n$ independently from the capacity-achieving distribution. For a long block, the received sequence is, with high probability, *jointly typical* with the codeword sent, and with high probability it is jointly typical with no other codeword, provided $R < I(X; Y)$, because a random wrong codeword is jointly typical with probability about $2^{-nI(X;Y)}$. Averaged over random codebooks the error is small, so some fixed codebook does at least as well. It took nearly 50 years to find *practical* codes near capacity: turbo codes (1993), the rediscovery of low-density parity-check codes, and polar codes (Arıkan, 2009), which are now in 5G phones.

:::example How much redundancy does a noisy bit need?
On a BSC with $p = 0.11$, capacity is $1 - h(0.11)\approx0.5$. So for every useful bit you must send at least two channel bits, however clever your code. A simple repetition code (send each bit three times, decode by majority vote) has rate $1/3$ and still errs with probability $3p^2(1 - p) + p^3\approx0.034$. Shannon's theorem says rate $0.49$ with error probability as close to zero as you like is possible. The gap between those two is the whole field of coding theory.
:::

## The data-processing inequality

If $X\to Y\to Z$ form a Markov chain ($Z$ depends on $X$ only through $Y$), then
$$I(X; Z)\le I(X; Y).$$
*Proof.* Expand $I(X; Y, Z)$ with the chain rule for mutual information in two ways:
$$I(X; Y, Z) = I(X; Z) + I(X; Y\mid Z) = I(X; Y) + I(X; Z\mid Y).$$
The Markov property makes $X$ and $Z$ conditionally independent given $Y$, so $I(X; Z\mid Y) = 0$. Since $I(X; Y\mid Z)\ge0$, we get $I(X; Z)\le I(X; Y)$. ∎

**No processing can create information.** Every layer of a neural network is a function of the previous one, so the representations form a Markov chain $X\to h_1\to h_2\to\cdots\to\hat Y$, and $I(X; h_1)\ge I(X; h_2)\ge\cdots$. The network can discard irrelevant information about the input, but it can never recover information an earlier layer lost. The same inequality says that a reward model cannot know more about human preferences than the comparisons it was trained on, and that preprocessing (cropping, downsampling, tokenising) can only remove information.

:::pitfall The information bottleneck debate
Tishby and Zaslavsky (2015) proposed that deep networks learn by first fitting, then *compressing* their representations, reducing $I(X; h)$ while preserving $I(h; Y)$. Saxe et al. (2018) showed that the apparent compression depended on the activation function and on how mutual information was estimated: for deterministic networks with continuous activations, $I(X; h)$ is infinite or trivially determined, and binning-based estimates measure the binning more than the network. The lesson is the one from module 1: estimating information about continuous, high-dimensional variables is treacherous, and conclusions built on such estimates need scrutiny.
:::

## Fano's inequality: the limit of prediction

Suppose you estimate $X$ (which takes $K$ values) from an observation $Y$, using any estimator $\hat X = g(Y)$, and let $P_e = \Pr[\hat X\ne X]$. **Fano's inequality** says
$$H(X\mid Y)\le h(P_e) + P_e\log_2(K - 1).$$
*Intuition.* To specify $X$ given $Y$, first say whether the guess was right ($h(P_e)$ bits). If it was wrong, which happens with probability $P_e$, say which of the remaining $K - 1$ values it was (at most $\log_2(K - 1)$ bits).

Rearranged, Fano gives a **lower bound on the error of every possible classifier**: if the features carry little information about the label, no model, however large, can be accurate. Weakening $h(P_e)\le1$ gives the convenient form $P_e\ge\frac{H(X\mid Y) - 1}{\log_2(K - 1)}$. Fano's inequality is also the main tool for proving *minimax lower bounds* in statistics and learning theory: showing that no estimator can beat a certain error rate from $n$ samples.

:::check A 10-class problem has $H(X\mid Y) = \log_210$: the features are independent of the label. What error does Fano's bound give, and is it achievable?
Solving $h(P_e) + P_e\log_29 = \log_210$ gives $P_e = 0.9$, and guessing any fixed class achieves exactly that. With no information, you can't beat chance.
:::

## Computing capacity: Blahut–Arimoto

For most channels the maximisation over $p(x)$ has no closed form. The **Blahut–Arimoto algorithm** (1972) solves it by alternating maximisation. Starting from the uniform input distribution, repeat:
$$p(y) = \sum_xp(x)W(y\mid x),\qquad D(x) = \sum_yW(y\mid x)\log_2\frac{W(y\mid x)}{p(y)},\qquad p(x)\leftarrow\frac{p(x)\,2^{D(x)}}{\sum_{x'}p(x')\,2^{D(x')}}.$$
Here $D(x)$ is the KL divergence between the output distribution for input $x$ and the overall output distribution: how distinguishable $x$ is. Inputs that are more distinguishable get more weight. The iteration increases $I(X; Y)$ monotonically and converges to $C$. At the optimum every input in use has $D(x) = C$, so no input is better than any other on the margin. The same alternating structure reappears in the expectation–maximisation algorithm and in rate–distortion theory, the theory of *lossy* compression that underlies image and audio codecs.

## In the lab

You will implement mutual information through a channel, Blahut–Arimoto (checked against the BSC, BEC and a Z-channel, whose optimal input is not uniform), the data-processing inequality on random chains of channels, and the tight form of Fano's bound by bisection.
