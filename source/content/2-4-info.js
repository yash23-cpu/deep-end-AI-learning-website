DE.course({
id:"info",code:"DE 204",zone:2,order:4,title:"Information Theory",
tagline:"Entropy, coding and compression, KL divergence and cross-entropy, channels and their limits, maximum entropy and contrastive learning.",
modeled:[["MIT 6.441 Information Theory","https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/"],["Cambridge Information Theory, Pattern Recognition and Neural Networks (David MacKay)","https://www.inference.org.uk/itila/book.html"]],
texts:[["Cover and Thomas, Elements of Information Theory, 2nd ed. (Wiley)","https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X"],["David MacKay, Information Theory, Inference, and Learning Algorithms (free)","https://www.inference.org.uk/itila/book.html"],["Polyanskiy and Wu, Information Theory: From Coding to Learning (free draft)","https://people.lids.mit.edu/yp/homepage/data/itbook-export.pdf"]],
prereq:["prob"],
intro:md`Every language model is trained to minimise a cross-entropy, evaluated by its perplexity, and, in a precise sense, is a compressor. Information theory is the mathematics behind those words. This course builds it from Shannon's definitions: entropy and mutual information, the limits of lossless compression and the codes that reach them, KL divergence and why maximum likelihood minimises it, the capacity of noisy channels and the inequalities that limit what any learner can know, and the maximum-entropy principle that produces exponential families, the softmax and the contrastive losses behind CLIP.

It follows Cover and Thomas and MacKay, with every topic tied to machine learning: decision-tree splits, tokenisers, perplexity, label smoothing, forward and reverse KL in variational inference and RLHF, the information bottleneck debate, and InfoNCE.

**Format.** Five modules, each with a lab: entropy and estimation bias, Huffman coding and byte-pair encoding, KL and perplexity, channel capacity by Blahut–Arimoto, and maximum entropy with the InfoNCE bound.`,
modules:[
{id:"info1",title:"Entropy, conditional entropy and mutual information",
brief:md`
## Why information theory sits under machine learning

In 1948 Claude Shannon asked how much a message can be compressed and how fast it can be sent through a noisy wire. His answers created a quantity, **entropy**, that turned out to be the native currency of machine learning. The loss that trains every language model is a cross-entropy. Decision trees split on information gain. Variational autoencoders, diffusion models and reinforcement learning from human feedback all carry a KL divergence term. Contrastive learning maximises a bound on mutual information. Perplexity, bits per byte and compression ratios are how language models are compared. This course gives you the definitions, the theorems behind them, and the practical habits (log bases, estimation bias, numerical stability) needed to use them correctly.

## Surprise and entropy

Suppose an event of probability $p$ happens. How surprised should you be? We want a measure $s(p)$ that is non-negative, decreasing in $p$ (rare events are more surprising), zero for certain events, and **additive for independent events**: $s(pq) = s(p) + s(q)$. Up to the choice of unit, the only continuous function with these properties is
$$s(p) = -\log p.$$
With $\log_2$ the unit is the **bit**; with the natural log it is the **nat** ($1\text{ nat} = 1/\ln2\approx1.443$ bits). The **entropy** of a discrete random variable $X$ with distribution $p$ is its expected surprise:
$$H(X) = -\sum_xp(x)\log p(x) = \mathbb E[-\log p(X)],$$
with the convention $0\log0 = 0$ (justified by $\lim_{p\to0}p\log p = 0$).

**Properties.** For $X$ taking $K$ values:

1. $H(X)\ge0$, with equality if and only if $X$ is deterministic.
2. $H(X)\le\log K$, with equality if and only if $X$ is uniform. (A proof via Jensen's inequality is one of this module's exercises; module 3 gives a second proof via KL.)
3. $H$ is concave in $p$: mixing distributions increases uncertainty.

The binary entropy function $h(p) = -p\log_2p - (1-p)\log_2(1-p)$ is the entropy of a coin with bias $p$. It is 1 bit at $p = \frac12$ and falls to 0 at either end. Memorise a few values: $h(0.1)\approx0.469$, $h(0.11)\approx0.500$, $h(0.25)\approx0.811$.

:::example Entropy of English, and of a tokeniser's output
If the 26 letters and the space were uniform, English would carry $\log_227\approx4.75$ bits per character. Letter frequencies alone bring that down to about 4.1. Shannon's 1951 guessing experiments, where people predicted the next letter of a text, suggested about **1 bit per character** once long context is used. Modern language models measure the same thing: a model achieving a loss of $L$ nats per token, with an average of $c$ characters per token, compresses text to $L/(c\ln2)$ bits per character. That's the sense in which a better language model *is* a better compressor, and why some papers report results in bits per byte.
:::

## Joint and conditional entropy

For a pair $(X, Y)$ with joint distribution $p(x, y)$, the **joint entropy** is $H(X, Y) = -\sum_{x,y}p(x, y)\log p(x, y)$. The **conditional entropy** is the average remaining uncertainty in $Y$ once $X$ is known:
$$H(Y\mid X) = \sum_xp(x)H(Y\mid X = x) = -\sum_{x,y}p(x, y)\log p(y\mid x).$$
Taking expectations of $\log p(x, y) = \log p(x) + \log p(y\mid x)$ gives the **chain rule**
$$H(X, Y) = H(X) + H(Y\mid X),$$
and more generally $H(X_1, \ldots, X_n) = \sum_iH(X_i\mid X_1, \ldots, X_{i-1})$. That is precisely how an autoregressive language model factorises the uncertainty of a sequence: one conditional distribution per token.

**Conditioning reduces entropy on average:** $H(Y\mid X)\le H(Y)$, with equality if and only if $X$ and $Y$ are independent. Note *on average*. For a particular value $x$, $H(Y\mid X = x)$ can exceed $H(Y)$: learning a surprising fact can make you less certain.

## Mutual information

The **mutual information** is the reduction in uncertainty about one variable from observing the other:
$$I(X; Y) = H(Y) - H(Y\mid X) = H(X) - H(X\mid Y) = H(X) + H(Y) - H(X, Y).$$
It is symmetric, non-negative, and zero if and only if $X$ and $Y$ are independent. Equivalently,
$$I(X; Y) = \sum_{x,y}p(x, y)\log\frac{p(x, y)}{p(x)p(y)},$$
the KL divergence (module 3) between the joint distribution and the product of its marginals: a measure of how far the pair is from independence. Unlike correlation, it detects *any* dependence. If $X$ is uniform on $\{-1, 0, 1\}$ and $Y = X^2$, the correlation is zero but $I(X; Y) = H(Y) = h(1/3)\approx0.918$ bits.

:::example A noisy copy
Let $X$ be a fair bit and let $Y$ equal $X$ with probability $0.9$ and $1 - X$ otherwise. Then $Y$ is also a fair bit, so $H(Y) = 1$. Given $X$, $Y$ is a coin with bias $0.1$, so $H(Y\mid X) = h(0.1)\approx0.469$. Therefore $I(X; Y)\approx1 - 0.469 = 0.531$ bits. Ten percent noise destroys almost half the information, which is why error-correcting codes (module 4) are so valuable.
:::

:::check In a decision tree, a split on feature $A$ has information gain $H(Y) - H(Y\mid A)$. What is this in the language of this module?
It is exactly the mutual information $I(Y; A)$ between the label and the feature, estimated on the training data at that node. ID3 and C4.5 choose the split with the largest estimated mutual information (C4.5 normalises it, because features with many values get inflated gains, for the reason in the next section).
:::

## Estimating information from data

In practice you rarely know $p$. The **plug-in estimator** replaces it with empirical frequencies. It is biased: the empirical distribution of $N$ samples looks less uniform than the truth (some values are missed or over-represented by chance), so plug-in entropy is biased **downwards** and plug-in mutual information **upwards**. For two independent variables with $K$ and $L$ values, the plug-in mutual information has expected value about
$$\frac{(K - 1)(L - 1)}{2N\ln2}\text{ bits}$$
instead of zero. With $K = L = 10$ and $N = 50$, that is about 1.2 bits of entirely spurious information. You will reproduce this in the lab.

:::pitfall Spurious information in small samples
High-cardinality features look informative on small datasets. This is why decision trees overfit on ID-like features, why naive mutual-information feature selection needs a permutation test (shuffle one variable to estimate the bias), and why estimating mutual information between neural network activations, which are continuous and high-dimensional, is far harder than papers sometimes make it look. Bias corrections (Miller–Madow), permutation baselines, and variational bounds (module 5) are the standard tools.
:::

:::check Is $H(X\mid Y) = H(Y\mid X)$ in general?
No. $H(X\mid Y) - H(Y\mid X) = H(X) - H(Y)$ by the chain rule applied both ways, so they are equal only when $H(X) = H(Y)$. If $Y = f(X)$ for a non-injective $f$, then $H(Y\mid X) = 0$ but $H(X\mid Y) > 0$.
:::

## In the lab

You will implement entropy, conditional entropy and mutual information from a joint probability table, check them against the worked example in Cover and Thomas (section 2.2), verify the identities above on random tables, and measure the plug-in estimator's bias on small and large samples.
`,
read:[
{min:300,t:"Cover and Thomas, Elements of Information Theory, 2nd ed., ch. 2 (sections 2.1–2.6 and 2.8)",u:"https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X",req:true,note:"Entropy, joint and conditional entropy, relative entropy, mutual information, the chain rules and Jensen's inequality. Do problems 2.1, 2.2 and 2.6."},
{min:180,t:"David MacKay, Information Theory, Inference, and Learning Algorithms, ch. 2 and ch. 8 (free online)",u:"https://www.inference.org.uk/itila/book.html",req:true,note:"Probability, entropy and dependent random variables, with MacKay's characteristically vivid examples."},
{min:90,t:"Shannon, A Mathematical Theory of Communication (1948), part I",u:"https://doi.org/10.1002/j.1538-7305.1948.tb01338.x",req:false,note:"Read the founding paper itself. Section 6 derives entropy from three axioms."},
{min:60,t:"Kevin Murphy, Probabilistic Machine Learning: An Introduction, ch. 6 (information theory)",u:"https://probml.github.io/pml-book/book1.html",req:false,note:"A compact machine-learning-oriented summary, including the estimation problems."}],
ex:[
{t:"num",q:md`What is the entropy, in bits, of the distribution $(\tfrac12, \tfrac14, \tfrac18, \tfrac18)$?`,a:1.75,tol:1e-9,why:md`$\tfrac12\cdot1 + \tfrac14\cdot2 + 2\cdot\tfrac18\cdot3 = 1.75$ bits.`},
{t:"num",q:md`$X$ is a fair bit, and $Y$ equals $X$ flipped with probability $0.3$. What is $I(X; Y)$ in bits? (4 decimal places)`,a:0.118709,tol:2e-4,why:md`$Y$ is also a fair bit, so $I = H(Y) - H(Y\mid X) = 1 - h(0.3)\approx1 - 0.8813 = 0.1187$.`},
{t:"mc",q:md`$H(X\mid Y) = 0$. What follows?`,o:[md`$X$ is a function of $Y$`,md`$X$ and $Y$ are independent`,md`$Y$ is a function of $X$`,md`$H(X) = 0$`],a:0,why:md`Zero conditional entropy means that for each value of $Y$ there is no uncertainty left about $X$, so $X = g(Y)$ almost surely. $Y$ need not be a function of $X$.`},
{t:"multi",q:md`Which statements are true for all discrete random variables? Select all that apply.`,o:[md`$H(X, Y) = H(X) + H(Y\mid X)$`,md`$I(X; Y) = I(Y; X)$`,md`$H(Y\mid X = x)\le H(Y)$ for every value $x$`,md`$H(X, Y)\le H(X) + H(Y)$`,md`$I(X; Y)$ can be negative when $X$ and $Y$ are anti-correlated`],a:[0,1,3],why:md`Conditioning reduces entropy only on average: a particular observation can increase uncertainty. Mutual information is a KL divergence and is never negative, whatever the sign of the correlation.`},
{t:"num",q:md`What is the entropy of a fair six-sided die, in bits? (3 decimal places)`,a:2.58496,tol:5e-4,why:md`$\log_26\approx2.585$ bits.`},
{t:"proof",q:md`Let $X$ take at most $K$ values. Prove that $H(X)\le\log K$, with equality if and only if $X$ is uniform on $K$ values.`,sol:md`Let $p$ be the distribution of $X$ and $S$ its support, with $|S|\le K$. Then
$$H(X) = \sum_{x\in S}p(x)\log\frac1{p(x)} = \mathbb E\Big[\log\frac1{p(X)}\Big]\le\log\mathbb E\Big[\frac1{p(X)}\Big] = \log\sum_{x\in S}p(x)\frac1{p(x)} = \log|S|\le\log K,$$
where the inequality is Jensen's, since $\log$ is concave. Equality in Jensen requires $1/p(X)$ to be constant on $S$, so $p$ is uniform on $S$, and equality in the last step requires $|S| = K$. Hence equality holds exactly when $X$ is uniform on $K$ values. ∎`}
],
lab:{title:"Lab: entropy, mutual information and estimation bias",pkgs:["numpy"],
prompt:md`All quantities are in **bits**. Joint distributions are 2-D arrays \`P[x, y]\`, with rows indexing $X$ and columns indexing $Y$.

1. \`entropy(p)\`: the entropy of any array of probabilities (flatten it first), with $0\log0 = 0$.
2. \`cond_entropy(P)\`: $H(Y\mid X)$, using the chain rule.
3. \`mutual_info(P)\`: $I(X; Y)$.
4. \`plugin_mi(xs, ys)\`: the plug-in estimate of $I(X; Y)$ from paired samples of discrete values (build the empirical joint table with \`np.unique(..., return_inverse=True)\`).

The tests check the Cover and Thomas example (section 2.2), several identities on random tables, and the size of the plug-in estimator's bias on 50 samples versus 200,000.`,
starter:md`import numpy as np

def entropy(p):
    pass

def cond_entropy(P):
    pass

def mutual_info(P):
    pass

def plugin_mi(xs, ys):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(1)
assert abs(entropy([0.5, 0.5]) - 1) < 1e-12, "a fair coin has 1 bit of entropy"
assert abs(entropy([1, 0, 0])) < 1e-12, "0 log 0 must be treated as 0"
assert abs(entropy(np.ones(8) / 8) - 3) < 1e-12
# Cover and Thomas, example 2.2.1, printed with rows y and columns x; transpose so rows are x
P = np.array([[1/8, 1/16, 1/32, 1/32], [1/16, 1/8, 1/32, 1/32], [1/16, 1/16, 1/16, 1/16], [1/4, 0, 0, 0]]).T
assert abs(entropy(P) - 27/8) < 1e-12, "joint entropy of the Cover and Thomas example is 27/8 bits"
assert abs(cond_entropy(P) - 13/8) < 1e-12, "H(Y|X) for the Cover and Thomas table is 13/8 bits"
assert abs(mutual_info(P) - 3/8) < 1e-12, "I(X;Y) for the Cover and Thomas table is 3/8 bits"
for _ in range(20):
    Q = rng.random((3, 4)); Q /= Q.sum()
    I = mutual_info(Q)
    assert I >= -1e-12, "mutual information is non-negative"
    assert abs(I - (entropy(Q.sum(1)) - cond_entropy(Q.T))) < 1e-9, "I(X;Y) = H(X) - H(X|Y)"
    indep = np.outer(Q.sum(1), Q.sum(0))
    assert abs(mutual_info(indep)) < 1e-9, "independent variables have zero mutual information"
x = rng.integers(0, 4, 200000)
assert abs(plugin_mi(x, x) - 2) < 0.01, "I(X;X) = H(X) = 2 bits for a uniform 4-valued X"
a = rng.integers(0, 10, 50); b = rng.integers(0, 10, 50)
small = plugin_mi(a, b)
assert small > 0.5, "the plug-in estimate on 50 independent samples is badly biased upwards (see the briefing)"
big = plugin_mi(rng.integers(0, 10, 200000), rng.integers(0, 10, 200000))
assert big < 0.01, "with lots of data the bias shrinks"
print("all good")
`,
solution:md`import numpy as np

def entropy(p):
    p = np.asarray(p, dtype=float).ravel()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def cond_entropy(P):
    P = np.asarray(P, dtype=float)
    return entropy(P) - entropy(P.sum(axis=1))

def mutual_info(P):
    P = np.asarray(P, dtype=float)
    return entropy(P.sum(axis=1)) + entropy(P.sum(axis=0)) - entropy(P)

def plugin_mi(xs, ys):
    xs, ys = np.asarray(xs), np.asarray(ys)
    _, xi = np.unique(xs, return_inverse=True)
    _, yi = np.unique(ys, return_inverse=True)
    P = np.zeros((xi.max() + 1, yi.max() + 1))
    np.add.at(P, (xi, yi), 1)
    return mutual_info(P / P.sum())
`}},
{id:"info2",title:"Source coding: Kraft, Huffman, and tokenisation",
brief:md`
## Codes and the Kraft inequality

A **code** maps each symbol $x$ of a source to a binary codeword $c(x)$. To decode a stream of concatenated codewords without separators, we want a **prefix code**: no codeword is a prefix of another. Then a decoder reading bits left to right knows exactly when a codeword ends. Prefix codes are the leaves of a binary tree, with each codeword the path from the root.

**Kraft's inequality.** Codeword lengths $\ell_1, \ldots, \ell_K$ are achievable by a prefix code if and only if
$$\sum_i2^{-\ell_i}\le1.$$
*Why.* Think of each codeword of length $\ell$ as claiming the interval of binary numbers that start with it, which has width $2^{-\ell}$ in $[0, 1)$. Prefix-freeness says the intervals are disjoint, so their widths sum to at most 1. Conversely, sort the lengths in increasing order and assign intervals left to right; they always fit. (McMillan showed that the same inequality holds for every *uniquely decodable* code, so restricting to prefix codes loses nothing.)

## The source coding theorem

What is the shortest possible expected length $L = \sum_ip_i\ell_i$? Minimise $L$ subject to Kraft. Relax the integer constraint and use a Lagrange multiplier: the optimum is $\ell_i = -\log_2p_i$, giving $L = H(X)$. Since lengths must be integers, take the **Shannon code** $\ell_i = \lceil-\log_2p_i\rceil$, which still satisfies Kraft ($\sum2^{-\lceil-\log p_i\rceil}\le\sum p_i = 1$) and costs less than one extra bit. So the optimal expected length $L^\ast$ satisfies
$$H(X)\le L^\ast < H(X) + 1.$$
The lower bound holds for every uniquely decodable code: $L - H = \sum_ip_i\log_2\frac{p_i}{2^{-\ell_i}}\ge0$ by Gibbs' inequality (module 3) together with Kraft. By coding blocks of $n$ symbols at once, the overhead of one bit is spread over $n$ symbols, so the achievable rate per symbol approaches $H(X)$. **Entropy is the limit of lossless compression.** This is Shannon's first theorem.

## Huffman coding

Huffman (1952, as a student term paper) found the optimal prefix code exactly: repeatedly merge the two least probable symbols into a single node with their combined probability, until one node remains. The codewords are the paths in the resulting tree.

*Why it is optimal (sketch).* In some optimal code, the two least probable symbols have the longest codewords, and we can rearrange them to be siblings at the deepest level. Merging them into one symbol reduces the expected length by exactly their combined probability, whatever code is used for the rest, so an optimal code for the merged problem gives an optimal code for the original. Induction finishes the proof.

:::example Huffman by hand
Probabilities $(0.4, 0.2, 0.2, 0.1, 0.1)$. Merge $0.1 + 0.1 = 0.2$. Now we have $(0.4, 0.2, 0.2, 0.2)$; merge two of the 0.2s into 0.4, giving $(0.4, 0.4, 0.2)$. Merge $0.2 + 0.4 = 0.6$, then $0.6 + 0.4 = 1$. If the last 0.2 joins the node built from the two original 0.2s, the lengths are $(1, 3, 3, 3, 3)$ and the expected length is $0.4\cdot1 + (0.2 + 0.2 + 0.1 + 0.1)\cdot3 = 2.2$ bits. If it joins the original 0.4 instead, the lengths are $(2, 2, 2, 3, 3)$, and the expected length is $0.8 + 0.4 + 0.4 + 0.3 + 0.3 = 2.2$ bits again. Ties change the code but not its expected length. The entropy is about $2.122$ bits.
:::

:::pitfall A whole bit per symbol is a lot when one symbol dominates
If one symbol has probability 0.99, the entropy is about 0.08 bits, but every prefix code needs at least 1 bit per symbol. Huffman is optimal among *symbol-by-symbol* codes and still wastes over 90%. **Arithmetic coding** fixes this by encoding the whole message as one number: it narrows an interval in $[0, 1)$ by the probability of each symbol in turn and outputs about $-\log_2p(\text{message}) + 2$ bits in total. It works with any sequential probability model, including one that changes as it reads.
:::

## Compression is prediction

Arithmetic coding makes the link between modelling and compression exact: a model that assigns probability $q(x_t\mid x_{<t})$ to each symbol compresses a message to about $\sum_t-\log_2q(x_t\mid x_{<t})$ bits, which is the model's cross-entropy loss on that message measured in bits. Every improvement in a language model's loss is an improvement in a compressor, and vice versa. Delétang et al. (2023) showed that large language models, used this way, compress images and audio better than PNG and FLAC, despite being trained only on text. The *minimum description length* principle turns this into a philosophy of learning: the best model is the one that gives the shortest total description of the data and the model.

:::check A model assigns probability $1/8$ to each of the 4 characters of a message, and $1/2$ to the end-of-message symbol. About how many bits does arithmetic coding need?
About $4\times3 + 1 = 13$ bits, plus a constant overhead of about 2 bits. Each character costs $-\log_2(1/8) = 3$ bits.
:::

## Tokenisation as compression: byte-pair encoding

Language models don't read characters; they read **tokens** produced by a tokeniser, and the most common algorithm is **byte-pair encoding** (BPE). It began as a data compression algorithm (Gage, 1994) and was adapted for neural machine translation by Sennrich, Haddow and Birch (2016):

1. Start with each word as a sequence of characters, plus an end-of-word marker.
2. Count every adjacent pair of symbols across the corpus, weighted by word frequency.
3. Merge the most frequent pair into a new symbol, everywhere, and record the merge.
4. Repeat until the vocabulary reaches the desired size.

To tokenise new text, apply the recorded merges in order. Frequent words become single tokens, and rare words are spelled out of common pieces, so there are no unknown words. GPT-2 and its successors run BPE on bytes rather than characters, so any string at all can be encoded.

:::example The first merges on a toy corpus
On Sennrich et al.'s example (low ×5, lower ×2, newest ×6, widest ×3), the pairs (e, s), (s, t) and (t, end) each occur 9 times. Breaking ties alphabetically, BPE merges e+s, then es+t, then est+end, giving the suffix token \`est</w>\`. Then l+o and lo+w (7 times each) build low. The unseen word lowest is then tokenised as \`low\` + \`est</w>\`: the model can understand a word it never saw, from its parts.
:::

Tokenisation has real consequences. Numbers split into arbitrary chunks make arithmetic harder for models. Languages under-represented in the tokeniser's training data need several times more tokens for the same content, so they cost more and fit less into the context window. And a model cannot easily count letters in a word it sees as one token.

## In the lab

You will implement Huffman coding (checked for optimality against every possible set of prefix-code lengths on small alphabets, and against the bound $H\le L < H + 1$), a decoder, and BPE training and application, reproducing Sennrich et al.'s first merges.
`,
read:[
{min:300,t:"Cover and Thomas, Elements of Information Theory, 2nd ed., ch. 5 (sections 5.1–5.9) and section 13.3 (arithmetic coding)",u:"https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X",req:true,note:"Kraft and McMillan, optimal codes, Huffman's algorithm and its optimality proof. Do problems 5.4 and 5.12."},
{min:180,t:"David MacKay, Information Theory, Inference, and Learning Algorithms, ch. 5–6 (symbol codes, stream codes)",u:"https://www.inference.org.uk/itila/book.html",req:true,note:"Arithmetic coding explained as well as it ever has been."},
{min:60,t:"Sennrich, Haddow and Birch, Neural Machine Translation of Rare Words with Subword Units (2016)",u:"https://arxiv.org/abs/1508.07909",req:true,note:"The paper that brought byte-pair encoding to neural language processing."},
{min:60,t:"Delétang et al., Language Modeling Is Compression (2023)",u:"https://arxiv.org/abs/2309.10668",req:false,note:"Large language models used as arithmetic-coding compressors for text, images and audio."}],
ex:[
{t:"num",q:md`What is the expected codeword length of a Huffman code for probabilities $(0.4, 0.3, 0.2, 0.1)$?`,a:1.9,tol:1e-9,why:md`Merge $0.1 + 0.2 = 0.3$, then $0.3 + 0.3 = 0.6$, then $0.6 + 0.4$. The lengths are $(1, 2, 3, 3)$, so $L = 0.4 + 0.6 + 0.6 + 0.3 = 1.9$ bits, against an entropy of about 1.846.`},
{t:"mc",q:md`Is there a binary prefix code with codeword lengths $(1, 2, 2, 3)$?`,o:[md`No: $\tfrac12 + \tfrac14 + \tfrac14 + \tfrac18 > 1$ violates Kraft's inequality`,md`Yes: any lengths of at least 1 can be achieved`,md`Yes, but only if the code is not uniquely decodable`,md`It depends on the symbol probabilities`],a:0,why:md`The Kraft sum is $1.125 > 1$. By McMillan's theorem, no uniquely decodable code has these lengths either.`},
{t:"num",q:md`In a Shannon code, what is the length of the codeword for a symbol of probability $0.1$?`,a:4,tol:0,why:md`$\lceil-\log_20.1\rceil = \lceil3.32\rceil = 4$.`},
{t:"num",q:md`What is the entropy, in bits, of a source emitting one symbol with probability $0.99$ and another with probability $0.01$? (3 decimal places)`,a:0.080793,tol:5e-4,why:md`$h(0.01)\approx0.0808$ bits. A symbol-by-symbol code still needs 1 bit per symbol, which is why arithmetic coding or block coding is used for skewed sources.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The expected length of any uniquely decodable code is at least the entropy of the source","Huffman coding is optimal among symbol-by-symbol prefix codes","Byte-pair encoding was originally invented as a data compression algorithm","Perplexities of two language models with different tokenisers are directly comparable","Arithmetic coding can use a probability model that changes as it reads the message"],a:[0,1,2,4],why:md`Different tokenisers split the same text into different numbers of tokens, so per-token perplexities are not comparable; convert to bits per byte.`},
{t:"proof",q:md`Prove that the codeword lengths $\ell_1, \ldots, \ell_K$ of any binary prefix code satisfy $\sum_i2^{-\ell_i}\le1$.`,sol:md`Let $\ell_{\max} = \max_i\ell_i$ and consider the complete binary tree of depth $\ell_{\max}$. Each codeword is a node at depth $\ell_i$, and it has $2^{\ell_{\max} - \ell_i}$ descendants at depth $\ell_{\max}$ (counting itself if $\ell_i = \ell_{\max}$). Because no codeword is a prefix of another, no codeword is an ancestor of another, so these sets of descendants are disjoint. There are only $2^{\ell_{\max}}$ nodes at depth $\ell_{\max}$, so
$$\sum_i2^{\ell_{\max} - \ell_i}\le2^{\ell_{\max}}.$$
Dividing by $2^{\ell_{\max}}$ gives $\sum_i2^{-\ell_i}\le1$. ∎`}
],
lab:{title:"Lab: Huffman coding and byte-pair encoding",pkgs:[],
prompt:md`1. \`huffman(freqs)\`: \`freqs\` maps symbols to positive weights. Return a dict mapping each symbol to its codeword, a string of \`"0"\` and \`"1"\`. Use \`heapq\`, and give a single-symbol source the codeword \`"0"\`.
2. \`decode(bits, code)\`: decode a string of bits into the list of symbols.
3. \`bpe_train(word_counts, num_merges)\`: \`word_counts\` maps words to frequencies. Represent each word as a tuple of its characters followed by \`"</w>"\`. At each step, count adjacent pairs weighted by word frequency, merge the most frequent pair everywhere (**break ties by choosing the smallest pair in Python's tuple ordering**), and record it. Return the list of merges as \`(a, b)\` tuples.
4. \`bpe_apply(word, merges)\`: tokenise one word by applying the merges in order, returning a list of tokens.

The tests check Huffman's optimality against every possible set of prefix-code lengths on small alphabets, and reproduce the first merges of Sennrich et al.'s example.`,
starter:md`import heapq
from collections import Counter

def huffman(freqs):
    pass

def decode(bits, code):
    pass

def bpe_train(word_counts, num_merges):
    pass

def bpe_apply(word, merges):
    pass
`,
tests:md`import math, random, itertools
rng = random.Random(2)
def check_prefix_free(code):
    cs = list(code.values())
    for a in cs:
        for b in cs:
            assert a is b or not b.startswith(a), f"{a!r} is a prefix of {b!r}: not a prefix code"
def avg_len(p, code):
    return sum(p[s] * len(code[s]) for s in p)
p = {"a": .25, "b": .25, "c": .2, "d": .15, "e": .15}
code = huffman(p)
check_prefix_free(code)
assert abs(avg_len(p, code) - 2.3) < 1e-9, "Cover and Thomas example 5.6.1: expected length 2.3 bits"
dy = {"a": .5, "b": .25, "c": .125, "d": .125}
assert abs(avg_len(dy, huffman(dy)) - 1.75) < 1e-9, "for a dyadic distribution Huffman achieves the entropy exactly"
assert huffman({"x": 1.0}) == {"x": "0"} or len(huffman({"x": 1.0})["x"]) == 1, "a single symbol still needs one bit"
def best_possible(ws):
    n = len(ws); best = float("inf")
    for ls in itertools.product(range(1, n), repeat=n):
        if sum(2.0 ** -l for l in ls) <= 1 + 1e-12:
            best = min(best, sum(w * l for w, l in zip(ws, ls)))
    return best
for _ in range(25):
    n = rng.randint(2, 6)
    w = [rng.random() for _ in range(n)]; z = sum(w)
    q = {chr(97 + i): w[i] / z for i in range(n)}
    c = huffman(q)
    check_prefix_free(c)
    H = -sum(v * math.log2(v) for v in q.values())
    L = avg_len(q, c)
    assert H - 1e-9 <= L < H + 1, "expected length must satisfy H <= L < H + 1"
    assert abs(L - best_possible(list(q.values()))) < 1e-9, "Huffman must be optimal among all prefix codes"
    msg = [rng.choice(list(q)) for _ in range(50)]
    assert decode("".join(c[s] for s in msg), c) == msg, "decode must invert encoding"
corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
m = bpe_train(corpus, 5)
assert m == [("e", "s"), ("es", "t"), ("est", "</w>"), ("l", "o"), ("lo", "w")], f"first five merges of the Sennrich example are wrong: {m}"
m10 = bpe_train(corpus, 10)
assert m10[:5] == m, "training longer must extend, not change, the merge list"
assert bpe_apply("lowest", m10) == ["low", "est</w>"], "an unseen word should be built from learned subwords"
assert bpe_apply("newest", m10) == ["newest</w>"], "a frequent training word becomes a single token"
words = {"".join(rng.choice("abc") for _ in range(rng.randint(2, 7))): rng.randint(1, 9) for _ in range(40)}
ms = bpe_train(words, 30)
prev = sum(c * (len(w) + 1) for w, c in words.items())
for k in (5, 15, 30):
    tot = sum(c * len(bpe_apply(w, ms[:k])) for w, c in words.items())
    assert tot < prev, "each batch of merges must shorten the encoded corpus"
    prev = tot
print("all good")
`,
solution:md`import heapq
from collections import Counter

def huffman(freqs):
    if len(freqs) == 1:
        return {s: "0" for s in freqs}
    heap = [(w, i, {s: ""}) for i, (s, w) in enumerate(freqs.items())]
    heapq.heapify(heap)
    i = len(heap)
    while len(heap) > 1:
        w1, _, c1 = heapq.heappop(heap)
        w2, _, c2 = heapq.heappop(heap)
        merged = {s: "0" + c for s, c in c1.items()}
        merged.update({s: "1" + c for s, c in c2.items()})
        heapq.heappush(heap, (w1 + w2, i, merged))
        i += 1
    return heap[0][2]

def decode(bits, code):
    inv = {c: s for s, c in code.items()}
    out, cur = [], ""
    for b in bits:
        cur += b
        if cur in inv:
            out.append(inv[cur]); cur = ""
    assert cur == "", "trailing bits"
    return out

def bpe_train(word_counts, num_merges):
    vocab = {tuple(w) + ("</w>",): c for w, c in word_counts.items()}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for toks, c in vocab.items():
            for a, b in zip(toks, toks[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best)
        new = {}
        for toks, c in vocab.items():
            out, i = [], 0
            while i < len(toks):
                if i + 1 < len(toks) and (toks[i], toks[i + 1]) == best:
                    out.append(toks[i] + toks[i + 1]); i += 2
                else:
                    out.append(toks[i]); i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + c
        vocab = new
    return merges

def bpe_apply(word, merges):
    toks = list(word) + ["</w>"]
    for a, b in merges:
        out, i = [], 0
        while i < len(toks):
            if i + 1 < len(toks) and toks[i] == a and toks[i + 1] == b:
                out.append(a + b); i += 2
            else:
                out.append(toks[i]); i += 1
        toks = out
    return toks
`}},
{id:"info3",title:"KL divergence, cross-entropy and perplexity",
brief:md`
## Relative entropy

The **Kullback–Leibler divergence** (relative entropy) from $q$ to $p$ is
$$D_{\mathrm{KL}}(p\,\|\,q) = \sum_xp(x)\log\frac{p(x)}{q(x)} = \mathbb E_{x\sim p}\big[\log p(x) - \log q(x)\big].$$
Read it through coding: if data come from $p$ but you use a code optimised for $q$ (lengths $-\log q(x)$), you pay $D_{\mathrm{KL}}(p\,\|\,q)$ extra bits per symbol on average. It is infinite if $q(x) = 0$ somewhere $p(x) > 0$: you assigned no codeword to something that happens.

**Gibbs' inequality.** $D_{\mathrm{KL}}(p\,\|\,q)\ge0$, with equality if and only if $p = q$.

*Proof.* $-\log$ is strictly convex, so by Jensen's inequality,
$$D_{\mathrm{KL}}(p\,\|\,q) = \mathbb E_p\Big[-\log\frac{q(X)}{p(X)}\Big]\ge-\log\mathbb E_p\Big[\frac{q(X)}{p(X)}\Big] = -\log\sum_{x: p(x)>0}q(x)\ge-\log1 = 0.$$
Equality in Jensen needs $q/p$ to be constant on the support of $p$, and the last step needs $q$ to put all its mass there, which together force $p = q$. ∎

Almost every inequality in information theory follows from this one. For example, $H(X)\le\log K$ because $\log K - H(X) = D_{\mathrm{KL}}(p\,\|\,\text{uniform})\ge0$, and $I(X; Y)\ge0$ because mutual information is a KL divergence.

:::pitfall KL is not a distance
It is not symmetric, $D_{\mathrm{KL}}(p\,\|\,q)\ne D_{\mathrm{KL}}(q\,\|\,p)$ in general, and it violates the triangle inequality. For $p = (\frac12, \frac12)$ and $q = (\frac9{10}, \frac1{10})$, $D(p\,\|\,q)\approx0.737$ bits but $D(q\,\|\,p)\approx0.531$ bits. Which direction you minimise changes the answer, as the last section shows.
:::

## Cross-entropy and maximum likelihood

The **cross-entropy** of $q$ relative to $p$ is the expected code length when coding $p$-data with $q$'s code:
$$H(p, q) = -\sum_xp(x)\log q(x) = H(p) + D_{\mathrm{KL}}(p\,\|\,q).$$
Now let $p$ be the empirical distribution of a training set $x_1, \ldots, x_N$ and $q_\theta$ a model. Then
$$H(\hat p, q_\theta) = -\frac1N\sum_{i=1}^N\log q_\theta(x_i),$$
which is the average negative log-likelihood. Since $H(\hat p)$ doesn't depend on $\theta$, **maximum likelihood is minimisation of the KL divergence from the data distribution to the model.** The cross-entropy loss of a classifier is the same quantity with $\hat p$ the one-hot label distribution. The irreducible part of the loss is $H(p)$, the entropy of the data itself: no model can push the loss below it, which is one reason language-model loss curves flatten.

:::example Label smoothing in information terms
With label smoothing at level $\varepsilon$, the target for a $K$-class problem becomes $(1 - \varepsilon)$ on the true class and $\varepsilon/(K - 1)$ on each other class. The cross-entropy to this target is minimised by predicting exactly the smoothed distribution, so the model is told never to be more than $1 - \varepsilon$ confident. With $K = 1000$ and $\varepsilon = 0.1$, the best achievable loss is the entropy of the target, $h(0.1) + 0.1\log_2999\approx0.469 + 0.997\approx1.47$ bits, instead of 0. Smoothing trades some calibration of the top class for robustness and better-behaved logits.
:::

## Perplexity

A language model's quality is usually reported as **perplexity**, the exponentiated cross-entropy per token on held-out text:
$$\mathrm{PPL} = 2^{H(\hat p, q)}\ \text{(bits)} = e^{H(\hat p, q)}\ \text{(nats)}.$$
It is the *effective branching factor*: a perplexity of 20 means the model is, on average, as uncertain as if it were choosing uniformly among 20 tokens. A uniform model over a vocabulary of $V$ tokens has perplexity exactly $V$; a perfect model has perplexity 1. Perplexity is only comparable between models with the **same tokeniser**, because a tokeniser with longer tokens has fewer, harder predictions. To compare across tokenisers, convert to **bits per byte** (or per character): total bits for the text divided by its length in bytes.

:::check A model has a cross-entropy of 3.0 nats per token on a test set. What is its perplexity, and how many bits per character is that if tokens average 4 characters?
Perplexity is $e^3\approx20.1$. Bits per token are $3/\ln2\approx4.33$, so bits per character are about $4.33/4\approx1.08$.
:::

**Smoothing.** A model estimated by counting assigns probability zero to anything unseen, which makes held-out cross-entropy infinite. *Add-$k$ smoothing* adds $k$ to every count before normalising. Large $k$ pulls the model towards uniform; tiny $k$ trusts the counts. The best $k$ is chosen on held-out data, a first taste of the bias–variance trade-off in language modelling.

## Forward and reverse KL

When the model family cannot represent the truth, the direction of the divergence decides which compromise you get. Suppose $p$ is a mixture of two well-separated Gaussians and $q$ must be a single Gaussian.

- **Forward KL**, $\min_qD_{\mathrm{KL}}(p\,\|\,q)$, is what maximum likelihood minimises. It is huge wherever $p > 0$ but $q\approx0$, so $q$ must **cover all of $p$'s mass**: it sits between the modes with a wide variance, putting a lot of probability where $p$ has almost none.
- **Reverse KL**, $\min_qD_{\mathrm{KL}}(q\,\|\,p)$, is huge wherever $q > 0$ but $p\approx0$, so $q$ avoids regions where $p$ is small and **locks onto one mode**, ignoring the other.

Both behaviours matter in practice. Variational inference minimises the reverse KL, which is why it tends to underestimate posterior uncertainty. Reinforcement learning from human feedback penalises the reverse KL from the policy to a reference model, $D_{\mathrm{KL}}(\pi\,\|\,\pi_{\text{ref}})$, which lets the policy concentrate on a few high-reward modes of the reference model's behaviour; that is one explanation for the reduced diversity of RLHF-tuned models. Maximum likelihood pretraining, by contrast, is mass-covering, which is why base models produce such varied (and sometimes strange) outputs.

:::check Why does the forward-KL fit in the example above put substantial probability at 0, where $p$ is nearly zero?
Because forward KL weights errors by $p$: the cost of $q$ being small somewhere $p$ is large is severe, while the cost of $q$ being large where $p$ is tiny is almost nothing, since those terms are multiplied by $p(x)\approx0$. Covering both modes with one Gaussian forces mass into the gap.
:::

## In the lab

You will implement KL divergence and cross-entropy (with correct handling of zeros), an add-$k$ smoothed character bigram model with its held-out perplexity, and a grid search that fits a single Gaussian to a bimodal mixture under forward and reverse KL, so you can watch mass-covering and mode-seeking happen.
`,
read:[
{min:120,t:"Cover and Thomas, Elements of Information Theory, 2nd ed., sections 2.3, 2.6 and 11.1–11.3 (relative entropy, the method of types)",u:"https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X",req:true},
{min:120,t:"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, ch. 3 (n-gram language models, perplexity, smoothing)",u:"https://web.stanford.edu/~jurafsky/slp3/",req:true},
{min:90,t:"Bishop, Pattern Recognition and Machine Learning, section 1.6 and section 10.1 (relative entropy, variational inference)",u:"https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/",req:true,note:"Includes the figure contrasting forward and reverse KL fits to a bimodal distribution."},
{min:60,t:"Müller, Kornblith and Hinton, When Does Label Smoothing Help? (2019)",u:"https://arxiv.org/abs/1906.02629",req:false}],
ex:[
{t:"num",q:md`Compute $D_{\mathrm{KL}}(p\,\|\,q)$ in bits for $p = (\tfrac34, \tfrac14)$ and $q = (\tfrac12, \tfrac12)$. (4 decimal places)`,a:0.188722,tol:2e-4,why:md`$D(p\,\|\,\text{uniform}) = \log_22 - H(p) = 1 - h(0.25)\approx1 - 0.8113 = 0.1887$.`},
{t:"num",q:md`A language model assigns uniform probability over a vocabulary of 50,000 tokens. What is its perplexity?`,a:50000,tol:1e-9,why:md`Its cross-entropy is $\log 50000$ in any base, and exponentiating in the same base gives 50,000: a uniform model's perplexity is its vocabulary size.`},
{t:"num",q:md`A model's held-out loss is 2.0 nats per token. What is its perplexity? (2 decimal places)`,a:7.389056,tol:1e-3,why:md`$e^{2}\approx7.39$.`},
{t:"mc",q:md`A single Gaussian $q$ is fitted to a mixture $p$ of two well-separated Gaussians by minimising $D_{\mathrm{KL}}(p\,\|\,q)$. What does the fit look like?`,o:["Centred between the modes, with a variance wide enough to cover both","Locked onto one of the modes, with that mode's variance","Exactly equal to p","Centred on the larger mode with zero variance"],a:0,why:md`Forward KL heavily penalises $q\approx0$ where $p > 0$, so $q$ must cover all of $p$'s mass. It is mass-covering, as in maximum likelihood.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Maximum likelihood minimises the KL divergence from the empirical distribution to the model","KL divergence is symmetric","The cross-entropy H(p, q) is at least the entropy H(p)","If q assigns zero probability to an outcome that p gives positive probability, then the KL divergence from p to q is infinite","A perplexity of 1 means the model is uniformly uncertain"],a:[0,2,3],why:md`KL is asymmetric. A perplexity of 1 means the model is certain and right every time; a uniform model has perplexity equal to the vocabulary size.`},
{t:"proof",q:md`Prove Gibbs' inequality: for distributions $p$ and $q$ on a finite set, $D_{\mathrm{KL}}(p\,\|\,q)\ge0$, with equality if and only if $p = q$. (You may use Jensen's inequality.)`,sol:md`Let $S = \{x : p(x) > 0\}$. If $q(x) = 0$ for some $x\in S$ the divergence is $+\infty$ and there is nothing to prove, so assume $q > 0$ on $S$. Since $-\log$ is strictly convex, Jensen's inequality gives
$$D_{\mathrm{KL}}(p\,\|\,q) = \sum_{x\in S}p(x)\Big(-\log\frac{q(x)}{p(x)}\Big)\ge-\log\sum_{x\in S}p(x)\frac{q(x)}{p(x)} = -\log\sum_{x\in S}q(x)\ge-\log1 = 0.$$
For equality, both inequalities must be tight. Strict convexity makes the first tight only if $q(x)/p(x)$ equals a constant $c$ on $S$, and the second only if $\sum_{x\in S}q(x) = 1$. Then $c = \sum_Sq/\sum_Sp = 1$, so $q = p$ on $S$, and $q$ is zero off $S$, so $q = p$. Conversely, $p = q$ gives zero. ∎`}
],
lab:{title:"Lab: KL, perplexity, and mode-seeking versus mass-covering",pkgs:["numpy"],
prompt:md`All information quantities are in **bits**.

1. \`kl(p, q)\` and \`cross_entropy(p, q)\` for probability vectors. Terms with $p = 0$ contribute nothing. Return \`float("inf")\` if $q = 0$ anywhere $p > 0$.
2. \`bigram_ppl(train, test, k)\`: build a character bigram model from the string \`train\` with add-\`k\` smoothing over the vocabulary of every character in \`train\` or \`test\`, and return its perplexity $2^{-\frac1{n-1}\sum_t\log_2q(c_t\mid c_{t-1})}$ on \`test\`, averaging over the $n - 1$ transitions.
3. \`fit_gaussian(x, p, direction)\`: \`x\` is a grid and \`p\` a probability vector on it. Over every $\mu$ in \`np.linspace(-4, 4, 161)\` and $\sigma$ in \`np.linspace(0.2, 4, 77)\`, form the Gaussian on the grid, normalised to sum to 1, and return the \`(mu, sigma)\` minimising \`kl(p, q)\` when \`direction == "forward"\` or \`kl(q, p)\` when it is \`"reverse"\`.`,
starter:md`import numpy as np

def kl(p, q):
    pass

def cross_entropy(p, q):
    pass

def bigram_ppl(train, test, k):
    pass

def fit_gaussian(x, p, direction):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(3)
p = np.array([0.5, 0.25, 0.25]); q = np.array([1/3, 1/3, 1/3])
assert abs(kl(p, p)) < 1e-12
assert abs(cross_entropy(p, q) - np.log2(3)) < 1e-12
assert abs(cross_entropy(p, q) - (kl(p, q) + 1.5)) < 1e-12, "H(p, q) = H(p) + KL(p || q), and H(p) = 1.5 bits here"
assert kl([0.5, 0.5], [1.0, 0.0]) == float("inf"), "q = 0 where p > 0 makes KL infinite"
assert abs(kl([1.0, 0.0], [0.5, 0.5]) - 1) < 1e-12, "terms with p = 0 contribute nothing"
for _ in range(30):
    a = rng.random(5); a /= a.sum(); b = rng.random(5); b /= b.sum()
    assert kl(a, b) >= 0, "Gibbs' inequality: KL is non-negative"
text = ("the quick brown fox jumps over the lazy dog and the cat sat on the mat while the dog ran after the fox " * 20)
train, test = text[:1600], text[1600:]
V = len(set(text))
p_small = bigram_ppl(train, test, 0.01)
p_huge = bigram_ppl(train, test, 1e6)
assert abs(p_huge - V) / V < 0.01, "with enormous smoothing the model is uniform, so perplexity equals the vocabulary size"
assert p_small < 3.5, "a bigram model should predict repetitive English text well (far below the 27-character vocabulary)"
assert bigram_ppl(train, test, 1.0) > p_small, "more smoothing than needed hurts on in-distribution text"
assert bigram_ppl(train, train, 0.01) <= p_small + 0.2, "perplexity on training text should not be worse than on held-out text"
x = np.linspace(-8, 8, 401)
mix = 0.5 * np.exp(-0.5 * ((x - 2.5) / 0.7) ** 2) + 0.5 * np.exp(-0.5 * ((x + 2.5) / 0.7) ** 2)
mix /= mix.sum()
mf, sf = fit_gaussian(x, mix, "forward")
mr, sr = fit_gaussian(x, mix, "reverse")
assert abs(mf) < 0.15 and sf > 2, "forward KL (mass-covering) should centre between the modes with a wide spread"
assert abs(abs(mr) - 2.5) < 0.2 and sr < 1, "reverse KL (mode-seeking) should lock onto one mode"
print("all good")
`,
solution:md`import numpy as np

def kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    if np.any(q[m] == 0):
        return float("inf")
    return float((p[m] * np.log2(p[m] / q[m])).sum())

def cross_entropy(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    if np.any(q[m] == 0):
        return float("inf")
    return float(-(p[m] * np.log2(q[m])).sum())

def bigram_ppl(train, test, k):
    vocab = sorted(set(train) | set(test))
    ix = {c: i for i, c in enumerate(vocab)}
    V = len(vocab)
    C = np.full((V, V), float(k))
    for a, b in zip(train, train[1:]):
        C[ix[a], ix[b]] += 1
    P = C / C.sum(axis=1, keepdims=True)
    lp = [np.log2(P[ix[a], ix[b]]) for a, b in zip(test, test[1:])]
    return float(2 ** (-np.mean(lp)))

def fit_gaussian(x, p, direction):
    best = None
    for mu in np.linspace(-4, 4, 161):
        for s in np.linspace(0.2, 4, 77):
            q = np.exp(-0.5 * ((x - mu) / s) ** 2)
            q /= q.sum()
            d = kl(p, q) if direction == "forward" else kl(q, p)
            if best is None or d < best[0]:
                best = (d, mu, s)
    return float(best[1]), float(best[2])
`}},
{id:"info4",title:"Channels, capacity, data processing and Fano",
brief:md`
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
`,
read:[
{min:300,t:"Cover and Thomas, Elements of Information Theory, 2nd ed., sections 2.8 and 2.10 and ch. 7 (sections 7.1–7.7)",u:"https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X",req:true,note:"The data-processing inequality, Fano's inequality, channel capacity and the proof of the channel coding theorem. Do problems 7.1 and 7.8."},
{min:180,t:"David MacKay, Information Theory, Inference, and Learning Algorithms, ch. 9–10 (communication over a noisy channel)",u:"https://www.inference.org.uk/itila/book.html",req:true},
{min:120,t:"Polyanskiy and Wu, Information Theory: From Coding to Learning, ch. 3 and ch. 31 (data processing, Fano, minimax lower bounds), free draft",u:"https://people.lids.mit.edu/yp/homepage/data/itbook-export.pdf",req:false,note:"A modern treatment that connects information theory directly to statistical lower bounds."},
{min:60,t:"Saxe et al., On the Information Bottleneck Theory of Deep Learning (2018)",u:"https://openreview.net/forum?id=ry_WPG-A-",req:false,note:"A careful critique of information-plane claims about deep networks."}],
ex:[
{t:"num",q:md`What is the capacity of a binary erasure channel with erasure probability $0.25$, in bits per use?`,a:0.75,tol:1e-9,why:md`$C = 1 - e = 0.75$.`},
{t:"num",q:md`What is the capacity of a binary symmetric channel with crossover probability $0.05$? (4 decimal places)`,a:0.713603,tol:2e-4,why:md`$1 - h(0.05)\approx1 - 0.2864 = 0.7136$ bits per use.`},
{t:"num",q:md`A 5-class problem has $H(X\mid Y) = 1.5$ bits. Using the weakened form of Fano's inequality, $P_e\ge\frac{H(X\mid Y) - 1}{\log_2(K-1)}$, what is the lower bound on the error of any classifier?`,a:0.25,tol:1e-9,why:md`$(1.5 - 1)/\log_24 = 0.5/2 = 0.25$.`},
{t:"mc",q:md`Features $Z$ are computed from an image $X$ by a fixed neural network, and the label is $Y$. Which inequality must hold?`,o:[md`$I(Y; Z)\le I(Y; X)$`,md`$I(Y; Z)\ge I(Y; X)$`,md`$H(Z)\le H(Y)$`,md`$I(X; Z)\le I(Y; Z)$`],a:0,why:md`$Y\to X\to Z$ is a Markov chain because $Z$ depends on $Y$ only through $X$. The data-processing inequality gives $I(Y; Z)\le I(Y; X)$: features cannot know more about the label than the image does.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Below capacity, the error probability can be made arbitrarily small by coding over long blocks","A binary symmetric channel with crossover probability 0.5 has capacity 0","The capacity-achieving input distribution is always uniform","Erasures at rate e cost less capacity than bit flips at rate e, for 0 < e < 1/2","Shannon's achievability proof constructs an explicit, efficiently decodable code"],a:[0,1,3],why:md`The Z-channel's optimal input is not uniform. Shannon's proof uses random codebooks; efficient near-capacity codes came decades later. $1 - e > 1 - h(e)$ because $h(e) > e$ on $(0, \tfrac12)$.`},
{t:"proof",q:md`Let $X\to Y\to Z$ be a Markov chain. Prove the data-processing inequality $I(X; Z)\le I(X; Y)$. You may use the chain rule $I(X; Y, Z) = I(X; Y) + I(X; Z\mid Y)$ and the non-negativity of conditional mutual information.`,sol:md`Apply the chain rule for mutual information in both orders:
$$I(X; Y, Z) = I(X; Z) + I(X; Y\mid Z) = I(X; Y) + I(X; Z\mid Y).$$
The Markov property says that $X$ and $Z$ are conditionally independent given $Y$, so $I(X; Z\mid Y) = 0$. Hence $I(X; Z) + I(X; Y\mid Z) = I(X; Y)$, and since $I(X; Y\mid Z)\ge0$, we get $I(X; Z)\le I(X; Y)$. Equality holds if and only if $I(X; Y\mid Z) = 0$, that is, when $X\to Z\to Y$ is also a Markov chain ($Z$ is sufficient for $X$'s information in $Y$). ∎`}
],
lab:{title:"Lab: Blahut–Arimoto, data processing and Fano",pkgs:["numpy"],
prompt:md`Channels are row-stochastic matrices \`W[x, y]\` $= W(y\mid x)$. All quantities are in **bits**.

1. \`h2(p)\`: the binary entropy function, with $h(0) = h(1) = 0$.
2. \`channel_mi(px, W)\`: $I(X; Y)$ for input distribution \`px\` through channel \`W\`.
3. \`blahut_arimoto(W, iters=2000, tol=1e-12)\`: the iteration from the briefing, starting from a uniform input. Return \`(capacity, px)\`.
4. \`fano_min_error(h, K)\`: the smallest $P_e\in[0, (K-1)/K]$ with $h_2(P_e) + P_e\log_2(K - 1)\ge h$, found by bisection.

The tests check the capacities of the binary symmetric, erasure and Z-channels, the data-processing inequality on random chains of channels, and Fano's bound.`,
starter:md`import numpy as np

def h2(p):
    pass

def channel_mi(px, W):
    pass

def blahut_arimoto(W, iters=2000, tol=1e-12):
    pass

def fano_min_error(h, K):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(4)
def bsc(p): return np.array([[1 - p, p], [p, 1 - p]])
assert abs(h2(0.5) - 1) < 1e-12 and h2(0) == 0 and h2(1) == 0
assert abs(channel_mi([0.5, 0.5], bsc(0.0)) - 1) < 1e-12, "a noiseless binary channel carries 1 bit"
assert abs(channel_mi([0.5, 0.5], bsc(0.5))) < 1e-12, "a coin-flip channel carries nothing"
C, p = blahut_arimoto(bsc(0.11))
assert abs(C - (1 - h2(0.11))) < 1e-6 and np.allclose(p, [0.5, 0.5], atol=1e-4), "BSC capacity is 1 - H(p), achieved by a uniform input"
e = 0.3
C, _ = blahut_arimoto(np.array([[1 - e, e, 0], [0, e, 1 - e]]))
assert abs(C - 0.7) < 1e-6, "binary erasure channel capacity is 1 - e"
C, p = blahut_arimoto(np.array([[1.0, 0.0], [0.5, 0.5]]))
assert abs(C - np.log2(1.25)) < 1e-6, "Z-channel with crossover 1/2 has capacity log2(5/4)"
assert abs(p[1] - 0.4) < 1e-3, "and the optimal input sends the noisy symbol 40% of the time"
C, _ = blahut_arimoto(np.eye(4))
assert abs(C - 2) < 1e-6
for _ in range(20):
    W1 = rng.random((3, 4)); W1 /= W1.sum(1, keepdims=True)
    W2 = rng.random((4, 3)); W2 /= W2.sum(1, keepdims=True)
    px = rng.random(3); px /= px.sum()
    assert channel_mi(px, W1 @ W2) <= channel_mi(px, W1) + 1e-12, "data-processing inequality: I(X;Z) <= I(X;Y) for X -> Y -> Z"
    C, _ = blahut_arimoto(W1)
    assert C >= channel_mi(px, W1) - 1e-9, "capacity is the maximum over input distributions"
assert fano_min_error(0.0, 10) == 0.0
assert abs(fano_min_error(np.log2(10), 10) - 0.9) < 1e-6, "with no information about X, the best error is (K-1)/K"
pe = fano_min_error(1.0, 4)
assert abs(h2(pe) + pe * np.log2(3) - 1.0) < 1e-6, "Fano's bound should be tight at the returned error"
assert fano_min_error(0.5, 4) < pe < fano_min_error(1.5, 4)
print("all good")
`,
solution:md`import numpy as np

def h2(p):
    if p <= 0 or p >= 1:
        return 0.0
    return float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))

def channel_mi(px, W):
    px, W = np.asarray(px, float), np.asarray(W, float)
    J = px[:, None] * W
    py = J.sum(axis=0)
    m = J > 0
    return float((J[m] * np.log2(J[m] / (px[:, None] * py[None, :])[m])).sum())

def blahut_arimoto(W, iters=2000, tol=1e-12):
    W = np.asarray(W, float)
    n = W.shape[0]
    p = np.ones(n) / n
    for _ in range(iters):
        py = p @ W
        with np.errstate(divide="ignore", invalid="ignore"):
            D = np.where(W > 0, W * np.log2(W / py[None, :]), 0.0).sum(axis=1)
        new = p * 2 ** D
        new /= new.sum()
        if np.abs(new - p).max() < tol:
            p = new
            break
        p = new
    return channel_mi(p, W), p

def fano_min_error(h, K):
    lo, hi = 0.0, (K - 1) / K
    if h <= 0:
        return 0.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if h2(mid) + mid * np.log2(K - 1) < h:
            lo = mid
        else:
            hi = mid
    return hi
`}},
{id:"info5",title:"Maximum entropy, exponential families and contrastive learning",
brief:md`
## The principle of maximum entropy

Suppose all you know about a distribution is a few expectations: a die's average roll, a word's average frequency, a feature's average value. Infinitely many distributions match. Which should you use? E. T. Jaynes (1957) argued for the one with **maximum entropy**: it satisfies the constraints and assumes nothing else, because any lower-entropy choice encodes information you don't have.

**Derivation.** Maximise $H(p) = -\sum_xp(x)\log p(x)$ subject to $\sum_xp(x) = 1$ and $\sum_xp(x)f_j(x) = \mu_j$ for $j = 1, \ldots, m$. The Lagrangian is
$$\mathcal L = -\sum_xp(x)\log p(x) + \sum_j\lambda_j\Big(\sum_xp(x)f_j(x) - \mu_j\Big) + \nu\Big(\sum_xp(x) - 1\Big).$$
Setting $\partial\mathcal L/\partial p(x) = -\log p(x) - 1 + \sum_j\lambda_jf_j(x) + \nu = 0$ gives
$$p(x) = \frac{1}{Z(\lambda)}\exp\Big(\sum_j\lambda_jf_j(x)\Big),\qquad Z(\lambda) = \sum_x\exp\Big(\sum_j\lambda_jf_j(x)\Big).$$
The multipliers $\lambda$ are chosen so the constraints hold. That this stationary point is the global maximum follows from Gibbs' inequality: for any $q$ satisfying the same constraints, $H(p) - H(q) = D_{\mathrm{KL}}(q\,\|\,p)\ge0$, because $\mathbb E_q[\log p(X)] = \mathbb E_p[\log p(X)]$ when both match the same expectations of the $f_j$.

**Famous special cases.**

| Support | Constraints | Maximum-entropy distribution |
|---|---|---|
| $K$ values | none | uniform |
| $x\ge0$ | mean $\mu$ | exponential with rate $1/\mu$ |
| $x\in\mathbb R$ | mean and variance | Gaussian |
| $\{1, \ldots, 6\}$ | mean 4.5 | $p_k\propto e^{\lambda k}$, tilted towards 6 |

The Gaussian result is one reason Gaussians appear everywhere: assuming a Gaussian with the right mean and variance is the least committal assumption you can make given those two numbers.

:::example Jaynes's Brandeis dice
A die is rolled many times and the average is 4.5 instead of 3.5. What is your best guess for the face probabilities? Maximum entropy gives $p_k\propto e^{\lambda k}$, and solving $\sum_kkp_k = 4.5$ numerically gives $\lambda\approx0.371$ and
$$p\approx(0.054, 0.079, 0.114, 0.165, 0.240, 0.347).$$
Each face is about $e^{0.371}\approx1.45$ times as likely as the one below it. You solve this by bisection on $\lambda$ in the lab, because the mean of $p_\lambda$ is increasing in $\lambda$.
:::

## Exponential families

The distributions maximum entropy produces form an **exponential family**:
$$p_\theta(x) = h(x)\exp\big(\theta^\top T(x) - A(\theta)\big),$$
with **natural parameters** $\theta$, **sufficient statistics** $T(x)$ and **log-partition function** $A(\theta) = \log\sum_xh(x)e^{\theta^\top T(x)}$. The Bernoulli, categorical, Gaussian, Poisson, exponential, gamma and beta distributions are all members. Three facts make them the backbone of classical statistics and of generalised linear models:

1. **$A$ is convex**, and its derivatives are the moments: $\nabla A(\theta) = \mathbb E_\theta[T(X)]$ and $\nabla^2A(\theta) = \mathrm{Cov}_\theta[T(X)]$.
2. **Maximum likelihood is moment matching.** The log-likelihood of data is $\theta^\top\sum_iT(x_i) - nA(\theta) + \text{const}$, a concave function whose gradient vanishes exactly when $\mathbb E_\theta[T] = \frac1n\sum_iT(x_i)$. So the maximum-likelihood fit within an exponential family is the maximum-entropy distribution matching the empirical moments. The two principles agree.
3. **The softmax is an exponential family.** A $K$-way softmax over logits $z$ is a categorical distribution with natural parameters $z$ and log-partition $A(z) = \log\sum_ke^{z_k}$, the log-sum-exp. Its gradient is the softmax itself. Multinomial logistic regression is therefore also called the *maximum-entropy classifier*, and the output layer of every language model is an exponential family over the vocabulary.

:::check Why is the gradient of the cross-entropy loss with respect to the logits equal to softmax$(z) - y$?
The loss is $-z_y + A(z)$ for the true class $y$. The gradient of $-z_y$ is $-e_y$ (minus the one-hot vector), and the gradient of the log-partition $A$ is the mean of the sufficient statistic, which for a categorical is the probability vector softmax$(z)$. So the gradient is predicted minus observed, the same form as fact 2.
:::

## Contrastive learning and InfoNCE

How do you learn representations without labels? One answer: train an encoder so that matching pairs (two augmentations of the same image, an image and its caption, a context and the future) can be picked out from mismatched ones. The **InfoNCE** loss (van den Oord, Li and Vinyals, 2018) takes a batch of $N$ pairs $(x_i, y_i)$ and a critic $f(x, y)$ (often a scaled dot product of embeddings) and computes
$$\mathcal L = -\frac1N\sum_{i=1}^N\log\frac{e^{f(x_i, y_i)}}{\sum_{j=1}^Ne^{f(x_i, y_j)}}.$$
This is just softmax cross-entropy for an $N$-way classification: *which of these $N$ candidates is $x_i$'s partner?* CLIP trains on a symmetric version of exactly this loss with batches of 32,768 image–text pairs.

**The bound.** InfoNCE has an information-theoretic meaning:
$$I(X; Y)\ge\log N - \mathcal L.$$
Minimising the loss maximises a lower bound on the mutual information between the paired views. The optimal critic is the log density ratio $f^\ast(x, y) = \log\frac{p(y\mid x)}{p(y)}$ plus any function of $x$ alone.

:::pitfall The bound saturates at log N
Since $\mathcal L\ge0$, the bound can never exceed $\log N$. With a batch of 256 the bound certifies at most $\log256\approx5.5$ nats, however much information the views share. McAllester and Stratos (2020) proved that this is not just a weakness of InfoNCE: *any* distribution-free high-confidence lower bound on mutual information from $N$ samples is at most about $\log N$. This is one reason contrastive methods use huge batches, and a reason to be sceptical of papers that report large mutual-information estimates from small samples.
:::

:::check With $N = 64$ and a perfect critic on pairs whose true mutual information is 10 nats, what does the InfoNCE bound report?
At most $\log64\approx4.16$ nats. The bound is valid (it is below 10) but very loose.
:::

**Temperature.** In practice $f(x, y) = \cos(e_x, e_y)/\tau$. A small temperature $\tau$ sharpens the softmax and makes the loss focus on the hardest negatives; too small, and training becomes unstable. CLIP learns $\tau$ as a parameter.

## In the lab

You will solve the Brandeis dice problem by bisection and verify that no other distribution with the same mean has higher entropy, then implement a numerically stable InfoNCE loss and its mutual-information bound, check it against the known mutual information of correlated Gaussians, and watch it saturate at $\log N$.
`,
read:[
{min:180,t:"Cover and Thomas, Elements of Information Theory, 2nd ed., ch. 12 (maximum entropy)",u:"https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X",req:true},
{min:120,t:"Wainwright and Jordan, Graphical Models, Exponential Families, and Variational Inference, ch. 3 (exponential families)",u:"https://people.eecs.berkeley.edu/~wainwrig/Papers/WaiJor08_FTML.pdf",req:true,note:"Convexity of the log-partition function, mean parameters and the conjugate duality between them."},
{min:60,t:"van den Oord, Li and Vinyals, Representation Learning with Contrastive Predictive Coding (2018)",u:"https://arxiv.org/abs/1807.03748",req:true,note:"The InfoNCE loss and its mutual-information bound."},
{min:90,t:"Poole et al., On Variational Bounds of Mutual Information (2019)",u:"https://arxiv.org/abs/1905.06922",req:false},
{min:90,t:"Jaynes, Information Theory and Statistical Mechanics (1957)",u:"https://doi.org/10.1103/PhysRev.106.620",req:false,note:"The paper that introduced the maximum-entropy principle as a rule of inference."}],
ex:[
{t:"mc",q:md`Among all distributions on $\mathbb R$ with a given mean and variance, which has maximum entropy?`,o:["The Gaussian","The uniform distribution on an interval","The Laplace distribution","The Cauchy distribution"],a:0,why:md`Fixing $\mathbb E[X]$ and $\mathbb E[X^2]$ makes the maximum-entropy density proportional to $\exp(\lambda_1x + \lambda_2x^2)$, a Gaussian. The Cauchy distribution has no finite variance.`},
{t:"num",q:md`The maximum-entropy density on $x\ge0$ with mean 2 is exponential. What is its differential entropy in nats? (3 decimal places)`,a:1.693147,tol:5e-4,why:md`An exponential with mean $\mu$ has entropy $1 + \ln\mu = 1 + \ln2\approx1.693$ nats.`},
{t:"num",q:md`What is the largest mutual information, in nats, that the InfoNCE bound can certify with a batch of $N = 1024$? (3 decimal places)`,a:6.931472,tol:5e-4,why:md`The loss is non-negative, so the bound $\log N - \mathcal L$ is at most $\ln1024\approx6.931$ nats.`},
{t:"num",q:md`Logits $(0, \ln3)$ and true class 1 (the first). What is the derivative of the cross-entropy loss with respect to the first logit?`,a:-0.75,tol:1e-9,why:md`The softmax is $(\tfrac14, \tfrac34)$, and the gradient is softmax minus one-hot: $\tfrac14 - 1 = -0.75$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The log-partition function of an exponential family is convex in the natural parameters","Maximum-likelihood estimation in an exponential family matches the model's expected sufficient statistics to their empirical averages","With no constraints beyond normalisation, the maximum-entropy distribution on K values is uniform","The InfoNCE bound can exceed log N if the critic is good enough","Multinomial logistic regression is an exponential-family model"],a:[0,1,2,4],why:md`The InfoNCE loss is a cross-entropy and so is non-negative, which caps the bound at $\log N$.`},
{t:"proof",q:md`Let $p(x) = \exp\big(\sum_j\lambda_jf_j(x)\big)/Z$ on a finite set, and let $q$ be any distribution with $\mathbb E_q[f_j] = \mathbb E_p[f_j]$ for every $j$. Prove that $H(q)\le H(p)$, with equality if and only if $q = p$.`,sol:md`Since $\log p(x) = \sum_j\lambda_jf_j(x) - \log Z$ is a linear combination of the $f_j$ plus a constant, and $q$ and $p$ have the same expectations of every $f_j$,
$$\mathbb E_q[\log p(X)] = \sum_j\lambda_j\mathbb E_q[f_j] - \log Z = \sum_j\lambda_j\mathbb E_p[f_j] - \log Z = \mathbb E_p[\log p(X)] = -H(p).$$
Therefore
$$H(p) - H(q) = -\mathbb E_q[\log p(X)] + \mathbb E_q[\log q(X)] = \mathbb E_q\Big[\log\frac{q(X)}{p(X)}\Big] = D_{\mathrm{KL}}(q\,\|\,p)\ge0,$$
by Gibbs' inequality, with equality if and only if $q = p$. (Note that $p > 0$ everywhere, so the divergence is finite.) ∎`}
],
lab:{title:"Lab: maximum entropy and the InfoNCE bound",pkgs:["numpy"],
prompt:md`1. \`maxent_die(mean, faces=6)\`: the maximum-entropy distribution on $\{1, \ldots, \text{faces}\}$ with the given mean. Its form is $p_k\propto e^{\lambda k}$; find $\lambda$ by bisection (the mean is increasing in $\lambda$), and compute the exponentials stably by subtracting the largest exponent.
2. \`infonce(S)\`: \`S\` is an $N\times N$ matrix of critic scores, with \`S[i, j]\` $= f(x_i, y_j)$ and the true pairs on the diagonal. Return the mean InfoNCE loss in **nats**. It must be stable for scores in the thousands, so write a log-sum-exp.
3. \`mi_lower_bound(S)\`: $\log N - \mathcal L$.

The tests reproduce Jaynes's dice, check that no other distribution with mean 4.5 has higher entropy, compare the bound with the exact mutual information of correlated Gaussians, and show that it can never exceed $\log N$.`,
starter:md`import numpy as np

def maxent_die(mean, faces=6):
    pass

def infonce(S):
    pass

def mi_lower_bound(S):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(5)
u = maxent_die(3.5)
assert np.allclose(u, np.ones(6) / 6, atol=1e-6), "with mean 3.5 the maximum-entropy die is fair"
p = maxent_die(4.5)
assert np.allclose(p, [0.0544, 0.0788, 0.1142, 0.1654, 0.2398, 0.3475], atol=2e-4), "Jaynes's Brandeis dice: mean 4.5"
assert abs(p @ np.arange(1, 7) - 4.5) < 1e-8 and abs(p.sum() - 1) < 1e-12
r = p[1:] / p[:-1]
assert np.allclose(r, r[0]), "the solution must have exponential-family form p_k proportional to exp(lambda k)"
H = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
k = np.arange(1, 7)
A = np.vstack([np.ones(6), k])
null = np.linalg.svd(A)[2][2:]
for _ in range(200):
    q = p + null.T @ rng.normal(0, 0.02, 4)
    if (q > 0).all():
        assert H(q) <= H(p) + 1e-12, "no other distribution with mean 4.5 may have higher entropy"
assert abs(infonce(np.zeros((8, 8))) - np.log(8)) < 1e-12, "uninformative scores give loss log N"
big = np.full((16, 16), -1000.0); np.fill_diagonal(big, 1000.0)
assert abs(infonce(big)) < 1e-9, "infonce must be numerically stable for huge scores"
assert abs(mi_lower_bound(big) - np.log(16)) < 1e-9
def batch(rho, N):
    x = rng.standard_normal(N); y = rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal(N)
    return -0.5 * (y[None, :] - rho * x[:, None]) ** 2 / (1 - rho ** 2) + 0.5 * y[None, :] ** 2
true = -0.5 * np.log(1 - 0.5 ** 2)
est = np.mean([mi_lower_bound(batch(0.5, 128)) for _ in range(100)])
assert abs(est - true) < 0.03, f"with the optimal critic and rho = 0.5, the bound should be near the true MI {true:.3f} nats (got {est:.3f})"
rho = 0.99999
true_hi = -0.5 * np.log(1 - rho ** 2)
est_hi = np.mean([mi_lower_bound(batch(rho, 64)) for _ in range(20)])
assert true_hi > np.log(64) and est_hi <= np.log(64) + 1e-9, "InfoNCE can never certify more than log N nats"
print("all good")
`,
solution:md`import numpy as np

def maxent_die(mean, faces=6):
    k = np.arange(1, faces + 1)
    def dist(lam):
        z = lam * k
        w = np.exp(z - z.max())
        return w / w.sum()
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if dist(mid) @ k < mean:
            lo = mid
        else:
            hi = mid
    return dist((lo + hi) / 2)

def logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)

def infonce(S):
    S = np.asarray(S, float)
    return float(np.mean(logsumexp(S, 1) - np.diag(S)))

def mi_lower_bound(S):
    return float(np.log(len(S)) - infonce(S))
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`$X$ is uniform on $\{1, 2, 3, 4\}$ and $Y = X$. What is $I(X; Y)$ in bits?`,a:2,tol:1e-9,why:md`$I(X; X) = H(X) = \log_24 = 2$ bits.`},
{t:"num",q:md`What is the expected length of a Huffman code for probabilities $(0.5, 0.2, 0.2, 0.1)$?`,a:1.8,tol:1e-9,why:md`Merge $0.1 + 0.2$, then $0.3 + 0.2$, then $0.5 + 0.5$. The lengths are $(1, 2, 3, 3)$ and $L = 0.5 + 0.4 + 0.6 + 0.3 = 1.8$ bits.`},
{t:"num",q:md`What is the capacity of a binary symmetric channel with crossover probability $0.11$? (2 decimal places)`,a:0.5,tol:5e-3,why:md`$1 - h(0.11)\approx1 - 0.5 = 0.5$ bits per use.`},
{t:"num",q:md`A model has cross-entropy 5 bits per token on held-out text. What is its perplexity?`,a:32,tol:1e-9,why:md`$2^5 = 32$.`},
{t:"mc",q:md`In RLHF, the policy $\pi$ is penalised by a KL term relative to a reference model $\pi_{\text{ref}}$. Which direction is it, and what behaviour does it encourage?`,o:[md`$D_{\mathrm{KL}}(\pi\,\|\,\pi_{\text{ref}})$, which is mode-seeking: $\pi$ may concentrate on some of $\pi_{\text{ref}}$'s behaviours`,md`$D_{\mathrm{KL}}(\pi_{\text{ref}}\,\|\,\pi)$, which is mode-seeking`,md`$D_{\mathrm{KL}}(\pi\,\|\,\pi_{\text{ref}})$, which forces $\pi$ to cover every behaviour of $\pi_{\text{ref}}$`,"It is symmetric, so the direction does not matter"],a:0,why:md`The penalty is an expectation under the policy's own samples, $\mathbb E_\pi[\log\pi - \log\pi_{\text{ref}}]$: a reverse KL from the policy's point of view, which allows dropping modes of the reference.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`$I(X; Y) = D_{\mathrm{KL}}\big(p(x, y)\,\|\,p(x)p(y)\big)$`,"Fano's inequality lower-bounds the error of every estimator of X from Y","The plug-in estimator of mutual information is unbiased","Byte-pair encoding guarantees that every word in the training corpus becomes a single token","Processing data with a deterministic function can decrease, but never increase, the information it carries about another variable"],a:[0,1,4],why:md`The plug-in estimator is biased upwards. BPE merges only the most frequent pairs until the vocabulary budget runs out, so rare words stay split.`},
{t:"num",q:md`Compute $D_{\mathrm{KL}}\big(\mathrm{Bern}(0.5)\,\|\,\mathrm{Bern}(0.25)\big)$ in bits. (4 decimal places)`,a:0.207519,tol:2e-4,why:md`$0.5\log_2\frac{0.5}{0.25} + 0.5\log_2\frac{0.5}{0.75} = 0.5 - 0.5\log_21.5\approx0.5 - 0.2925 = 0.2075$.`},
{t:"proof",q:md`Show that $I(X; Y) = D_{\mathrm{KL}}\big(p_{XY}\,\|\,p_Xp_Y\big)$, where $I(X; Y) = H(X) - H(X\mid Y)$. Deduce that $I(X; Y)\ge0$, with equality if and only if $X$ and $Y$ are independent.`,sol:md`Write both entropies as expectations over the joint distribution:
$$H(X) - H(X\mid Y) = \mathbb E\big[-\log p(X)\big] - \mathbb E\big[-\log p(X\mid Y)\big] = \mathbb E\Big[\log\frac{p(X\mid Y)}{p(X)}\Big] = \mathbb E\Big[\log\frac{p(X, Y)}{p(X)p(Y)}\Big],$$
using $p(x\mid y) = p(x, y)/p(y)$. The last expression is $\sum_{x,y}p(x, y)\log\frac{p(x, y)}{p(x)p(y)} = D_{\mathrm{KL}}(p_{XY}\,\|\,p_Xp_Y)$. (Note that $p(x)p(y) > 0$ wherever $p(x, y) > 0$, so the divergence is finite.)

By Gibbs' inequality this is non-negative, and it is zero if and only if $p(x, y) = p(x)p(y)$ for all $x, y$, which is the definition of independence. ∎`}
]},
project:{hours:12,title:"Compression is prediction: build a neural compressor",
brief:md`Build a working lossless compressor whose probability model is a language model, and measure how its compression ratio tracks its cross-entropy.

**Data.** At least 10 MB of English text (for example, the enwik8 benchmark, the first $10^8$ bytes of Wikipedia, or a slice of it).

**Requirements**

1. **Arithmetic coder.** Implement an arithmetic coder (or the closely related range coder or rANS) with integer arithmetic, and verify that decode(encode(x)) = x exactly on every test file.
2. **Models.** Drive the coder with at least three byte-level models of increasing strength: an order-0 frequency model, an adaptive order-$k$ context model with smoothing (try $k$ = 2, 3, 4), and a small neural model (an LSTM or a tiny transformer, trained on a separate split). The model must be causal: the decoder must be able to recompute every probability.
3. **Measure.** For each model, report the compressed size in bits per byte on held-out text, and the model's cross-entropy in bits per byte computed directly from its log-probabilities. Show that the two agree to within a small overhead, and explain the overhead.
4. **Baselines.** Compare with gzip, bzip2 and xz on the same files, and explain why your best model does or does not beat them.
5. **Cost.** Report compression and decompression speed. Discuss the trade-off between model size and compressed size, including the bits you would need to transmit the model itself (minimum description length).
6. **Tokenisation (optional).** Repeat with a BPE tokeniser from module 2 in front of the neural model, and explain how you convert its per-token loss back to bits per byte.

**Write-up (three pages):** the coder's design and correctness checks, a table of bits per byte for every model and baseline, a plot of compressed size against model cross-entropy, and a discussion of what this says about the claim that language modelling is compression.`,
rubric:["Arithmetic coder round-trips exactly on every file","At least three causal models of increasing strength","Compressed size matches model cross-entropy, with the overhead explained","Fair comparison with gzip, bzip2 and xz","Speed and model-size costs reported, with an MDL discussion","Write-up connects results to the compression–prediction equivalence"]}
});
