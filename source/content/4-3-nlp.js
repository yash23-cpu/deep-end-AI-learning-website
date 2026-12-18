DE.course({
id:"nlp",code:"DE 403",zone:4,order:3,title:"Sequence Models and Natural Language Processing",
tagline:"Word vectors, recurrent networks and LSTMs, sequence-to-sequence models with attention, syntax and parsing, pre-trained language models, and how to generate and evaluate text.",
modeled:[["Stanford CS224n Natural Language Processing with Deep Learning","https://web.stanford.edu/class/cs224n/"],["Princeton COS 484 Natural Language Processing","https://princeton-nlp.github.io/cos484/"]],
texts:[["Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft (free)","https://web.stanford.edu/~jurafsky/slp3/"],["Eisenstein, Introduction to Natural Language Processing (MIT Press, 2019)","https://mitpress.mit.edu/9780262042840/introduction-to-natural-language-processing/"],["Goldberg, A Primer on Neural Network Models for Natural Language Processing (free)","https://arxiv.org/abs/1510.00726"]],
prereq:["dl"],
intro:md`Language is where AI met its hardest test and, eventually, its biggest success. This course covers the road from counting words to pre-trained language models: distributional semantics and word vectors, recurrent networks and the vanishing gradient, sequence-to-sequence models and the invention of attention, the linguistic structure models are expected to capture, pre-training and transfer, and the surprisingly subtle problem of generating and evaluating text.

It follows Stanford's CS224n with Jurafsky and Martin's *Speech and Language Processing* as the main text. DE 404 then takes the transformer, introduced here, all the way to modern large language models.

**Format.** Six modules, each with a lab tested against exact answers or finite differences: PPMI and skip-gram embeddings, backpropagation through time and an LSTM, beam search and BLEU, CKY and an arc-standard parser, a neural language model that must approach the entropy rate of its source, and the decoding and evaluation toolkit (nucleus sampling, ROUGE-L, pass@k).`,
modules:[
{id:"nlp1",title:"Word meaning: distributional semantics and word vectors",
brief:md`
## How can a machine know what a word means?

To a computer, "cat" is an arbitrary string, as far from "kitten" as from "carburettor". Classical NLP represented words as **one-hot** vectors, which are all equally far apart and carry no notion of similarity, or used hand-built resources like WordNet, which are expensive, incomplete and blind to new usage. The breakthrough came from linguistics: the **distributional hypothesis** of Harris (1954) and Firth (1957), "you shall know a word by the company it keeps". Words that appear in similar contexts have similar meanings. "Kitten" and "cat" both appear near "purr", "fur" and "litter"; "carburettor" does not. Count the contexts, and similarity of meaning becomes similarity of vectors.

## Counting: co-occurrence and PMI

Build a matrix $C$ whose entry $C_{wc}$ counts how often word $w$ appears within a window of $\pm k$ positions of context word $c$. Raw counts are dominated by frequent words like "the", which co-occur with everything. **Pointwise mutual information** corrects for that by comparing the observed co-occurrence with what independence would predict:
$$\operatorname{PMI}(w, c) = \log\frac{P(w, c)}{P(w)P(c)}.$$
Positive PMI means "more often together than chance". Negative values are unreliable (they require huge corpora to estimate), so **positive PMI** clips them to zero. The PPMI matrix is large and sparse; a truncated SVD (DE 102) compresses it to dense vectors of a few hundred dimensions, $U_k\sqrt{S_k}$, which generalise across words that never co-occurred directly but share neighbours. This is **latent semantic analysis** in its modern form.

## Predicting: word2vec

Mikolov et al. (2013) took a different route: train a classifier to predict contexts, and use its weights as the vectors. **Skip-gram** gives each word an input vector $v_w$ and an output vector $u_c$, and models the probability that $c$ appears near $w$ as $\operatorname{softmax}(u_c^\top v_w)$ over the whole vocabulary. That normaliser costs a pass over every word, so **negative sampling** replaces the softmax with binary classification: for each observed pair, push $\sigma(u_c^\top v_w)$ toward 1 and, for $k$ random "negative" words drawn from a noise distribution, push $\sigma(u_{c'}^\top v_w)$ toward 0:
$$\mathcal L = -\log\sigma(u_c^\top v_w) - \sum_{j=1}^k\log\sigma(-u_{c_j}^\top v_w).$$
Negatives are drawn from unigram frequencies raised to the power $3/4$, which samples rare words more often than their frequency. Frequent words are also randomly discarded from the training stream (**subsampling**), which both speeds training and improves the vectors for rarer words.

:::check Why does word2vec keep separate input and output vectors for each word, instead of one?
With one vector, the score of a word with itself, $\|v_w\|^2$, would always be large, but words rarely appear in their own context windows. Separate vectors let $u_w^\top v_w$ be small. After training, people use the input vectors, or the sum of both.
:::

## The two approaches are one

Levy and Goldberg (2014) showed that skip-gram with negative sampling, at its optimum, makes $u_c^\top v_w = \operatorname{PMI}(w, c) - \log k$ (the proof exercise). The "neural" method is implicitly factorising a shifted PMI matrix, the same object the counting approach builds explicitly. The differences in practice came mostly from hyperparameters (window size, subsampling, the $3/4$ power, context weighting) that had been tuned for one method and not the other. **GloVe** (Pennington et al., 2014) made the connection explicit, fitting $u_c^\top v_w + b_w + b_c\approx\log C_{wc}$ by weighted least squares.

## What the vectors capture

Nearest neighbours in the embedding space are strikingly meaningful: synonyms, related concepts, morphological variants. Some relations even appear as roughly constant offsets, so that $v_{\text{king}} - v_{\text{man}} + v_{\text{woman}}$ lands near $v_{\text{queen}}$. Treat analogy results with care: the standard evaluation excludes the three input words, without which the nearest vector is often just "king", and accuracy varies widely across relation types.

:::pitfall Embeddings inherit the biases of their text
Bolukbasi et al. (2016) found that word2vec trained on news completes "man is to computer programmer as woman is to ..." with "homemaker". Embeddings encode the statistics of their corpus, including its stereotypes, and downstream systems built on them inherit those associations. Measuring and mitigating such biases is part of building any language system, and the problem scales up to the language models of DE 404.
:::

## The limitation: one vector per word

A static embedding gives "bank" one vector, whether the sentence is about rivers or money, and "play" one vector across theatre, sport and music. Words are polysemous, and their meaning depends on context. The fix, a different vector for each occurrence computed from its sentence, is a **contextual** embedding, which recurrent and then transformer language models provide (modules 2 and 5). Static embeddings remain useful as the input layer of those models: every language model begins by looking up a learned vector for each token, and the methods here are its ancestors.

:::example Embeddings as a measuring instrument
Garg et al. (2018) trained embeddings on text from each decade of the 20th century and tracked how close occupation words sat to gendered and ethnic words. The geometry tracked census data on who actually held those jobs, and shifts in attitudes over time. Word vectors are a lens on the corpus, which is why they are used in computational social science as well as in engineering.
:::

## In the lab

You will build a co-occurrence matrix, PPMI and SVD embeddings, implement the skip-gram negative-sampling loss with its gradients (checked by finite differences), train skip-gram on a synthetic corpus whose words come in groups, verify that both methods recover the groups, and solve analogies by vector arithmetic.
`,
read:[
{min:150,t:"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, chapter on vector semantics and embeddings",u:"https://web.stanford.edu/~jurafsky/slp3/",req:true},
{min:45,t:"Mikolov, Sutskever, Chen, Corrado and Dean, Distributed Representations of Words and Phrases and their Compositionality (2013)",u:"https://arxiv.org/abs/1310.4546",req:true},
{min:45,t:"Levy and Goldberg, Neural Word Embedding as Implicit Matrix Factorization (2014)",u:"https://papers.nips.cc/paper/2014/hash/feab05aa91085b7a8012516bc3533958-Abstract.html",req:true},
{min:45,t:"Pennington, Socher and Manning, GloVe: Global Vectors for Word Representation (2014)",u:"https://aclanthology.org/D14-1162/",req:false},
{min:30,t:"Bolukbasi et al., Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings (2016)",u:"https://arxiv.org/abs/1607.06520",req:false}],
ex:[
{t:"num",q:md`A word and a context co-occur with probability 0.01; the word alone has probability 0.05 and the context 0.1. What is their PMI in nats? (4 decimal places)`,a:0.693147,tol:2e-4,why:md`$\ln\frac{0.01}{0.05\times0.1} = \ln2$: they co-occur twice as often as independence predicts.`},
{t:"num",q:md`word2vec raises unigram probabilities to the power 0.75 before sampling negatives. With two words of probability 0.9 and 0.1, what is the rare word's negative-sampling probability? (4 decimal places)`,a:0.16139,tol:2e-4,why:md`$0.1^{0.75}/(0.9^{0.75} + 0.1^{0.75})\approx0.1614$. The power flattens the distribution so rare words are sampled more often than their frequency.`},
{t:"num",q:md`What is the cosine similarity of $(1, 2, 2)$ and $(2, 1, 2)$? (4 decimal places)`,a:0.888889,tol:2e-4,why:md`$8/(3\times3) = 8/9$.`},
{t:"mc",q:md`What is the distributional hypothesis?`,o:["Words that occur in similar contexts tend to have similar meanings","Word frequencies follow a power law","Every word has a fixed set of senses listed in a dictionary","The meaning of a sentence is the sum of its word meanings"],a:0,why:md`Harris (1954) and Firth (1957): "You shall know a word by the company it keeps." Every embedding method, and every language model, operationalises it.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Skip-gram with negative sampling implicitly factorises a shifted PMI matrix","word2vec gives each word type one vector, whatever its context","Vector-arithmetic analogies such as king − man + woman are solved almost perfectly by embeddings","Embeddings trained on web text can encode social biases present in the text","GloVe fits the logarithm of co-occurrence counts by weighted least squares"],a:[0,1,3,4],why:md`Analogy accuracy is far from perfect, and the standard evaluation excludes the input words, which flatters it. One vector per type means "bank" gets one vector for both river and money senses, which contextual models (module 5) fix.`},
{t:"proof",q:md`In skip-gram with $k$ negative samples drawn from $P_n(c) = \#(c)/|D|$, the expected objective for a word–context pair is $\#(w, c)\log\sigma(x) + k\frac{\#(w)\#(c)}{|D|}\log\sigma(-x)$, where $x = u_c^\top v_w$. Assuming $x$ can be chosen freely for each pair, prove that the optimum is $x = \operatorname{PMI}(w, c) - \log k$.`,sol:md`Let $a = \#(w, c)$ and $b = k\#(w)\#(c)/|D|$. Using $\frac{d}{dx}\log\sigma(x) = 1 - \sigma(x) = \sigma(-x)$ and $\frac{d}{dx}\log\sigma(-x) = -\sigma(x)$, the derivative of $a\log\sigma(x) + b\log\sigma(-x)$ is
$$a\sigma(-x) - b\sigma(x).$$
Setting it to zero: $a\sigma(-x) = b\sigma(x)$, so $e^x = \sigma(x)/\sigma(-x) = a/b$, giving
$$x = \log\frac{\#(w, c)|D|}{\#(w)\#(c)} - \log k = \operatorname{PMI}(w, c) - \log k.$$
The objective is concave in $x$ (both log-sigmoid terms are concave), so this is the maximum. So SGNS embeddings are a low-rank factorisation of the shifted PMI matrix, which is why the count-based PPMI-SVD method of the lab behaves so similarly (Levy and Goldberg, 2014). ∎`}
],
lab:{title:"Lab: PPMI, SVD embeddings, skip-gram with negative sampling and analogies",pkgs:["numpy"],
prompt:md`1. \`cooccurrence(tokens, vocab, window)\`: symmetric counts of words within \`window\` positions of each other.
2. \`ppmi(C)\`: positive pointwise mutual information, with zero counts giving 0.
3. \`svd_embeddings(M, k)\`: $U_k\sqrt{S_k}$ from the SVD of \`M\`.
4. \`sig(z)\` and \`sgns_loss_grad(v, u_pos, U_neg)\`: the skip-gram negative-sampling loss $-\log\sigma(u_+^\top v) - \sum_j\log\sigma(-u_j^\top v)$ for one centre vector \`v\`, its true context vector and the rows of \`U_neg\`, with gradients for all three.
5. \`train_sgns(pairs, V, d, k, lr, epochs, seed, noise)\`: SGD over shuffled (centre, context) index pairs, drawing \`k\` negatives per pair from \`noise\` with \`np.random.default_rng(seed)\`. Input vectors start $\mathcal N(0, 0.1^2)$, output vectors at zero. Return \`(W_in, W_out)\`.
6. \`cosine_sim(E)\` and \`analogy(E, vocab, a, b, c)\`: the word closest in cosine to $b - a + c$ (normalised vectors), excluding \`a\`, \`b\` and \`c\`.`,
starter:md`import numpy as np

def cooccurrence(tokens, vocab, window):
    pass

def ppmi(C):
    pass

def svd_embeddings(M, k):
    pass

def sig(z):
    pass

def sgns_loss_grad(v, u_pos, U_neg):
    pass

def train_sgns(pairs, V, d, k, lr, epochs, seed, noise):
    pass

def cosine_sim(E):
    pass

def analogy(E, vocab, a, b, c):
    pass
`,
tests:md`import numpy as np
toks = "a b a c".split()
C = cooccurrence(toks, ["a", "b", "c"], 1)
assert C.tolist() == [[0, 2, 1], [2, 0, 0], [1, 0, 0]], "symmetric window counts"
P = ppmi(np.array([[0, 4.0], [4.0, 2.0]]))
assert abs(P[0, 1] - np.log((4 / 10) / ((4 / 10) * (6 / 10)))) < 1e-12 and P[1, 1] == 0 and P[0, 0] == 0, "PPMI: clip negative PMI and treat zero counts as 0"
rng = np.random.default_rng(0)
v = rng.normal(size=5); up = rng.normal(size=5); Un = rng.normal(size=(3, 5))
L, dv, du, dU = sgns_loss_grad(v, up, Un)
def num(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        e = np.zeros_like(x); e[i] = h; g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g
assert np.allclose(dv, num(lambda z: sgns_loss_grad(z, up, Un)[0], v), atol=1e-7), "dv"
assert np.allclose(du, num(lambda z: sgns_loss_grad(v, z, Un)[0], up), atol=1e-7), "du_pos"
assert np.allclose(dU, num(lambda z: sgns_loss_grad(v, up, z)[0], Un), atol=1e-7), "dU_neg"
groups = [["cat", "dog", "horse", "cow"], ["red", "green", "blue", "pink"], ["run", "walk", "swim", "jump"]]
vocab = [w for g in groups for w in g]
idx = {w: i for i, w in enumerate(vocab)}
corpus = []
for _ in range(600):
    g = groups[rng.integers(3)]
    corpus += list(rng.choice(g, 5))
C = cooccurrence(corpus, vocab, 2)
E = svd_embeddings(ppmi(C), 3)
S = cosine_sim(E)
same = np.mean([S[idx[a], idx[b]] for g in groups for a in g for b in g if a != b])
diff = np.mean([S[idx[a], idx[b]] for g1 in groups for g2 in groups if g1 is not g2 for a in g1 for b in g2])
assert same > diff + 0.5, f"PPMI-SVD embeddings should cluster by co-occurrence group: {same:.2f} vs {diff:.2f}"
ids = [idx[w] for w in corpus]
pairs = [(ids[i], ids[j]) for i in range(len(ids)) for j in range(max(0, i - 2), min(len(ids), i + 3)) if j != i][:6000]
freq = np.bincount(ids, minlength=len(vocab)) ** 0.75; noise = freq / freq.sum()
Win, Wout = train_sgns(pairs, len(vocab), 8, 3, 0.05, 2, 1, noise)
S2 = cosine_sim(Win)
same2 = np.mean([S2[idx[a], idx[b]] for g in groups for a in g for b in g if a != b])
diff2 = np.mean([S2[idx[a], idx[b]] for g1 in groups for g2 in groups if g1 is not g2 for a in g1 for b in g2])
assert same2 > diff2 + 0.3, f"skip-gram embeddings should cluster too: {same2:.2f} vs {diff2:.2f}"
vv = ["man", "woman", "king", "queen", "apple"]
Em = np.array([[1, 0, 0.1], [1, 1, 0.1], [0, 0, 1.0], [0, 1, 1.0], [0.3, -0.2, -1.0]]) + np.array([2, 0, 0])
assert analogy(Em, vv, "man", "woman", "king") == "queen", "b - a + c, excluding the query words"
print("all good")
`,
solution:md`import numpy as np

def cooccurrence(tokens, vocab, window):
    idx = {w: i for i, w in enumerate(vocab)}
    C = np.zeros((len(vocab), len(vocab)))
    ids = [idx[t] for t in tokens]
    for i, a in enumerate(ids):
        for j in range(max(0, i - window), min(len(ids), i + window + 1)):
            if j != i:
                C[a, ids[j]] += 1
    return C

def ppmi(C):
    total = C.sum()
    pw = C.sum(axis=1, keepdims=True) / total
    pc = C.sum(axis=0, keepdims=True) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((C / total) / (pw * pc))
    pmi[~np.isfinite(pmi)] = 0
    return np.maximum(pmi, 0)

def svd_embeddings(M, k):
    U, S, Vt = np.linalg.svd(M)
    return U[:, :k] * np.sqrt(S[:k])

def sig(z):
    return 1 / (1 + np.exp(-z))

def sgns_loss_grad(v, u_pos, U_neg):
    sp = sig(u_pos @ v)
    sn = sig(-(U_neg @ v))
    loss = -np.log(sp) - np.sum(np.log(sn))
    dv = -(1 - sp) * u_pos + (1 - sn) @ U_neg
    du_pos = -(1 - sp) * v
    dU_neg = (1 - sn)[:, None] * v[None, :]
    return float(loss), dv, du_pos, dU_neg

def train_sgns(pairs, V, d, k, lr, epochs, seed, noise):
    rng = np.random.default_rng(seed)
    Win = rng.normal(0, 0.1, (V, d))
    Wout = np.zeros((V, d))
    for _ in range(epochs):
        for t in rng.permutation(len(pairs)):
            c, o = pairs[t]
            neg = rng.choice(V, size=k, p=noise)
            _, dv, du, dU = sgns_loss_grad(Win[c], Wout[o], Wout[neg])
            Win[c] -= lr * dv
            Wout[o] -= lr * du
            np.subtract.at(Wout, neg, lr * dU)
    return Win, Wout

def cosine_sim(E):
    N = E / np.linalg.norm(E, axis=1, keepdims=True)
    return N @ N.T

def analogy(E, vocab, a, b, c):
    idx = {w: i for i, w in enumerate(vocab)}
    N = E / np.linalg.norm(E, axis=1, keepdims=True)
    q = N[idx[b]] - N[idx[a]] + N[idx[c]]
    s = N @ q
    for w in (a, b, c):
        s[idx[w]] = -np.inf
    return vocab[int(np.argmax(s))]
`}},
{id:"nlp2",title:"Recurrent networks, backpropagation through time and LSTMs",
brief:md`
## Sequences need memory

Language, speech, music, sensor streams and DNA are **sequences**: their meaning depends on order, and their length varies. A feed-forward network takes a fixed-size input. A window of the last $k$ tokens (the neural $n$-gram model of module 5) helps, but no fixed $k$ is enough for "The keys to the cabinet in the hall *are* on the table", where the verb agrees with a noun six words back.

A **recurrent neural network** reads one element at a time and carries a hidden state forward:
$$h_t = \tanh(x_tW_x + h_{t-1}W_h + b).$$
The same weights are used at every step, so the network handles any length, and $h_t$ can in principle summarise everything seen so far. Outputs can be read at every step (tagging, language modelling) or only at the end (classification). Unrolled over $T$ steps, an RNN is a $T$-layer feed-forward network with shared weights, and that view explains both how to train it and why that is hard.

## Backpropagation through time

Training an unrolled RNN is ordinary backpropagation on the unrolled graph, called **backpropagation through time** (BPTT). Going backwards from the last step, the gradient reaching $h_t$ has two sources: the loss at step $t$ directly, and the gradient flowing back from $h_{t+1}$. Because the weights are shared, their gradient is the **sum** of contributions from every time step. Memory grows with $T$, since all hidden states must be stored, so long sequences are trained with **truncated BPTT**: forward through the whole stream, but backpropagate only through windows of, say, 100 steps.

:::check In BPTT, why is $\partial L/\partial W_h$ a sum over time steps?
$W_h$ is used at every step. By the multivariable chain rule, the total derivative sums the contribution of each use, exactly as a node used twice in an autodiff graph accumulates its gradient (DE 401 module 2).
:::

## Vanishing and exploding gradients

The gradient from step $T$ back to step $t$ passes through the product of Jacobians
$$\frac{\partial h_T}{\partial h_t} = \prod_{s=t+1}^T\operatorname{diag}\big(1 - h_s^2\big)W_h^\top.$$
For a linear RNN this is just a power of $W_h$ (the proof exercise). If the largest singular value is below 1, the product shrinks exponentially: **vanishing gradients**, and the network cannot learn dependencies more than a few dozen steps long. If it is above 1, the product can grow exponentially: **exploding gradients**, and one bad step destroys training. Bengio, Simard and Frasconi (1994) identified the problem; Pascanu et al. (2013) analysed it geometrically.

Exploding gradients have a simple fix: **gradient clipping**. If the global gradient norm exceeds a threshold, rescale the whole gradient to that norm, preserving its direction. Every large model is trained with it to this day. Vanishing gradients need an architectural fix.

## LSTMs: a protected memory

The **long short-term memory** (Hochreiter and Schmidhuber, 1997, with the forget gate added by Gers et al., 2000) adds a **cell state** $c_t$ alongside $h_t$, updated additively and controlled by three sigmoid **gates**:
$$\begin{aligned}
i_t, f_t, o_t &= \sigma(\cdot),\ \sigma(\cdot),\ \sigma(\cdot)\quad\text{(input, forget, output gates)},\qquad g_t = \tanh(\cdot),\\
c_t &= f_t\odot c_{t-1} + i_t\odot g_t,\qquad h_t = o_t\odot\tanh(c_t),
\end{aligned}$$
where each $(\cdot)$ is an affine function of $[x_t, h_{t-1}]$. Along the cell path, $\partial c_t/\partial c_{t-1} = \operatorname{diag}(f_t)$, with no weight matrix and no squashing. When the forget gate is near 1 and the input gate near 0, the cell carries information unchanged for hundreds of steps: the "constant error carousel". Initialising the forget-gate bias to about 1 or 2 is a standard trick to start in that regime.

The **GRU** (Cho et al., 2014) merges the cell and hidden state and uses two gates, update and reset, with similar performance and fewer parameters.

:::pitfall Gates are not magic
LSTMs extend the usable memory from tens to hundreds of steps, not to thousands. Gradients still decay when gates are below 1, and in practice LSTM language models make little use of context beyond about 200 tokens (Khandelwal et al., 2018). The architecture that removed the limit, by letting every position read every other directly, is the transformer.
:::

## What recurrent networks did

From about 2014 to 2018, LSTMs were the state of the art in almost every sequence task: speech recognition, handwriting recognition, machine translation (module 3) and language modelling. Karpathy's essay shows a character-level LSTM learning to write plausible Shakespeare, LaTeX and C code, and finding individual cells that track quotes or line length. Linzen et al. (2016) showed LSTMs could learn subject–verb agreement across intervening nouns, evidence that they learn some syntax without being told.

Their weakness was speed: step $t$ cannot be computed before step $t - 1$, so training on a GPU cannot parallelise across time. Transformers (DE 404) parallelise over the whole sequence. Recently, **state-space models** and linear recurrences such as Mamba and RWKV have brought recurrence back, designed so that training *can* parallelise (with a scan) while inference keeps the RNN's constant memory per step.

:::example Bidirectional and stacked RNNs
For tasks where the whole input is available, such as tagging or encoding a sentence for translation, run one RNN left to right and another right to left, and concatenate their states, so each position sees both its past and future context. Stack two to four such layers, each reading the previous layer's states. ELMo (module 5) was a two-layer bidirectional LSTM language model whose states served as contextual word vectors.
:::

## In the lab

You will implement an RNN's forward pass and full backpropagation through time (checked by finite differences for every parameter and the initial state), use it to watch gradients vanish over 60 steps, implement an LSTM cell and verify that it can hold a value for 100 steps, and write global-norm gradient clipping.
`,
read:[
{min:150,t:"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, chapter on RNNs and LSTMs",u:"https://web.stanford.edu/~jurafsky/slp3/",req:true},
{min:30,t:"Olah, Understanding LSTM Networks (2015)",u:"https://colah.github.io/posts/2015-08-Understanding-LSTMs/",req:true},
{min:45,t:"Pascanu, Mikolov and Bengio, On the difficulty of training recurrent neural networks (2013)",u:"https://arxiv.org/abs/1211.5063",req:true},
{min:30,t:"Karpathy, The Unreasonable Effectiveness of Recurrent Neural Networks (2015)",u:"https://karpathy.github.io/2015/05/21/rnn-effectiveness/",req:false},
{min:60,t:"Hochreiter and Schmidhuber, Long Short-Term Memory (1997)",u:"https://doi.org/10.1162/neco.1997.9.8.1735",req:false}],
ex:[
{t:"num",q:md`How many parameters does a vanilla RNN layer with input size 100 and hidden size 256 have (input weights, recurrent weights and bias)?`,a:91392,tol:0,why:md`$100\cdot256 + 256\cdot256 + 256 = 91{,}392$.`},
{t:"num",q:md`How many parameters does an LSTM layer with input size 100 and hidden size 256 have (one bias per gate)?`,a:365568,tol:0,why:md`Four gates, each the size of a vanilla RNN layer: $4\times91{,}392$.`},
{t:"num",q:md`A gradient passes back through 50 time steps, and each step's Jacobian shrinks it by a factor of 0.9. What fraction survives? (4 significant figures)`,a:0.005154,tol:5e-5,why:md`$0.9^{50}\approx0.0052$. Over 200 steps it would be about $7\times10^{-10}$.`},
{t:"mc",q:md`Why does an LSTM suffer much less from vanishing gradients than a vanilla RNN?`,o:[md`Its cell state is updated additively, $c_t = f_t\odot c_{t-1} + i_t\odot g_t$, so the gradient along the cell path is scaled by the forget gate, which can stay near 1`,"It uses ReLU activations","It has more parameters","It processes the sequence backwards"],a:0,why:md`Hochreiter and Schmidhuber's "constant error carousel": no repeated matrix multiplication or squashing on the cell path. The same idea reappears in residual connections.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Backpropagation through time needs memory proportional to the sequence length","Truncated BPTT limits how far back the gradient can carry credit","Gradient clipping addresses exploding gradients, not vanishing ones","RNNs process the positions of a training sequence in parallel","A GRU has fewer gates than an LSTM"],a:[0,1,2,4],why:md`An RNN's hidden state at step $t$ depends on step $t - 1$, so training is sequential in time. This is the bottleneck transformers removed (DE 404).`},
{t:"proof",q:md`For the linear RNN $h_t = Wh_{t-1} + Ux_t$, prove that $\partial h_T/\partial h_t = W^{T-t}$. Deduce that if $\|W\|_2 = \rho < 1$ the gradient norm is at most $\rho^{T-t}$, and that if $W$ is symmetric with an eigenvalue $\lambda > 1$, some gradient component grows like $\lambda^{T-t}$.`,sol:md`Since $h_s$ depends on $h_{s-1}$ only through $Wh_{s-1}$, $\partial h_s/\partial h_{s-1} = W$, and by the chain rule $\partial h_T/\partial h_t = \prod_{s=t+1}^TW = W^{T-t}$.

For the spectral norm, submultiplicativity gives $\|W^{T-t}\|_2\le\|W\|_2^{T-t} = \rho^{T-t}$, which vanishes exponentially.

If $W$ is symmetric with eigenvector $q$ for eigenvalue $\lambda > 1$, then $W^{T-t}q = \lambda^{T-t}q$, so an upstream gradient with a component along $q$ is amplified by $\lambda^{T-t}$. With a nonlinearity, the Jacobian becomes $\operatorname{diag}(\phi'(\cdot))W$ at each step; for tanh, $|\phi'|\le1$, so the vanishing bound still applies (Pascanu et al., 2013). ∎`}
],
lab:{title:"Lab: an RNN with backpropagation through time, an LSTM cell and gradient clipping",pkgs:["numpy"],
prompt:md`1. \`rnn_forward(xs, h0, Wx, Wh, b)\`: $h_t = \tanh(x_tW_x + h_{t-1}W_h + b)$ for a single sequence \`xs\` of shape \`(T, D)\`. Return all hidden states as a \`(T, H)\` array.
2. \`rnn_bptt(xs, hs, h0, Wx, Wh, dhs)\`: given \`dhs[t]\` $= \partial L/\partial h_t$ from the loss directly, return \`(dWx, dWh, db, dh0)\`, accumulating the gradient flowing back through time.
3. \`sigmoid(z)\` and \`lstm_step(x, h, c, W, b)\`: \`W\` has shape \`(D + H, 4H)\` acting on the concatenation of \`x\` and \`h\`; the four blocks of the pre-activation are, in order, the input gate, forget gate, output gate and candidate. Return \`(h_new, c_new)\`.
4. \`clip_grad_norm(grads, max_norm)\`: rescale a list of arrays so their combined norm is at most \`max_norm\`. Return \`(clipped, total_norm_before)\`.

The tests check BPTT against finite differences, then use it to show gradients vanishing through 60 steps, and show an LSTM holding a value for 100 steps.`,
starter:md`import numpy as np

def rnn_forward(xs, h0, Wx, Wh, b):
    pass

def rnn_bptt(xs, hs, h0, Wx, Wh, dhs):
    pass

def sigmoid(z):
    pass

def lstm_step(x, h, c, W, b):
    pass

def clip_grad_norm(grads, max_norm):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
T, D, H = 6, 3, 4
xs = rng.normal(size=(T, D)); h0 = rng.normal(size=H)
Wx = rng.normal(size=(D, H)) * 0.5; Wh = rng.normal(size=(H, H)) * 0.5; b = rng.normal(size=H) * 0.1
hs = rnn_forward(xs, h0, Wx, Wh, b)
assert hs.shape == (T, H) and np.allclose(hs[0], np.tanh(xs[0] @ Wx + h0 @ Wh + b))
G = rng.normal(size=(T, H))
loss = lambda Wx_, Wh_, b_, h0_: np.sum(rnn_forward(xs, h0_, Wx_, Wh_, b_) * G)
dWx, dWh, db, dh0 = rnn_bptt(xs, hs, h0, Wx, Wh, G)
def num(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        e = np.zeros_like(x); e[i] = h; g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g
assert np.allclose(dWx, num(lambda z: loss(z, Wh, b, h0), Wx), atol=1e-6), "dWx"
assert np.allclose(dWh, num(lambda z: loss(Wx, z, b, h0), Wh), atol=1e-6), "dWh"
assert np.allclose(db, num(lambda z: loss(Wx, Wh, z, h0), b), atol=1e-6), "db"
assert np.allclose(dh0, num(lambda z: loss(Wx, Wh, b, z), h0), atol=1e-6), "dh0"
def grad_to_start(scale, T=60):
    r = np.random.default_rng(1)
    Q, _ = np.linalg.qr(r.normal(size=(8, 8)))
    Whs = scale * Q
    x = 0.01 * r.normal(size=(T, 2)); Wxs = r.normal(size=(2, 8)); hz = np.zeros(8)
    h = rnn_forward(x, hz, Wxs, Whs, np.zeros(8))
    d = np.zeros((T, 8)); d[-1] = 1
    return np.linalg.norm(rnn_bptt(x, h, hz, Wxs, Whs, d)[3])
assert grad_to_start(0.5) < 1e-15, "with recurrent gain 0.5, the gradient reaching step 0 vanishes"
assert grad_to_start(1.0) > 0.5, "with an orthogonal recurrence and small activations, it survives"
W = rng.normal(size=(D + H, 4 * H)) * 0.3; bl = rng.normal(size=4 * H) * 0.1
h1, c1 = lstm_step(xs[0], h0, np.ones(H), W, bl)
z = np.concatenate([xs[0], h0]) @ W + bl
s = lambda q: 1 / (1 + np.exp(-q))
cref = s(z[H:2 * H]) * 1 + s(z[:H]) * np.tanh(z[3 * H:])
assert np.allclose(c1, cref) and np.allclose(h1, s(z[2 * H:3 * H]) * np.tanh(cref)), "gate order: input, forget, output, candidate"
bm = np.zeros(4 * H); bm[H:2 * H] = 6; bm[:H] = -6
c = np.full(H, 2.0); h = np.zeros(H)
for t in range(100):
    h, c = lstm_step(0.1 * rng.normal(size=D), h, c, 0.01 * W, bm)
assert np.all(np.abs(c - 2.0) < 1.0), f"with the forget gate open and the input gate shut, the cell remembers for 100 steps: {c}"
g = [np.full((2, 2), 3.0), np.full(3, 4.0)]
cl, tot = clip_grad_norm(g, 1.0)
assert abs(tot - np.sqrt(4 * 9 + 3 * 16)) < 1e-12 and abs(np.sqrt(sum(np.sum(q * q) for q in cl)) - 1) < 1e-12, "rescale all gradients together to the max norm"
assert np.allclose(clip_grad_norm(g, 100.0)[0][1], g[1]) and np.allclose(cl[0] / g[0], cl[1][0] / g[1][0]), "clipping preserves direction"
print("all good")
`,
solution:md`import numpy as np

def rnn_forward(xs, h0, Wx, Wh, b):
    hs = []
    h = h0
    for x in xs:
        h = np.tanh(x @ Wx + h @ Wh + b)
        hs.append(h)
    return np.array(hs)

def rnn_bptt(xs, hs, h0, Wx, Wh, dhs):
    dWx = np.zeros_like(Wx); dWh = np.zeros_like(Wh); db = np.zeros(Wh.shape[0])
    dh_next = np.zeros_like(h0)
    for t in range(len(xs) - 1, -1, -1):
        dh = dhs[t] + dh_next
        dz = dh * (1 - hs[t] ** 2)
        h_prev = hs[t - 1] if t > 0 else h0
        dWx += np.outer(xs[t], dz)
        dWh += np.outer(h_prev, dz)
        db += dz
        dh_next = dz @ Wh.T
    return dWx, dWh, db, dh_next

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def lstm_step(x, h, c, W, b):
    H = h.shape[0]
    z = np.concatenate([x, h]) @ W + b
    i, f, o, g = sigmoid(z[:H]), sigmoid(z[H:2 * H]), sigmoid(z[2 * H:3 * H]), np.tanh(z[3 * H:])
    c = f * c + i * g
    return o * np.tanh(c), c

def clip_grad_norm(grads, max_norm):
    total = np.sqrt(sum(np.sum(g * g) for g in grads))
    if total <= max_norm:
        return [g.copy() for g in grads], float(total)
    return [g * (max_norm / total) for g in grads], float(total)
`}},
{id:"nlp3",title:"Sequence-to-sequence models, attention and decoding",
brief:md`
## Mapping sequences to sequences

Translation, summarisation, speech recognition and question answering all map an input sequence to an output sequence of different length. **Sequence-to-sequence** models (Sutskever, Vinyals and Le, 2014; Cho et al., 2014) solve this with two networks. An **encoder** RNN reads the source and compresses it into its final hidden state; a **decoder** RNN, initialised with that state, generates the target one token at a time, each conditioned on the tokens before it:
$$p(y\mid x) = \prod_{t=1}^{|y|}p(y_t\mid y_{<t}, x).$$
Trained end to end on sentence pairs, a deep LSTM seq2seq model matched phrase-based statistical translation systems that had taken decades of engineering. Sutskever et al. found one odd trick that helped a lot: reversing the source sentence, so the first source words sat close to the first target words.

## Training: teacher forcing

During training, the decoder is fed the **gold** previous token at every step rather than its own prediction (**teacher forcing**), and the loss is the sum of per-token cross-entropies. This makes training parallel across target positions in principle, stable, and efficient. The cost is **exposure bias**: at test time the model conditions on its own, possibly wrong, outputs, a situation it never saw in training, and errors can compound.

## Attention

That reversing trick hinted at the real problem: the whole source had to pass through one fixed-size vector. Quality dropped on long sentences. Bahdanau, Cho and Bengio (2015) let the decoder look back at all encoder states. At each decoder step $t$, with decoder state $s_t$ and encoder states $h_1, \ldots, h_n$:
$$e_{tj} = v^\top\tanh(W s_t + U h_j),\qquad\alpha_{tj} = \frac{e^{e_{tj}}}{\sum_ke^{e_{tk}}},\qquad c_t = \sum_j\alpha_{tj}h_j.$$
The **context vector** $c_t$ is a weighted average of the source states, recomputed for every output token, and it joins $s_t$ in predicting $y_t$. The weights $\alpha_{tj}$ are a soft, differentiable **alignment**, learned without supervision, and plotting them shows them tracking word correspondences, including reorderings such as French adjective–noun order. Luong et al. (2015) simplified the score to a dot product, $s_t^\top h_j$, which leads directly to the scaled dot-product attention of the transformer.

:::check In attention, what plays the roles of "query", "keys" and "values"?
The decoder state $s_t$ is the query; the encoder states are both the keys (compared with the query to produce weights) and the values (averaged with those weights). The transformer separates keys from values with different learned projections, and lets every position query every other: self-attention.
:::

## Decoding

At test time we want $\arg\max_yp(y\mid x)$, a search over exponentially many sequences. **Greedy decoding** takes the most probable token at each step; it is fast but can commit early to a prefix that leads nowhere good. **Beam search** keeps the $B$ highest-scoring partial hypotheses at each step, expands each by every possible token, and keeps the best $B$ of the results, setting aside hypotheses that emit end-of-sequence. Typical widths are 4 to 10.

:::pitfall Length bias, and the beam search curse
Every extra token multiplies in a probability below 1, so unnormalised scores favour short outputs (the proof exercise). Normalise by length, $\log p(y)/|y|^\alpha$ with $\alpha$ around 0.6 to 1, or GNMT's $((5 + |y|)/6)^\alpha$. And wider is not always better: translation quality often *drops* for very large beams (Koehn and Knowles, 2017), and Stahlberg and Byrne (2019) found that exact search often returns the empty translation. The model's mode is not the best translation, a mismatch that returns, sharply, in module 6.
:::

## Evaluation: BLEU

Human evaluation is the gold standard and is slow. **BLEU** (Papineni et al., 2002) compares a candidate with one or more references through modified $n$-gram precision: for each $n$ from 1 to 4, the fraction of candidate $n$-grams that appear in a reference, with counts **clipped** at the maximum count in any reference (so "the the the the" doesn't score perfectly against "the cat"). BLEU combines the four precisions with a geometric mean and multiplies by a **brevity penalty** $\min(1, e^{1 - r/c})$ for candidates shorter than the references:
$$\text{BLEU} = \text{BP}\cdot\exp\Big(\tfrac14\sum_{n=1}^4\log p_n\Big).$$
BLEU is computed over a whole corpus, summing counts before dividing; averaging sentence-level BLEU gives a different, noisier number.

:::example Report BLEU properly
BLEU depends on tokenisation, casing and the reference set, and differences between papers of a point or two were often just preprocessing (Post, 2018). Use **sacreBLEU**, which standardises all of this and prints a signature string, and report confidence intervals with paired bootstrap resampling (DE 201). Metrics based on characters (chrF) or learned from human judgements (COMET) correlate better with humans and are now reported alongside BLEU.
:::

## Why this module matters

Seq2seq with attention was the bridge between the recurrent era and today. The encoder–decoder structure survives in T5 and Whisper; attention became the transformer's only mechanism; beam search and its pathologies inform every discussion of decoding; and the evaluation problem, how to score free text automatically, has only grown harder with large language models.

## In the lab

You will implement Bahdanau attention, greedy decoding and beam search with length normalisation (on a model built so that greedy fails and beam succeeds), and corpus-level BLEU with clipping, multiple references and the brevity penalty, checked against hand-computed values.
`,
read:[
{min:45,t:"Sutskever, Vinyals and Le, Sequence to Sequence Learning with Neural Networks (2014)",u:"https://arxiv.org/abs/1409.3215",req:true},
{min:45,t:"Bahdanau, Cho and Bengio, Neural Machine Translation by Jointly Learning to Align and Translate (2015)",u:"https://arxiv.org/abs/1409.0473",req:true},
{min:45,t:"Papineni, Roukos, Ward and Zhu, BLEU: a Method for Automatic Evaluation of Machine Translation (2002)",u:"https://aclanthology.org/P02-1040/",req:true},
{min:20,t:"Post, A Call for Clarity in Reporting BLEU Scores (2018)",u:"https://aclanthology.org/W18-6319/",req:false},
{min:120,t:"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, chapter on machine translation",u:"https://web.stanford.edu/~jurafsky/slp3/",req:false}],
ex:[
{t:"num",q:md`A candidate translation has 18 tokens and its reference has 20. What is BLEU's brevity penalty? (4 decimal places)`,a:0.894839,tol:2e-4,why:md`$\exp(1 - 20/18) = e^{-1/9}\approx0.8948$.`},
{t:"num",q:md`Beam search with width 4 over a vocabulary of 32,000 tokens. How many candidate extensions are scored at each step, before pruning?`,a:128000,tol:0,why:md`$4\times32{,}000$. In practice each beam's top candidates are found with a partial sort.`},
{t:"num",q:md`What is the clipped (modified) unigram precision of the candidate "the the the the" against the reference "the cat"?`,a:0.25,tol:1e-9,why:md`"the" appears once in the reference, so only one of the four candidate tokens counts. Without clipping the precision would be a meaningless 1.`},
{t:"mc",q:md`What problem did Bahdanau et al.'s attention solve in sequence-to-sequence models?`,o:["The encoder had to squeeze the whole source sentence into one fixed-size vector, and quality fell on long sentences","Training was too slow on GPUs","The decoder could not produce rare words","The models could not be trained end to end"],a:0,why:md`Attention lets the decoder consult every encoder state at every step, with learned weights that turned out to resemble word alignments.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Beam search is guaranteed to find the highest-probability output","Teacher forcing feeds the ground-truth previous token to the decoder during training","Exposure bias is the mismatch between training on gold prefixes and generating from the model's own prefixes","Without length normalisation, beam search favours short outputs","BLEU correlates perfectly with human judgements of translation quality"],a:[1,2,3],why:md`Beam search is a heuristic; exact search is intractable, and Stahlberg and Byrne (2019) found the exact mode of NMT models is often the empty string. BLEU correlates only moderately with human judgement at the sentence level.`},
{t:"proof",q:md`For an autoregressive model, prove that $\log p(y_{1:t+1}\mid x)\le\log p(y_{1:t}\mid x)$ for every extension, and explain why this biases unnormalised beam search toward short outputs.`,sol:md`By the chain rule of probability, $\log p(y_{1:t+1}\mid x) = \log p(y_{1:t}\mid x) + \log p(y_{t+1}\mid y_{1:t}, x)$, and the last term is at most 0 because a probability is at most 1. So every additional token can only lower the score.

In beam search, a hypothesis that emits end-of-sequence early stops accumulating negative terms, while longer hypotheses keep paying, so short outputs win unless the model is very confident about every later token. Dividing by length (or GNMT's $((5 + |y|)/6)^\alpha$) compares average per-token log-probabilities instead. ∎`}
],
lab:{title:"Lab: additive attention, greedy and beam search, and BLEU",pkgs:["numpy"],
prompt:md`1. \`additive_attention(s, Hs, Wa, Ua, va)\`: Bahdanau attention for decoder state \`s\` over encoder states \`Hs\` (rows): scores $v_a^\top\tanh(W_a^\top s + U_a^\top h_j)$, computed as \`np.tanh(s @ Wa + Hs @ Ua) @ va\`. Return \`(context, weights)\`.
2. \`greedy_decode(logprob_fn, bos, eos, max_len)\`: \`logprob_fn(prefix_tuple)\` returns an array of next-token log-probabilities. Return \`(sequence, total_logprob)\`, with the sequence starting at \`bos\`.
3. \`beam_search(logprob_fn, bos, eos, beam, max_len, alpha=0.0)\`: keep the \`beam\` best unfinished hypotheses at each step; set finished ones aside. Choose the finished hypothesis with the best score divided by $(\text{length})^\alpha$, where length counts generated tokens (including \`eos\`). Return \`(sequence, total_logprob)\`.
4. \`ngrams(tokens, n)\` as a \`Counter\`, and \`corpus_bleu(cands, refs, max_n=4)\`: corpus-level BLEU with counts clipped by the maximum count in any reference, uniform weights, and the brevity penalty using, for each sentence, the reference length closest to the candidate's (shorter on ties). Return 0 if any n-gram precision is zero.`,
starter:md`import math
from collections import Counter
import numpy as np

def additive_attention(s, Hs, Wa, Ua, va):
    pass

def greedy_decode(logprob_fn, bos, eos, max_len):
    pass

def beam_search(logprob_fn, bos, eos, beam, max_len, alpha=0.0):
    pass

def ngrams(tokens, n):
    pass

def corpus_bleu(cands, refs, max_n=4):
    pass
`,
tests:md`import math
import numpy as np
rng = np.random.default_rng(0)
s = rng.normal(size=4); Hs = rng.normal(size=(6, 5)); Wa = rng.normal(size=(4, 3)); Ua = rng.normal(size=(5, 3)); va = rng.normal(size=3)
ctx, a = additive_attention(s, Hs, Wa, Ua, va)
e = np.array([va @ np.tanh(Wa.T @ s + Ua.T @ h) for h in Hs])
assert np.allclose(a, np.exp(e) / np.exp(e).sum()) and np.allclose(ctx, a @ Hs), "Bahdanau attention: softmax of v^T tanh(W s + U h_j)"
V, BOS, EOS = 5, 0, 1
table = {(0,): [-9, -9, np.log(0.6), np.log(0.4), -9],
         (0, 2): [-9, np.log(0.3), np.log(0.35), np.log(0.35), -9],
         (0, 3): [-9, np.log(0.9), np.log(0.05), np.log(0.05), -9]}
def lm(prefix):
    return np.array(table.get(prefix, [-9, 0.0, -9, -9, -9]), float)
g, gs = greedy_decode(lm, BOS, EOS, 5)
assert g[:2] == [0, 2], "greedy takes the locally best first token"
bseq, bs = beam_search(lm, BOS, EOS, 2, 5)
assert bseq == [0, 3, 1] and abs(bs - np.log(0.4 * 0.9)) < 1e-9, "beam search with width 2 finds the better sequence greedy missed"
assert bs > gs, "beam's score beats greedy's here"
assert beam_search(lm, BOS, EOS, 1, 5)[0][:2] == [0, 2], "beam width 1 is greedy"
long_tab = {(0,): [-9, np.log(0.5), np.log(0.5), -9, -9], (0, 2): [-9, np.log(0.9), np.log(0.1), -9, -9]}
lm2 = lambda p: np.array(long_tab.get(p, [-9, 0.0, -9, -9, -9]), float)
assert beam_search(lm2, BOS, EOS, 3, 5, alpha=0.0)[0] == [0, 1], "without normalisation, short outputs win ties"
assert beam_search(lm2, BOS, EOS, 3, 5, alpha=1.0)[0] == [0, 2, 1], "dividing by length favours the longer, per-token likelier output"
c = "the cat sat on the mat".split(); r = "the cat is on the mat".split()
assert ngrams(c, 2)[("the", "cat")] == 1 and sum(ngrams(c, 3).values()) == 4
assert abs(corpus_bleu([c], [[r]], 3) - 0.5) < 1e-12, "BLEU-3 here is (5/6 * 3/5 * 1/4)^(1/3) = 0.5"
assert corpus_bleu([c], [[r]], 4) == 0.0, "no matching 4-grams: unsmoothed BLEU-4 is 0"
assert abs(corpus_bleu([["the", "cat"]], [[c]], 2) - math.exp(1 - 6 / 2)) < 1e-12, "brevity penalty exp(1 - r/c) for short candidates"
assert abs(corpus_bleu([["the", "the", "the"]], [[["the", "cat"]]], 1) - 1 / 3) < 1e-12, "clip counts by the reference count"
assert corpus_bleu([c, r], [[r], [r, c]], 4) < 1 and corpus_bleu([r], [[c, r]], 4) == 1.0, "multiple references: clip by the max count across references"
print("all good")
`,
solution:md`import math
from collections import Counter
import numpy as np

def additive_attention(s, Hs, Wa, Ua, va):
    e = np.tanh(s @ Wa + Hs @ Ua) @ va
    e = e - e.max()
    a = np.exp(e) / np.exp(e).sum()
    return a @ Hs, a

def greedy_decode(logprob_fn, bos, eos, max_len):
    seq, score = [bos], 0.0
    for _ in range(max_len):
        lp = logprob_fn(tuple(seq))
        t = int(np.argmax(lp))
        seq.append(t); score += float(lp[t])
        if t == eos:
            break
    return seq, score

def beam_search(logprob_fn, bos, eos, beam, max_len, alpha=0.0):
    beams = [((bos,), 0.0)]
    done = []
    for _ in range(max_len):
        cand = []
        for seq, sc in beams:
            lp = logprob_fn(seq)
            for t in np.argsort(-lp)[:beam]:
                cand.append((seq + (int(t),), sc + float(lp[t])))
        cand.sort(key=lambda z: -z[1])
        beams = []
        for seq, sc in cand:
            if seq[-1] == eos:
                done.append((seq, sc))
            else:
                beams.append((seq, sc))
            if len(beams) == beam:
                break
        if not beams:
            break
    if not done:
        done = beams
    norm = lambda z: z[1] / (len(z[0]) - 1) ** alpha
    best = max(done, key=norm)
    return list(best[0]), best[1]

def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

def corpus_bleu(cands, refs, max_n=4):
    match = [0] * max_n; total = [0] * max_n
    c_len = r_len = 0
    for c, rs in zip(cands, refs):
        c_len += len(c)
        r_len += min((abs(len(r) - len(c)), len(r)) for r in rs)[1]
        for n in range(1, max_n + 1):
            cn = ngrams(c, n)
            mx = Counter()
            for r in rs:
                for g, k in ngrams(r, n).items():
                    mx[g] = max(mx[g], k)
            match[n - 1] += sum(min(k, mx[g]) for g, k in cn.items())
            total[n - 1] += max(len(c) - n + 1, 0)
    if min(match) == 0:
        return 0.0
    logp = sum(math.log(m / t) for m, t in zip(match, total)) / max_n
    bp = 1.0 if c_len > r_len else math.exp(1 - r_len / c_len)
    return bp * math.exp(logp)
`}},
{id:"nlp4",title:"Linguistic structure: syntax and parsing",
brief:md`
## Why structure?

"I saw the man with the telescope" has two meanings: I used the telescope, or the man had it. The words are identical; what differs is their **structure**, how they group and depend on each other. Linguistics describes this structure in two complementary ways, and NLP built parsers for both. Even in the age of end-to-end models, structure matters: it is how we test what models have learned, it underlies semantic parsing and code generation, and parsing algorithms are classic dynamic programming you should be able to write.

## Constituency grammars

A **context-free grammar** (Chomsky, 1956) describes how phrases nest: a sentence is a noun phrase followed by a verb phrase ($S\to NP\ VP$), a verb phrase can be a verb and a noun phrase ($VP\to V\ NP$) or a verb phrase followed by a prepositional phrase ($VP\to VP\ PP$), and so on. A **parse tree** records one derivation. Ambiguous sentences have several trees; the telescope sentence has two, one attaching the PP to the verb phrase and one to the noun phrase.

A **probabilistic CFG** gives each rule a probability, with the rules for each left-hand side summing to 1, and scores a tree by the product of its rules' probabilities. To find the best tree, the **CKY algorithm** requires the grammar in **Chomsky normal form** (every rule is $A\to B\,C$ or $A\to\text{word}$) and fills a chart bottom-up: for each span $(i, j)$ and each nonterminal $A$, the best score of $A$ deriving words $i$ to $j$ is
$$\delta(i, j, A) = \max_{A\to BC,\ i<k<j}P(A\to BC)\,\delta(i, k, B)\,\delta(k, j, C).$$
That is $O(n^3|G|)$ time, against the exponentially many trees (the Catalan numbers grow like $4^n$). Replacing max with sum gives the **inside algorithm**, which computes the total probability of the sentence; with an outside pass it yields expected rule counts for EM training of the grammar (DE 302 module 5).

:::check What independence assumption makes CKY's dynamic programme valid?
Context-freeness: the probability of how $A$ expands over words $i$ to $j$ doesn't depend on anything outside that span. That assumption is also PCFGs' main weakness; it is why "lexicalised" and latent-annotation grammars, and later neural span scorers, did much better.
:::

## Dependency grammars

A **dependency tree** links each word directly to its **head**: in "she ate fish", "ate" is the root, with "she" as its subject and "fish" as its object. There are no phrase nodes, just $n$ labelled arcs. Dependencies are closer to meaning (who did what to whom), handle free word order more naturally, and are the basis of **Universal Dependencies**, a consistent annotation scheme across more than 100 languages.

A tree is **projective** if no arcs cross when drawn above the sentence. English is mostly projective; Czech, Dutch and German have frequent non-projective constructions.

## Transition-based parsing

A **transition-based** parser builds the tree with a sequence of actions on a stack and a buffer, like a shift-reduce parser for a programming language. In the **arc-standard** system:

- SHIFT moves the next buffer word onto the stack;
- LEFT-ARC makes the top of the stack the head of the word below it, and pops that word;
- RIGHT-ARC makes the word below the top the head of the top, and pops the top.

Every projective tree corresponds to exactly $2n$ transitions (the proof exercise), and a classifier that predicts the next transition from the current configuration parses in **linear time**. To train it, you need an **oracle**: given the gold tree, which transition is correct at each step? For arc-standard, prefer LEFT-ARC when the gold tree says so, then RIGHT-ARC only once the top word has collected all its own dependents (otherwise it would be popped too early), and otherwise SHIFT.

:::pitfall Greedy parsing compounds errors
A greedy parser can't undo a transition, so one early mistake forces more. Remedies are beam search over transition sequences, **dynamic oracles** that teach the parser the best action from wrong configurations (Goldberg and Nivre, 2012), and graph-based parsers that score all arcs and find the maximum spanning tree globally.
:::

Chen and Manning (2014) replaced hand-engineered features with a small neural network over embeddings of the top stack and buffer words, giving a parser that was both more accurate and faster. Later biaffine graph-based parsers on top of BiLSTMs, and then pre-trained transformers, pushed English unlabelled attachment scores to about 97%.

## Do language models know syntax?

Nobody tells a language model about trees. Do they learn them anyway? **Probing** trains a small classifier to predict linguistic properties from a frozen model's representations. Hewitt and Manning's **structural probe** (2019) found a linear transformation under which squared distances between BERT's word vectors approximate distances in the parse tree, so whole syntax trees are approximately embedded in the representation geometry.

:::example Probing has pitfalls of its own
A powerful probe can learn the task itself rather than read it off the representation. Hewitt and Liang (2019) proposed **control tasks**: train the same probe to predict random labels assigned per word type. A good probe has high accuracy on the real task and low accuracy on the control. Causal methods, which intervene on representations and observe the behaviour change, give stronger evidence; they are the starting point of DE 505's mechanistic interpretability.
:::

## In the lab

You will implement Viterbi CKY with backpointers and the inside algorithm, checking both on the telescope sentence by hand, a projectivity test, the arc-standard oracle and a transition replayer (checked on 200 random projective trees), and unlabelled attachment score.
`,
read:[
{min:150,t:"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, chapters on constituency grammars, constituency parsing and dependency parsing",u:"https://web.stanford.edu/~jurafsky/slp3/",req:true},
{min:45,t:"Chen and Manning, A Fast and Accurate Dependency Parser using Neural Networks (2014)",u:"https://aclanthology.org/D14-1082/",req:true},
{min:45,t:"Hewitt and Manning, A Structural Probe for Finding Syntax in Word Representations (2019)",u:"https://aclanthology.org/N19-1419/",req:true},
{min:60,t:"Nivre, Algorithms for Deterministic Incremental Dependency Parsing (2008)",u:"https://aclanthology.org/J08-4003/",req:false},
{min:30,t:"Linzen, Dupoux and Goldberg, Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies (2016)",u:"https://arxiv.org/abs/1611.01368",req:false}],
ex:[
{t:"num",q:md`How many distinct binary-branching trees have 6 leaves (words) in a fixed order?`,a:42,tol:0,why:md`The Catalan number $C_5 = 42$. The count grows like $4^n$, which is why parsers need dynamic programming.`},
{t:"num",q:md`CKY considers every split point $k$ of every span $(i, j)$ with $0\le i < k < j\le n$. How many such triples are there for a 10-word sentence?`,a:165,tol:0,why:md`$\binom{11}{3} = 165$. In general $\binom{n+1}{3}$, which is $\Theta(n^3)$.`},
{t:"num",q:md`How many transitions does the arc-standard system take to parse a 15-word sentence?`,a:30,tol:0,why:md`Exactly $2n$: every word is shifted once and receives its head through exactly one arc transition.`},
{t:"mc",q:md`What makes a dependency tree projective?`,o:["No two arcs cross when drawn above the sentence","Every word has exactly one head","The root is the first word","Every arc points to the right"],a:0,why:md`Every dependency tree has one head per word. Projectivity is the extra no-crossing condition; non-projective trees are common in languages with freer word order, such as Czech or Dutch.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A PCFG applies the same rule probability regardless of where the rule is used","CKY requires the grammar in Chomsky normal form (or a binarised equivalent)","Greedy transition-based parsers run in linear time","The arc-standard system can produce non-projective trees","The inside algorithm computes a sentence's total probability, summing over all its parses"],a:[0,1,2,4],why:md`Arc-standard only builds projective trees; arc-eager or swap-based systems, or graph-based parsers, handle non-projectivity.`},
{t:"proof",q:md`Prove that the arc-standard system (SHIFT, LEFT-ARC, RIGHT-ARC, starting with only the root on the stack and all $n$ words in the buffer, ending with only the root on the stack and an empty buffer) uses exactly $2n$ transitions.`,sol:md`Each SHIFT moves one word from the buffer to the stack, and the buffer starts with $n$ words and ends empty, so there are exactly $n$ SHIFTs.

Each arc transition (LEFT or RIGHT) removes exactly one word from the stack and gives it its head. The stack starts with only the root, receives $n$ words by SHIFT, and ends with only the root, so exactly $n$ words are removed, one per arc transition. That is $n$ arc transitions, and $2n$ in total. Each transition is $O(1)$, so a greedy classifier-driven parser runs in linear time (Chen and Manning, 2014). ∎`}
],
lab:{title:"Lab: CKY, the inside algorithm and an arc-standard oracle",pkgs:[],
prompt:md`Grammars are in Chomsky normal form: \`lexical\` maps \`(A, word)\` to $P(A\to\text{word})$ and \`binary\` maps \`(A, B, C)\` to $P(A\to B\,C)$.

1. \`cky(words, lexical, binary, start="S")\`: Viterbi CKY. Return \`(best_logprob, tree)\` with trees as nested tuples \`(A, left, right)\` or \`(A, word)\`, or \`(-inf, None)\` if there is no parse.
2. \`inside(words, lexical, binary, start="S")\`: the total probability of the sentence.
3. \`is_projective(heads)\`: \`heads[i]\` is the head of word \`i + 1\` (words are numbered from 1, the root is 0).
4. \`arc_standard_oracle(heads)\`: for a projective tree, the transition sequence (\`"SHIFT"\`, \`"LEFT"\`, \`"RIGHT"\`) that builds it. LEFT makes the top of the stack the head of the item below it; RIGHT makes the item below the head of the top. Only do RIGHT once the top has collected all its dependents.
5. \`apply_transitions(n, transitions)\`: replay a sequence and return the heads.
6. \`uas(pred, gold)\`: the unlabelled attachment score.`,
starter:md`import math
from collections import defaultdict

def cky(words, lexical, binary, start="S"):
    pass

def inside(words, lexical, binary, start="S"):
    pass

def is_projective(heads):
    pass

def arc_standard_oracle(heads):
    pass

def apply_transitions(n, transitions):
    pass

def uas(pred, gold):
    pass
`,
tests:md`import math, random
lex = {("NP", "I"): 0.3, ("V", "saw"): 1.0, ("Det", "the"): 1.0, ("N", "man"): 0.6, ("N", "telescope"): 0.4, ("P", "with"): 1.0, ("NP", "she"): 0.1}
bin_ = {("S", "NP", "VP"): 1.0, ("VP", "V", "NP"): 0.7, ("VP", "VP", "PP"): 0.3, ("NP", "Det", "N"): 0.4, ("NP", "NP", "PP"): 0.2, ("PP", "P", "NP"): 1.0}
w = "I saw the man with the telescope".split()
lp, tree = cky(w, lex, bin_)
def leaves(t): return [t[1]] if isinstance(t[1], str) else leaves(t[1]) + leaves(t[2])
assert leaves(tree) == w and tree[0] == "S"
np_ = lambda noun, pn: 0.4 * 1.0 * pn
p_pp = 1.0 * 1.0 * np_("telescope", 0.4)
p_obj = np_("man", 0.6)
verb_attach = 1.0 * 0.3 * 0.3 * 0.7 * 1.0 * p_obj * p_pp
noun_attach = 1.0 * 0.3 * 0.7 * 1.0 * 0.2 * p_obj * p_pp
assert abs(lp - math.log(max(verb_attach, noun_attach))) < 1e-9, "CKY returns the log-probability of the best parse"
assert tree[2][0] == "VP" and tree[2][2][0] == "PP", "with these probabilities the PP attaches to the verb"
assert abs(inside(w, lex, bin_) - (verb_attach + noun_attach)) < 1e-15, "the inside algorithm sums over both parses"
assert cky("saw I".split(), lex, bin_)[1] is None, "no parse returns (-inf, None)"
assert is_projective([2, 0, 2]) and not is_projective([3, 4, 0, 3]), "crossing arcs make a tree non-projective"
def random_projective(n, rng):
    heads = [None] * (n + 1)
    def build(lo, hi, parent):
        if lo > hi: return
        r = rng.randint(lo, hi)
        heads[r] = parent
        build(lo, r - 1, r); build(r + 1, hi, r)
    build(1, n, 0)
    return heads[1:]
rng = random.Random(0)
for _ in range(200):
    n = rng.randint(1, 12)
    h = random_projective(n, rng)
    assert is_projective(h)
    tr = arc_standard_oracle(h)
    assert len(tr) == 2 * n, "arc-standard uses exactly 2n transitions"
    assert apply_transitions(n, tr) == h, f"the oracle's transitions must rebuild the tree {h}"
assert uas([2, 0, 2, 3], [2, 0, 2, 2]) == 0.75
print("all good")
`,
solution:md`import math
from collections import defaultdict

def cky(words, lexical, binary, start="S"):
    n = len(words)
    best = [[{} for _ in range(n + 1)] for _ in range(n + 1)]
    back = [[{} for _ in range(n + 1)] for _ in range(n + 1)]
    for i, w in enumerate(words):
        for (A, word), p in lexical.items():
            if word == w:
                best[i][i + 1][A] = math.log(p)
                back[i][i + 1][A] = w
    for span in range(2, n + 1):
        for i in range(n - span + 1):
            j = i + span
            for k in range(i + 1, j):
                for (A, B, C), p in binary.items():
                    if B in best[i][k] and C in best[k][j]:
                        s = math.log(p) + best[i][k][B] + best[k][j][C]
                        if s > best[i][j].get(A, -math.inf):
                            best[i][j][A] = s
                            back[i][j][A] = (k, B, C)
    if start not in best[0][n]:
        return -math.inf, None
    def build(i, j, A):
        b = back[i][j][A]
        if isinstance(b, str):
            return (A, b)
        k, B, C = b
        return (A, build(i, k, B), build(k, j, C))
    return best[0][n][start], build(0, n, start)

def inside(words, lexical, binary, start="S"):
    n = len(words)
    beta = [[defaultdict(float) for _ in range(n + 1)] for _ in range(n + 1)]
    for i, w in enumerate(words):
        for (A, word), p in lexical.items():
            if word == w:
                beta[i][i + 1][A] += p
    for span in range(2, n + 1):
        for i in range(n - span + 1):
            j = i + span
            for k in range(i + 1, j):
                for (A, B, C), p in binary.items():
                    if beta[i][k][B] and beta[k][j][C]:
                        beta[i][j][A] += p * beta[i][k][B] * beta[k][j][C]
    return beta[0][n][start]

def is_projective(heads):
    n = len(heads)
    arcs = [(min(d, h), max(d, h)) for d, h in enumerate(heads, start=1)]
    for a, b in arcs:
        for c, d in arcs:
            if a < c < b < d:
                return False
    return True

def arc_standard_oracle(heads):
    n = len(heads)
    head = [None] + list(heads)
    deps_left = [0] * (n + 1)
    for d in range(1, n + 1):
        deps_left[head[d]] += 1
    stack, buf, out = [0], list(range(1, n + 1)), []
    while buf or len(stack) > 1:
        if len(stack) >= 2:
            s1, s0 = stack[-2], stack[-1]
            if s1 != 0 and head[s1] == s0:
                out.append("LEFT"); stack.pop(-2); deps_left[s0] -= 1; continue
            if head[s0] == s1 and deps_left[s0] == 0:
                out.append("RIGHT"); stack.pop(); deps_left[s1] -= 1; continue
        out.append("SHIFT"); stack.append(buf.pop(0))
    return out

def apply_transitions(n, transitions):
    heads = [None] * (n + 1)
    stack, buf = [0], list(range(1, n + 1))
    for t in transitions:
        if t == "SHIFT":
            stack.append(buf.pop(0))
        elif t == "LEFT":
            d = stack.pop(-2); heads[d] = stack[-1]
        else:
            d = stack.pop(); heads[d] = stack[-1]
    return heads[1:]

def uas(pred, gold):
    return sum(p == g for p, g in zip(pred, gold)) / len(gold)
`}},
{id:"nlp5",title:"Pretrained language models and transfer learning",
brief:md`
## Language modelling as the universal task

A **language model** assigns probabilities to text, usually factorised left to right:
$$p(x_1, \ldots, x_T) = \prod_tp(x_t\mid x_{<t}).$$
It is trained by minimising cross-entropy on raw text, which needs no labels, so the training set can be the whole web. The quality measure is **perplexity**, $\exp$ of the average per-token cross-entropy: a perplexity of 20 means the model is, on average, as uncertain as a uniform choice among 20 tokens. Shannon (1951) measured human performance at predicting English letters; DE 204 showed that a good predictor is a good compressor.

The idea of this module, which reshaped NLP between 2018 and 2020, is that predicting the next word well requires knowing a great deal about syntax, semantics, facts and reasoning, so a model trained to do it learns representations useful for almost every language task.

## Neural language models

Bengio et al. (2003) built the first neural language model: look up an embedding for each of the previous $k$ words, concatenate them, apply a hidden layer, and predict the next word with a softmax. Unlike count-based $n$-gram models, it shares statistical strength between similar words through their embeddings, so it generalises to contexts it has never seen. Recurrent language models (module 2) removed the fixed window, and by 2016 large LSTM LMs had cut perplexity on standard benchmarks by more than half compared with the best $n$-gram models.

:::check A model reaches cross-entropy of 1.29 nats per token on text generated by a source whose entropy rate is 1.25 nats. Can a better model reach 1.20?
No. Cross-entropy is at least the entropy rate (the proof exercise), so 1.25 is a hard floor, and the model is within 0.04 nats of it. On natural text the entropy rate is unknown, which is why scaling laws estimate it as the irreducible term $E$ (DE 401 module 7).
:::

## Contextual representations

**ELMo** (Peters et al., 2018) trained forward and backward LSTM language models on a billion words and used a learned weighted sum of their internal states as **contextual word vectors**: the vector for "bank" now depends on its sentence. Adding ELMo to existing task models improved the state of the art on six benchmarks at once. The pre-trained network was frozen and its outputs used as features.

## Fine-tuning: GPT and BERT

**GPT** (Radford et al., 2018) pre-trained a 12-layer transformer decoder as a left-to-right language model, then **fine-tuned** the entire network on each downstream task with a small task-specific head. **BERT** (Devlin et al., 2019) argued that left-to-right models waste half the context, and pre-trained a transformer **encoder** with **masked language modelling**: select 15% of tokens, replace most of them with a [MASK] symbol, and predict the originals from both sides. (It also used a "next sentence prediction" task that later work found unnecessary.) Fine-tuned BERT set new records on eleven benchmarks, often by large margins, and for two years "BERT-base, fine-tuned" was the default answer to most NLP problems.

:::pitfall MLM details matter
Of the selected 15%, BERT replaces 80% with [MASK], 10% with a random token and leaves 10% unchanged. Because [MASK] never occurs at fine-tuning time, always masking would let the model neglect its representations of real tokens at predicted positions. And only the selected 15% of positions produce a training signal, so MLM extracts less learning per token than a causal LM, which predicts every position. ELECTRA (Clark et al., 2020) addressed this by training a discriminator to detect replaced tokens at every position.
:::

## Masks make the architecture

The same transformer becomes three different model families through its **attention mask**:

- **Encoder** (BERT): every position attends to every non-padding position. Good for understanding, unable to generate left to right.
- **Decoder** (GPT): a **causal** mask hides future positions, so position $t$ sees only $x_{\le t}$. One forward pass trains on all $T$ next-token predictions at once.
- **Encoder–decoder** (T5, BART): a bidirectional encoder over the input and a causal decoder that also attends to the encoder.

**Padding masks** hide the filler tokens added to make a batch of different-length sequences rectangular; forgetting them is a classic bug that leaks garbage into representations and, with mean pooling, into sentence embeddings.

## Scale and in-context learning

**GPT-2** (2019) showed a 1.5-billion-parameter language model trained on 40 GB of web text could perform tasks zero-shot when the task was phrased as text, for example "TL;DR:" for summarisation. **T5** (Raffel et al., 2020) cast every task, including classification, as text-to-text and systematically compared pre-training objectives, architectures and datasets. **GPT-3** (Brown et al., 2020) scaled to 175 billion parameters and showed **in-context learning**: given a few examples in the prompt, it performed new tasks with no gradient updates at all, sometimes approaching fine-tuned systems. The decoder-only causal LM won, because it generates naturally, learns from every token, and its few-shot abilities grow with scale. DE 404 takes that model apart and puts it back together.

:::example Fine-tuning versus prompting versus probing
Three ways to use a pre-trained model on a classification task: **probe** (freeze it and train a linear classifier on pooled representations), **fine-tune** (update all weights, or a small subset with methods like LoRA), or **prompt** (phrase the task as text and read off the model's continuation). With little labelled data and a large model, prompting often wins; with thousands of examples, fine-tuning a much smaller model is usually cheaper and better. Always compare against the simple baseline.
:::

## In the lab

You will implement BERT's masking procedure, combined padding and causal attention masks, masked mean pooling and perplexity, and a Bengio-style neural language model with hand-written gradients. Trained on text from a second-order Markov source, your model must come within 0.1 nats of the source's true entropy rate, while a model with one word of context cannot.
`,
read:[
{min:45,t:"Bengio, Ducharme, Vincent and Jauvin, A Neural Probabilistic Language Model (2003)",u:"https://www.jmlr.org/papers/v3/bengio03a.html",req:true},
{min:60,t:"Devlin, Chang, Lee and Toutanova, BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (2019)",u:"https://arxiv.org/abs/1810.04805",req:true},
{min:45,t:"Radford et al., Language Models are Unsupervised Multitask Learners (GPT-2, 2019)",u:"https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf",req:true},
{min:60,t:"Brown et al., Language Models are Few-Shot Learners (GPT-3, 2020), sections 1–3",u:"https://arxiv.org/abs/2005.14165",req:true},
{min:60,t:"Raffel et al., Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5, 2020)",u:"https://arxiv.org/abs/1910.10683",req:false},
{min:30,t:"Peters et al., Deep contextualized word representations (ELMo, 2018)",u:"https://arxiv.org/abs/1802.05365",req:false}],
ex:[
{t:"num",q:md`BERT selects 15% of a 512-token sequence for prediction, and replaces 80% of those with [MASK]. How many [MASK] tokens does a sequence contain on average?`,a:61.44,tol:1e-6,why:md`$512\times0.15\times0.8 = 61.44$. Another 7.68 tokens are replaced at random and 7.68 left unchanged.`},
{t:"num",q:md`A language model's average loss is 2.0 nats per token. What is its perplexity? (4 decimal places)`,a:7.389056,tol:2e-4,why:md`$e^{2}\approx7.389$: on average the model is as uncertain as a uniform choice among about 7.4 tokens.`},
{t:"num",q:md`A causal attention mask over 1,024 tokens allows how many (query, key) pairs, including each token attending to itself?`,a:524800,tol:0,why:md`$1024\cdot1025/2 = 524{,}800$, just over half of the $1024^2$ pairs.`},
{t:"mc",q:md`Why does BERT replace 10% of the selected tokens with random tokens and leave 10% unchanged, instead of always using [MASK]?`,o:["[MASK] never appears during fine-tuning, so the model must also learn to represent real tokens at the positions it predicts","To make pre-training faster","To prevent overfitting to the vocabulary","Because the tokenizer cannot handle too many [MASK] tokens"],a:0,why:md`If every predicted position were [MASK], the model could ignore the representations of real tokens there; mixing in random and unchanged tokens reduces the pre-train/fine-tune mismatch.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["ELMo produced contextual word vectors from bidirectional LSTM language models","BERT is naturally suited to left-to-right text generation","T5 casts every task as mapping input text to output text","GPT-3 showed that a large language model can perform new tasks from a few examples in its prompt","A masked language model computes its loss on about 15% of positions, a causal one on every position"],a:[0,2,3,4],why:md`BERT's bidirectional attention sees both sides of each position, so it has no left-to-right factorisation to sample from. Decoder-only causal models came to dominate partly because they both generate and use every token for training.`},
{t:"proof",q:md`Let $q$ be a model and $p$ the true next-token distribution. Prove that the expected per-token cross-entropy $H(p, q) = -\sum_xp(x)\log q(x)$ is at least the entropy $H(p)$, with equality iff $q = p$. Deduce that a model's perplexity on a stationary source is at least $e^{h}$, where $h$ is the source's entropy rate, and that a uniform model over $V$ tokens has perplexity $V$.`,sol:md`$H(p, q) - H(p) = \sum_xp(x)\log\frac{p(x)}{q(x)} = D_{\mathrm{KL}}(p\,\|\,q)\ge0$ by Gibbs' inequality (DE 204), with equality iff $q = p$.

Applying this to each conditional next-token distribution and averaging over positions, the model's average cross-entropy is at least the average conditional entropy of the source, which converges to the entropy rate $h$. Exponentiating (a monotone map), perplexity $= e^{\text{cross-entropy}}\ge e^h$.

A uniform model assigns $q(x) = 1/V$, so its cross-entropy is $\log V$ for any source, and its perplexity is $V$. The lab trains a model on a source with known entropy rate and checks that it gets close to this floor. ∎`}
],
lab:{title:"Lab: BERT masking, attention masks, pooling, perplexity and a neural language model",pkgs:["numpy"],
prompt:md`1. \`mlm_mask(tokens, rng, mask_id, vocab_size, p=0.15)\`: select positions with probability \`p\`; of those, 80% become \`mask_id\`, 10% a uniformly random token, 10% unchanged. Return \`(inputs, labels)\` with label \`-100\` at unselected positions.
2. \`attention_mask(lengths, n, causal)\`: an additive mask of shape \`(batch, n, n)\`, 0 where query $i$ may attend to key $j$ and $-\infty$ elsewhere: keys beyond the sequence's length are padding, and with \`causal\` keys after the query are hidden too.
3. \`masked_mean_pool(H, lengths)\` and \`perplexity(token_logprobs)\`.
4. \`make_windows(ids, k)\`: inputs of the \`k\` previous tokens and their targets.
5. A Bengio-style neural language model: \`init_lm(V, k, d, h, seed)\` returns a dict with embeddings \`E\` $(V\times d)$, \`W1\` $(kd\times h)$, \`b1\`, \`W2\` $(h\times V)$ and \`b2\`, with $\mathcal N(0, 0.1^2)$ embeddings, $\mathcal N(0, 1/(kd))$ and $\mathcal N(0, 1/h)$ weights and zero biases; \`lm_loss_grad(P, X, y)\` concatenates the \`k\` context embeddings, applies a tanh hidden layer and a softmax, and returns the mean cross-entropy and gradients for every parameter; \`train_lm(ids, V, k, d, h, steps, lr, seed)\` trains it with full-batch Adam.

The final test samples text from a second-order Markov source and requires your model to come within 0.1 nats of its entropy rate.`,
starter:md`import numpy as np

def mlm_mask(tokens, rng, mask_id, vocab_size, p=0.15):
    pass

def attention_mask(lengths, n, causal):
    pass

def masked_mean_pool(H, lengths):
    pass

def perplexity(token_logprobs):
    pass

def make_windows(ids, k):
    pass

def init_lm(V, k, d, h, seed):
    pass

def lm_loss_grad(P, X, y):
    pass

def train_lm(ids, V, k, d, h, steps, lr, seed):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
toks = rng.integers(5, 1000, size=(50, 200))
inp, lab = mlm_mask(toks, np.random.default_rng(1), 4, 1000)
sel = lab != -100
assert abs(sel.mean() - 0.15) < 0.01, "select 15% of positions"
assert np.all(lab[sel] == toks[sel]) and np.all(inp[~sel] == toks[~sel]), "labels only at selected positions; unselected inputs unchanged"
fr_mask = np.mean(inp[sel] == 4); fr_same = np.mean(inp[sel] == toks[sel])
assert abs(fr_mask - 0.8) < 0.03 and abs(fr_same - 0.1) < 0.03, f"80% [MASK], 10% random, 10% unchanged: {fr_mask:.3f}, {fr_same:.3f}"
M = attention_mask([3, 5], 5, causal=True)
assert M.shape == (2, 5, 5) and M[0, 4, 2] == 0 and M[0, 4, 3] == -np.inf and M[1, 1, 2] == -np.inf and M[1, 4, 4] == 0, "padding and causal masks combine"
assert np.all(attention_mask([3, 5], 5, causal=False)[0, 0, :3] == 0), "without the causal mask, position 0 may attend to later real tokens"
H = rng.normal(size=(2, 4, 3))
assert np.allclose(masked_mean_pool(H, [2, 4]), np.stack([H[0, :2].mean(0), H[1].mean(0)])), "average over real tokens only"
assert abs(perplexity(np.log([0.5, 0.25])) - np.sqrt(8)) < 1e-12, "perplexity is exp of the mean negative log-likelihood"
X, y = make_windows([1, 2, 3, 4, 5], 2)
assert X.tolist() == [[1, 2], [2, 3], [3, 4]] and y.tolist() == [3, 4, 5]
P = init_lm(6, 2, 3, 5, 0)
Xs, ys = make_windows(rng.integers(0, 6, 30), 2)
L, G = lm_loss_grad(P, Xs, ys)
for name in ["E", "W1", "b1", "W2", "b2"]:
    A = P[name]; i = tuple(0 for _ in A.shape)
    if name == "E": i = (int(Xs[0, 0]), 1)
    old = A[i]; A[i] = old + 1e-6; lp = lm_loss_grad(P, Xs, ys)[0]; A[i] = old - 1e-6; lm = lm_loss_grad(P, Xs, ys)[0]; A[i] = old
    assert abs((lp - lm) / 2e-6 - G[name][i]) < 1e-6, f"gradient for {name}"
V = 8
r = np.random.default_rng(3)
T = r.dirichlet(np.full(V, 0.3), size=(V, V))
cum = T.cumsum(axis=2)
def sample(n, rr):
    s = [0, 1]; u = rr.random(n)
    for i in range(n - 2): s.append(min(int(np.searchsorted(cum[s[-2], s[-1]], u[i])), V - 1))
    return np.array(s)
tr = sample(4000, r); va = sample(2000, np.random.default_rng(9))
Hrate = -np.mean([np.log(T[va[i - 2], va[i - 1], va[i]]) for i in range(2, len(va))])
P2 = train_lm(tr, V, 2, 8, 32, 150, 0.03, 0)
Xv, yv = make_windows(va, 2)
L2 = lm_loss_grad(P2, Xv, yv)[0]
assert L2 - Hrate < 0.1, f"the neural trigram model should come within 0.1 nats of the source's entropy rate ({Hrate:.3f}): {L2:.3f}"
P1 = train_lm(tr, V, 1, 8, 32, 100, 0.03, 0)
Xv1, yv1 = make_windows(va, 1)
assert lm_loss_grad(P1, Xv1, yv1)[0] > Hrate + 0.3, "with one token of context it cannot: the source is second-order"
print("all good")
`,
solution:md`import numpy as np

def mlm_mask(tokens, rng, mask_id, vocab_size, p=0.15):
    tokens = np.asarray(tokens)
    sel = rng.random(tokens.shape) < p
    labels = np.where(sel, tokens, -100)
    r = rng.random(tokens.shape)
    inputs = tokens.copy()
    inputs[sel & (r < 0.8)] = mask_id
    rand = sel & (r >= 0.8) & (r < 0.9)
    inputs[rand] = rng.integers(0, vocab_size, rand.sum())
    return inputs, labels

def attention_mask(lengths, n, causal):
    keep = np.arange(n)[None, :] < np.asarray(lengths)[:, None]
    m = np.repeat(keep[:, None, :], n, axis=1)
    if causal:
        m = m & np.tril(np.ones((n, n), bool))[None]
    return np.where(m, 0.0, -np.inf)

def masked_mean_pool(H, lengths):
    keep = (np.arange(H.shape[1])[None, :] < np.asarray(lengths)[:, None]).astype(float)
    return (H * keep[:, :, None]).sum(axis=1) / keep.sum(axis=1, keepdims=True)

def perplexity(token_logprobs):
    return float(np.exp(-np.mean(token_logprobs)))

def make_windows(ids, k):
    ids = np.asarray(ids)
    X = np.stack([ids[i:len(ids) - k + i] for i in range(k)], axis=1)
    return X, ids[k:]

def init_lm(V, k, d, h, seed):
    rng = np.random.default_rng(seed)
    return {"E": rng.normal(0, 0.1, (V, d)), "W1": rng.normal(0, np.sqrt(1 / (k * d)), (k * d, h)), "b1": np.zeros(h),
            "W2": rng.normal(0, np.sqrt(1 / h), (h, V)), "b2": np.zeros(V)}

def lm_loss_grad(P, X, y):
    n, k = X.shape
    e = P["E"][X].reshape(n, -1)
    a = np.tanh(e @ P["W1"] + P["b1"])
    z = a @ P["W2"] + P["b2"]
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss = -logp[np.arange(n), y].mean()
    dz = np.exp(logp); dz[np.arange(n), y] -= 1; dz /= n
    G = {"W2": a.T @ dz, "b2": dz.sum(0)}
    da = dz @ P["W2"].T * (1 - a * a)
    G["W1"] = e.T @ da; G["b1"] = da.sum(0)
    de = (da @ P["W1"].T).reshape(n, k, -1)
    G["E"] = np.zeros_like(P["E"]); np.add.at(G["E"], X, de)
    return float(loss), G

def train_lm(ids, V, k, d, h, steps, lr, seed):
    X, y = make_windows(ids, k)
    P = init_lm(V, k, d, h, seed)
    m = {n: np.zeros_like(p) for n, p in P.items()}; v = {n: np.zeros_like(p) for n, p in P.items()}
    for t in range(1, steps + 1):
        _, G = lm_loss_grad(P, X, y)
        for n in P:
            m[n] = 0.9 * m[n] + 0.1 * G[n]; v[n] = 0.999 * v[n] + 0.001 * G[n] ** 2
            P[n] -= lr * (m[n] / (1 - 0.9 ** t)) / (np.sqrt(v[n] / (1 - 0.999 ** t)) + 1e-8)
    return P
`}},
{id:"nlp6",title:"Generating and evaluating text",
brief:md`
## The model gives probabilities; you choose the text

A language model outputs a distribution over the next token. Turning that into text requires a **decoding** rule, and the choice matters as much as the model. The same model can produce fluent prose, repetitive loops or incoherent rambling depending on how you sample. And once text is generated, how do you know if it is good? This module covers both questions, which are among the most practically important in working with language models today.

## Maximisation and its failure

Module 3's greedy and beam search look for the most probable continuation. For translation, where the output is tightly constrained by the input, that works. For open-ended generation it fails badly: the text becomes bland, then repetitive, often looping on one phrase forever. Holtzman et al. (2020) showed why. Human text is not the most probable text: under a language model, human-written continuations have per-token probabilities that vary widely, with frequent surprising words, whereas maximisation picks a uniformly high-probability path. And repetition is self-reinforcing: the more a phrase has repeated, the more probable the model thinks another repetition is.

## Sampling, and how to tame it

The obvious alternative is to sample from the model's distribution. Pure sampling avoids repetition but has a different failure: the distribution has a long tail of individually unlikely tokens that collectively carry significant mass, and sampling one of them derails the text. Three controls trade quality against diversity:

- **Temperature** divides the logits by $T$ before the softmax. $T < 1$ sharpens the distribution toward the mode (and $T\to0$ is greedy); $T > 1$ flattens it toward uniform.
- **Top-$k$** sampling keeps only the $k$ most probable tokens and renormalises. The trouble is that a fixed $k$ is too many when the model is confident and too few when it is not.
- **Nucleus (top-$p$)** sampling keeps the smallest set of tokens whose cumulative probability reaches $p$, typically 0.9 to 0.95. The candidate set adapts: one or two tokens when the next word is obvious, hundreds when many continuations are plausible.

:::check With next-token probabilities $(0.5, 0.3, 0.1, 0.05, 0.05)$, which tokens does nucleus sampling with $p = 0.85$ keep, and with what probabilities?
Sorted cumulative sums are 0.5, 0.8, 0.9, ...: the first three tokens are needed to reach 0.85. Renormalised, they get $0.5/0.9$, $0.3/0.9$ and $0.1/0.9$.
:::

Newer variants include **min-$p$** (keep tokens with probability above a fraction of the top token's) and repetition penalties that down-weight tokens already generated. For tasks with a verifiable answer, such as maths or code, a different strategy works: sample many candidates and pick by majority vote (**self-consistency**) or by a checker, which is where the next idea comes from.

## Evaluating generated text

**Reference-based metrics** compare the output with human references. BLEU (module 3) measures $n$-gram precision; **ROUGE** (Lin, 2004), the summarisation standard, measures recall-oriented overlap, with ROUGE-L based on the longest common subsequence. Both reward surface overlap, so a correct paraphrase can score poorly and a fluent but wrong output can score well. Learned metrics such as BERTScore and COMET correlate better with human judgement.

**Diversity metrics** such as distinct-$n$ (the fraction of $n$-grams that are unique) detect repetition and mode collapse, which overlap metrics miss.

**Functional correctness** is the cleanest signal when it exists: run the code against unit tests, check the maths answer. Chen et al. (2021) defined **pass@$k$**, the probability that at least one of $k$ samples passes. Estimating it by drawing exactly $k$ samples is noisy, so they draw $n\ge k$, count the $c$ correct ones, and use the unbiased estimator $1 - \binom{n - c}k/\binom nk$ (the proof exercise).

:::pitfall Benchmarks leak
Language models are trained on large scrapes of the web, which contain the test sets of many public benchmarks, their solutions, and discussions of both. A model that has seen the test set can score well without the ability the benchmark claims to measure. Signs of **contamination** include much better performance on older benchmark items than on newer, similar ones, and the ability to reproduce test items verbatim. Mitigations include held-out private test sets, freshly written problems with dates after the training cutoff (as LiveCodeBench does), and canary strings that let you detect a benchmark in training data.
:::

## Models as judges, and humans as judges

For open-ended outputs such as chat answers, human preference is the real target. **Chatbot Arena** collects pairwise human votes between anonymised models and fits a Bradley–Terry model (DE 201) to rank them. Human evaluation is expensive, so **LLM-as-a-judge** uses a strong model to compare or grade outputs. Zheng et al. (2023) found GPT-4 judgements agreed with human experts about as often as experts agreed with each other, but documented biases: a preference for the first answer shown (**position bias**), for longer answers (**verbosity bias**), and for its own outputs (**self-preference**). Swap positions and average, control for length, and validate the judge against human labels on your task before trusting it.

:::example Holistic evaluation
No single number captures a language model. HELM (Liang et al., 2022) evaluates many models on many scenarios and many metrics at once, including accuracy, calibration, robustness, fairness, bias, toxicity and efficiency, under standardised prompts. Its lesson is that rankings change with the metric and the scenario, and that a model's "score" is meaningless without the conditions under which it was measured. The Hadal zone's evaluation course returns to the problem for agents.
:::

## In the lab

You will implement temperature scaling, top-$k$ and nucleus filtering and a sampler that combines them, entropy, ROUGE-L via the longest common subsequence, distinct-$n$, and the unbiased pass@$k$ estimator, which the tests check against a simulation.
`,
read:[
{min:45,t:"Holtzman, Buys, Du, Forbes and Choi, The Curious Case of Neural Text Degeneration (2020)",u:"https://arxiv.org/abs/1904.09751",req:true},
{min:45,t:"Chen et al., Evaluating Large Language Models Trained on Code (Codex, 2021), sections 1–2",u:"https://arxiv.org/abs/2107.03374",req:true},
{min:45,t:"Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (2023)",u:"https://arxiv.org/abs/2306.05685",req:true},
{min:20,t:"Lin, ROUGE: A Package for Automatic Evaluation of Summaries (2004)",u:"https://aclanthology.org/W04-1013/",req:false},
{min:60,t:"Liang et al., Holistic Evaluation of Language Models (HELM, 2022), sections 1–3",u:"https://arxiv.org/abs/2211.09110",req:false}],
ex:[
{t:"num",q:md`A model produces 200 samples for a coding problem and 50 pass the tests. What is the unbiased estimate of pass@1?`,a:0.25,tol:1e-9,why:md`For $k = 1$ the estimator reduces to $c/n$.`},
{t:"num",q:md`With $n = 5$ samples of which $c = 2$ are correct, what is the unbiased pass@2 estimate?`,a:0.7,tol:1e-9,why:md`$1 - \binom32/\binom52 = 1 - 3/10$.`},
{t:"num",q:md`What is the entropy, in nats, of the next-token distribution $(0.5, 0.25, 0.25)$? (4 decimal places)`,a:1.039721,tol:2e-4,why:md`$-(0.5\ln0.5 + 2\times0.25\ln0.25) = 1.5\ln2\approx1.0397$.`},
{t:"mc",q:md`Why does maximisation-based decoding (greedy or beam search) produce bland, repetitive text from a good language model?`,o:["Human text is not the most probable text; high-likelihood continuations favour repetition and generic phrases, which then reinforce themselves","The model's probabilities are miscalibrated toward rare tokens","Beam search samples too randomly","Language models cannot represent repetition"],a:0,why:md`Holtzman et al. showed that human text has much lower likelihood under the model than maximisation-decoded text, and that once a phrase repeats, the model assigns ever higher probability to repeating it again.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Sampling at temperature approaching 0 approaches greedy decoding","Nucleus sampling adapts the number of candidate tokens to the shape of the distribution","Lower perplexity always means better performance on downstream tasks","Contamination of test sets in pre-training data can inflate benchmark scores","LLM judges show biases toward particular answer positions and toward longer answers"],a:[0,1,3,4],why:md`Perplexity is measured on the training distribution; it predicts downstream ability only loosely, and not at all across tokenizers.`},
{t:"proof",q:md`$n$ samples are drawn independently, each correct with probability $p$, and $C$ of them are correct. Prove that $\hat\pi = 1 - \binom{n - C}k/\binom nk$ is an unbiased estimator of pass@k $= 1 - (1 - p)^k$, for $k\le n$.`,sol:md`$\binom{n - C}k/\binom nk$ is the probability, given the $n$ samples, that a uniformly random $k$-subset of them contains no correct sample. Taking expectations over the samples, $\mathbb E[\binom{n - C}k/\binom nk]$ is the probability that $k$ samples, chosen at random without replacement from $n$ i.i.d. samples, are all incorrect.

But any fixed $k$ of the $n$ samples are themselves i.i.d. with success probability $p$, and choosing which $k$ independently of their values doesn't change that. So the probability that all are incorrect is $(1 - p)^k$, and $\mathbb E[\hat\pi] = 1 - (1 - p)^k$.

The naive estimate $1 - (1 - C/n)^k$ is biased downward, because $x\mapsto(1 - x)^k$ is convex (Jensen). That is why Chen et al. (2021) introduced this estimator. ∎`}
],
lab:{title:"Lab: temperature, top-k and nucleus sampling, ROUGE-L, diversity and pass@k",pkgs:["numpy"],
prompt:md`1. \`softmax(z)\` (ignoring \`-inf\` entries when subtracting the maximum) and \`temperature_probs(logits, T)\`.
2. \`top_k_filter(logits, k)\` and \`top_p_filter(logits, p)\`: set the excluded logits to \`-inf\`. Nucleus filtering keeps the smallest set of most probable tokens whose total probability reaches \`p\`.
3. \`sample_token(logits, rng, T=1.0, k=None, p=None)\`: apply temperature, then top-k, then top-p, and sample with \`rng.choice\`.
4. \`entropy(probs)\` in nats.
5. \`lcs_len(a, b)\` by dynamic programming and \`rouge_l(cand, ref)\`, the F-measure of LCS precision and recall.
6. \`distinct_n(texts, n)\`: distinct n-grams divided by total n-grams across all texts.
7. \`pass_at_k(n, c, k)\`: the unbiased estimator of Chen et al. (2021).`,
starter:md`import math
import numpy as np

def softmax(z):
    pass

def temperature_probs(logits, T):
    pass

def top_k_filter(logits, k):
    pass

def top_p_filter(logits, p):
    pass

def sample_token(logits, rng, T=1.0, k=None, p=None):
    pass

def entropy(probs):
    pass

def lcs_len(a, b):
    pass

def rouge_l(cand, ref):
    pass

def distinct_n(texts, n):
    pass

def pass_at_k(n, c, k):
    pass
`,
tests:md`import math
import numpy as np
z = np.array([2.0, 1.0, 0.0, -1.0])
assert np.allclose(temperature_probs(z, 1.0), np.exp(z) / np.exp(z).sum())
assert temperature_probs(z, 0.05)[0] > 0.999 and np.allclose(temperature_probs(z, 1e4), 0.25, atol=1e-3), "T -> 0 is greedy, T -> infinity is uniform"
assert entropy(temperature_probs(z, 0.5)) < entropy(temperature_probs(z, 1.0)) < entropy(temperature_probs(z, 2.0)), "temperature raises entropy"
assert list(np.isfinite(top_k_filter(z, 2))) == [True, True, False, False]
pr = softmax(z)
f = top_p_filter(z, 0.7)
assert list(np.isfinite(f)) == [True, True, False, False] and pr[0] < 0.7 <= pr[0] + pr[1], "nucleus: the smallest set whose probability reaches p"
assert list(np.isfinite(top_p_filter(z, pr[0]))) == [True, False, False, False], "a set that exactly reaches p is enough"
rng = np.random.default_rng(0)
draws = [sample_token(z, rng, T=1.0, k=2) for _ in range(4000)]
assert set(draws) <= {0, 1} and abs(np.mean(np.array(draws) == 0) - 1 / (1 + math.e ** -1)) < 0.03, "top-k renormalises over the kept tokens"
assert abs(entropy([0.5, 0.5, 0]) - math.log(2)) < 1e-12
c = "the cat was found under the bed".split(); r = "the cat was under the bed".split()
assert lcs_len(c, r) == 6 and abs(rouge_l(c, r) - 2 * (6 / 7) * 1 / (6 / 7 + 1)) < 1e-12, "ROUGE-L is the F-measure of the longest common subsequence"
assert rouge_l(["a"], ["b"]) == 0.0
assert abs(distinct_n([["a", "b", "a", "b"], ["a", "b"]], 2) - 2 / 4) < 1e-12, "distinct bigrams over all bigrams"
assert pass_at_k(10, 0, 1) == 0 and pass_at_k(10, 10, 5) == 1.0
assert abs(pass_at_k(10, 3, 1) - 0.3) < 1e-12, "pass@1 is the fraction correct"
est = np.mean([pass_at_k(20, 5, 5) for _ in range(1)])
sims = []
r2 = np.random.default_rng(1)
for _ in range(20000):
    pick = r2.choice(20, 5, replace=False)
    sims.append(np.any(pick < 5))
assert abs(est - np.mean(sims)) < 0.01, "the estimator equals the chance that k of the n samples include a correct one"
print("all good")
`,
solution:md`import math
import numpy as np

def softmax(z):
    z = np.asarray(z, float)
    z = z - z[np.isfinite(z)].max()
    e = np.exp(z)
    return e / e.sum()

def temperature_probs(logits, T):
    return softmax(np.asarray(logits, float) / T)

def top_k_filter(logits, k):
    logits = np.asarray(logits, float)
    kth = np.sort(logits)[-k]
    return np.where(logits >= kth, logits, -np.inf)

def top_p_filter(logits, p):
    logits = np.asarray(logits, float)
    pr = softmax(logits)
    order = np.argsort(-pr, kind="stable")
    cum = np.cumsum(pr[order])
    n_keep = int(np.searchsorted(cum, p - 1e-12) + 1)
    keep = np.zeros(len(logits), bool); keep[order[:n_keep]] = True
    return np.where(keep, logits, -np.inf)

def sample_token(logits, rng, T=1.0, k=None, p=None):
    z = np.asarray(logits, float) / T
    if k is not None:
        z = top_k_filter(z, k)
    if p is not None:
        z = top_p_filter(z, p)
    return int(rng.choice(len(z), p=softmax(z)))

def entropy(probs):
    probs = np.asarray(probs, float)
    nz = probs[probs > 0]
    return float(-np.sum(nz * np.log(nz)))

def lcs_len(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]

def rouge_l(cand, ref):
    l = lcs_len(cand, ref)
    if l == 0:
        return 0.0
    p, r = l / len(cand), l / len(ref)
    return 2 * p * r / (p + r)

def distinct_n(texts, n):
    grams = [tuple(t[i:i + n]) for t in texts for i in range(len(t) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0

def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`How many parameters does an LSTM layer with input size 50 and hidden size 100 have?`,a:60400,tol:0,why:md`$4\times(100\cdot150 + 100) = 60{,}400$.`},
{t:"num",q:md`A word–context pair has joint probability 0.02, and the marginals are 0.1 and 0.05. What is its PMI in nats? (4 decimal places)`,a:1.386294,tol:2e-4,why:md`$\ln(0.02/0.005) = \ln4$.`},
{t:"num",q:md`What is the BLEU-2 score of the candidate "a cat" against the single reference "a cat sat"? (4 decimal places)`,a:0.606531,tol:2e-4,why:md`Both precisions are 1, and the brevity penalty is $\exp(1 - 3/2) = e^{-0.5}\approx0.6065$.`},
{t:"num",q:md`What is the perplexity of a uniform model over a 50,000-token vocabulary?`,a:50000,tol:0,why:md`Cross-entropy $\ln50000$, so perplexity $50{,}000$.`},
{t:"num",q:md`How many binary-branching trees have 5 leaves in a fixed order?`,a:14,tol:0,why:md`The Catalan number $C_4 = 14$.`},
{t:"mc",q:md`What is exposure bias?`,o:["A model trained only on gold prefixes never learns to recover from its own mistakes, which it meets at generation time","The tendency of models to repeat the training data","Bias in the training data toward common topics","The extra loss from padding tokens"],a:0,why:md`Teacher forcing makes training efficient and stable but creates this train–test mismatch. Scheduled sampling and sequence-level training (including the reinforcement learning of the Hadal zone) address it.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Bahdanau attention computes a different context vector at every decoder step","Gradient clipping fixes vanishing gradients in RNNs","The inside algorithm and CKY share the same dynamic programme with sum replaced by max","Nucleus sampling with p = 1 is ordinary sampling from the full distribution","BERT's masked-language-model loss uses every token in the sequence"],a:[0,2,3],why:md`Clipping only caps large gradients. BERT computes its loss only at the selected 15% of positions.`},
{t:"proof",q:md`Show that greedy decoding can be arbitrarily worse than the most probable output: for any $\varepsilon > 0$, construct a two-step model where the greedy sequence has probability below $\varepsilon$ while the best sequence has probability above $\tfrac13$.`,sol:md`Let the first token be $a$ with probability $0.5 + \delta$ or $b$ with probability $0.5 - \delta$, for small $\delta > 0$. After $a$, let there be $m$ equally likely second tokens, each with probability $1/m$; after $b$, a single second token with probability 1.

Greedy picks $a$ (the larger first probability), then any second token, for a total probability of $(0.5 + \delta)/m$, which is below $\varepsilon$ once $m > 1/\varepsilon$. The sequence starting with $b$ has probability $0.5 - \delta > \tfrac13$ for $\delta < \tfrac16$.

So greedy decoding's local choices can miss the global mode by an unbounded factor. Beam search with width 2 finds the better sequence here, but similar constructions defeat any fixed beam width. ∎`}
]},
project:{hours:18,title:"Neural machine translation, from recurrence to pre-training",
brief:md`Build a translation system three ways and compare them honestly.

**Data.** A German–English or Spanish–English corpus of about 200,000 sentence pairs (for example IWSLT or the Tatoeba-derived sets on OPUS), with its standard development and test sets. Learn a joint BPE vocabulary of about 8,000 tokens (DE 204).

**Requirements**

1. **Sequence-to-sequence with attention.** A bidirectional LSTM encoder and an LSTM decoder with Bahdanau or Luong attention, in PyTorch, trained with teacher forcing and gradient clipping.
2. **Decoding.** Greedy decoding and your own beam search with length normalisation; tune the beam width and length penalty on the development set.
3. **Evaluation.** Report sacreBLEU (with its signature string) and chrF, with bootstrap confidence intervals (DE 201), plus a blind human-style evaluation of 50 sentences that you score yourself for adequacy and fluency.
4. **A transformer baseline.** Train a small transformer encoder–decoder on the same data and budget (DE 404 covers the architecture; you may use library components).
5. **Pre-training.** Fine-tune a pre-trained translation model (for example a MarianMT checkpoint) on a few thousand of your training pairs and compare it with both.
6. **Analysis.** Plot attention maps for ten sentences and say whether they look like alignments; analyse BLEU by sentence length; and categorise 30 errors.

**Write-up (four pages):** the systems, a results table with uncertainty, decoding ablations, the human evaluation and the error analysis.`,
rubric:["LSTM attention model trained correctly, with clipping and teacher forcing","Own beam search with tuned length normalisation","sacreBLEU and chrF with confidence intervals, plus a small human evaluation","Transformer and pre-trained baselines under comparable budgets","Attention, length and error analysis","Clear write-up"]}
});
