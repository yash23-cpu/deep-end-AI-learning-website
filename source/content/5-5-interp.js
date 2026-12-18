DE.course({
id:"interp",code:"DE 505",zone:5,order:5,title:"Mechanistic Interpretability",
tagline:"The residual stream and circuits, probes and linear representations, superposition, sparse dictionary learning, causal interventions, and what training actually builds.",
modeled:[["ARENA: Alignment Research Engineer Accelerator, interpretability chapter","https://www.arena.education/"],["The Transformer Circuits Thread","https://transformer-circuits.pub/"]],
texts:[["Bereska and Gavves, Mechanistic Interpretability for AI Safety: A Review (2024)","https://arxiv.org/abs/2404.14082"],["Nanda, A Comprehensive Mechanistic Interpretability Explainer and Glossary","https://www.neelnanda.io/mechanistic-interpretability/glossary"]],
prereq:["tf"],
intro:md`We can build models that write code and prove theorems, and we largely cannot say how they do it. **Mechanistic interpretability** tries to reverse-engineer trained networks into human-understandable algorithms, the way one might decompile a binary. It is young, contested and fast-moving, and it matters: if we cannot see what a model is computing, we must take its behaviour on trust.

This course works through the field's core ideas in the order they build on each other. It begins with the linear algebra that makes transformers decomposable, the residual stream and its circuits. It then covers probes and linear representations, the puzzle of superposition, sparse dictionary learning as a partial answer, causal interventions that turn correlations into evidence, and case studies (induction heads and grokking) where the algorithm a network learned has been fully worked out.

It draws on Anthropic's Transformer Circuits papers, the ARENA curriculum and the primary literature. It assumes DE 404.

**Format.** Six modules whose labs have known ground truth: an attention-only transformer decomposed exactly, a concept planted and then erased, superposition reproduced from scratch, a sparse autoencoder that must rediscover planted features, patching experiments on a network with redundancy built in, and the Fourier algorithm for modular addition.`,
modules:[
{id:"mi1",title:"The residual stream and transformer circuits",
brief:md`
## Opening the black box

Neuroscientists have studied brains by recording single neurons since the 1950s, when Hubel and Wiesel found cells in the cat's visual cortex that fire for edges at particular orientations. Interpretability researchers have a large advantage over them: every weight and every activation of a neural network can be read exactly, copied, and changed at will. What they lack is a theory of which quantities to look at. **Mechanistic interpretability** aims to reverse-engineer trained networks into algorithms a person can understand, and its first step is to find a description of the transformer in which the pieces separate cleanly.

Olah et al.'s "Zoom In" (2020) set out the programme for vision models: networks contain **features** (directions in activation space that represent something), connected by weights into **circuits** (subgraphs that implement something), and similar features and circuits recur across models. They traced curve detectors in InceptionV1 back through the weights, neuron by neuron. Elhage et al.'s "A Mathematical Framework for Transformer Circuits" (2021) did the corresponding groundwork for transformers.

## The residual stream

The key observation is that a transformer's layers never overwrite their input. Each attention layer and each MLP reads from the **residual stream**, computes something, and *adds* its output back. The residual stream at the end is the sum of the embedding and every component's output, and the logits are a linear function of that sum. So the stream is best thought of as a shared communication channel, a bus, into which every component writes and from which every later component reads, each through its own linear projection. Components can communicate only through it.

This makes linear decompositions exact, or nearly so. **Direct logit attribution** splits a logit into the contributions of each component's output, dotted with the unembedding direction of the token; with no layer norm, those contributions sum exactly to the logit, as the lab verifies. In real models the final layer norm's scale is frozen at its observed value to make the decomposition linear again. The **logit lens** (nostalgebraist, 2020) applies the unembedding to the residual stream after each layer, showing how the prediction forms; in GPT-2 the eventual answer often became the top token several layers before the end. The **tuned lens** (Belrose et al., 2023) trains a small affine map per layer, which makes the readout reliable in models where the raw logit lens fails.

## Attention heads as two circuits

An attention head does two separable things. Its **QK circuit**, $W_QW_K^\top$, a bilinear form on the residual stream, decides *where* each position attends. Its **OV circuit**, $W_VW_O$, decides *what* information is moved from the attended position and how it is written into the destination. Both are low-rank, with rank at most the head dimension, so each head reads from and writes to small subspaces of a much larger stream.

For a one-layer attention-only transformer, the proof in this module expands the logits exactly into a **direct path** $W_EW_U$, which acts as a table of bigram statistics, plus one term per head. Each head's term is a set of **skip-trigrams**: "when the current token is A and an earlier token is B, raise the logit of C". The $V\times V$ matrix $W_EW_VW_OW_U$ can be inspected directly; if its eigenvalues are mostly positive, attending to a token raises that token's own logit, and the head is a **copying** head. Elhage et al. found many such heads.

With two layers something new appears: **composition**. A later head's query, key or value can read what an earlier head wrote (Q-, K- and V-composition), so the path expansion contains "virtual attention heads" formed by pairs. Module 6 shows the most important example, the induction head, built by K-composition with a previous-token head.

:::check The residual stream of GPT-2 small has 768 dimensions and each of its 144 heads writes to a 64-dimensional subspace. What does this suggest about how much information each head can communicate, and about crowding in the stream?
Each head's output occupies at most 64 dimensions, and 144 heads plus 12 MLP layers write into the same 768. The stream is heavily shared, so components must write into overlapping subspaces and read selectively. This crowding is one motivation for the superposition hypothesis of module 3.
:::

## MLPs

MLP layers hold about two-thirds of a transformer's parameters and are harder to decompose, because their nonlinearity breaks the linear algebra above. Geva et al. (2021) proposed a useful reading: the first matrix's rows act as **keys** that detect patterns in the input, and the second matrix's columns act as **values** written to the stream when their key matches, so an MLP behaves like a large key–value memory. Factual recall, in module 5, turns out to rely heavily on MLPs in this way.

:::pitfall The logit lens is not the model's belief
Decoding an intermediate residual stream with the final unembedding assumes the stream is already in the output basis. Early layers often are not, so the logit lens can show nonsense that tells you nothing about what those layers represent. Treat it as a cheap first look, not a measurement.
:::

## The lab

You will build an attention-only transformer from its weight matrices, check that direct logit attribution sums exactly to the logits, implement the logit lens, and compute QK and OV circuits and the copying score.
`,
read:[
{min:120,t:"Elhage et al., A Mathematical Framework for Transformer Circuits (2021)",u:"https://transformer-circuits.pub/2021/framework/index.html",req:true},
{min:30,t:"Olah et al., Zoom In: An Introduction to Circuits (2020)",u:"https://distill.pub/2020/circuits/zoom-in/",req:true},
{min:20,t:"nostalgebraist, interpreting GPT: the logit lens (2020)",u:"https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens",req:true},
{min:35,t:"Belrose et al., Eliciting Latent Predictions from Transformers with the Tuned Lens (2023)",u:"https://arxiv.org/abs/2303.08112",req:false},
{min:30,t:"Geva, Schuster, Berant and Levy, Transformer Feed-Forward Layers Are Key-Value Memories (2021)",u:"https://arxiv.org/abs/2012.14913",req:false}],
ex:[
{t:"num",q:md`In a two-layer attention-only transformer with 8 heads per layer, how many paths from the embedding to the unembedding does the path expansion contain (the direct path, paths through one head, and paths through one head in each layer)?`,a:81,tol:0,why:md`$1 + 16 + 8\times8$. The 64 two-head paths are the "virtual attention heads" formed by composition.`},
{t:"num",q:md`With $d_{\text{model}} = 512$ and $d_{\text{head}} = 64$, what is the largest possible rank of a head's $W_VW_O$, a $512\times512$ matrix?`,a:64,tol:0,why:md`It factors through 64 dimensions. Each head reads from and writes to a low-rank subspace of the residual stream.`},
{t:"num",q:md`A head's OV circuit has eigenvalues 3, 2 and −1 (all others zero). What is its copying score $\sum_i\lambda_i/\sum_i|\lambda_i|$? (4 decimal places)`,a:0.666667,tol:2e-4,why:md`$(3 + 2 - 1)/(3 + 2 + 1)$. Mostly positive eigenvalues mean that attending to a token raises that token's own logit: the head copies.`},
{t:"mc",q:md`Why is direct logit attribution only approximate in a real transformer?`,o:["The final layer norm divides by a data-dependent scale, so the logit is not exactly linear in the components; the usual fix is to freeze that scale at its value on the run being analysed","Because attention is causal","Because the unembedding is not linear","Because heads in the same layer cannot be separated"],a:0,why:md`With the layer-norm scale frozen, the logit is again a sum of per-component terms. Indirect effects, through later layers, are not captured at all: those need the interventions of module 5.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Each layer reads from the residual stream and adds its output back to it","The QK circuit determines where a head attends; the OV circuit determines what it moves","The logit lens decodes intermediate residual streams with the final unembedding","Two heads in the same layer can compose with each other","Geva et al. argued that MLP layers act like key–value memories"],a:[0,1,2,4],why:md`Composition needs one head's output to be in the residual stream before the other reads it, so the heads must be in different layers.`},
{t:"proof",q:md`Consider a one-layer attention-only transformer with no layer norm, embedding $W_E$, unembedding $W_U$ and heads $h$ with attention patterns $A^h$. Using row vectors, prove that the logits at position $t$ are
$$\ell_t = e_{x_t}W_EW_U + \sum_h\sum_{s\le t}A^h_{ts}\,e_{x_s}W_EW_V^hW_O^hW_U,$$
and interpret each term.`,sol:md`The residual stream at position $t$ starts as the embedding $r^0_t = e_{x_t}W_E$. Head $h$ outputs $\sum_{s\le t}A^h_{ts}\,r^0_sW_V^hW_O^h$: a weighted average of the value vectors of earlier positions, projected by $W_O^h$. The layer adds all heads' outputs, so the final residual stream is $r_t = r^0_t + \sum_h\sum_sA^h_{ts}r^0_sW_V^hW_O^h$, and the logits are $r_tW_U$. Substituting $r^0_s = e_{x_s}W_E$ and distributing $W_U$ over the sum gives the formula.

The first term, $W_EW_U$, is the **direct path**: a bigram table predicting the next token from the current one. Each head contributes a **skip-trigram** term: the current token determines, through the QK circuit inside $A^h$, which earlier tokens to attend to, and the attended token $x_s$ changes the logits through the $V\times V$ **OV circuit** $W_EW_V^hW_O^hW_U$. The decomposition is exact because, with the attention patterns fixed, everything is linear. ∎`}
],
lab:{title:"Lab: attention-only transformers, direct logit attribution and OV circuits",pkgs:["numpy"],
prompt:md`Use row vectors: a sequence's residual stream is a $T\times d$ matrix.

1. \`attn_head(X, W_Q, W_K, W_V, W_O)\`: causal attention scaled by $\sqrt{d_{\text{head}}}$; return \`(output, pattern)\`.
2. \`run_attn_only(tokens, W_E, layers, W_U)\`: \`layers\` is a list of layers, each a list of heads \`(W_Q, W_K, W_V, W_O)\`. Every head in a layer reads the same residual stream, and their outputs are added to it. Return \`(logits, cache)\` where the cache holds \`"embed"\`, each head's output under \`(layer, head)\`, its pattern under \`("pattern", layer, head)\` and the residual stream after each layer under \`("resid", layer)\`.
3. \`direct_logit_attribution(cache, W_U, targets)\`: for the embedding and each head, the contribution to the logit of \`targets[t]\` at every position \`t\`, as a dict keyed like the cache.
4. \`logit_lens(cache, W_U, n_layers)\`: the logits decoded from the embedding and from the residual stream after each layer.
5. \`ov_circuit(W_E, W_V, W_O, W_U)\`, \`qk_circuit(W_E, W_Q, W_K)\` (entry $[i, j]$ is query token $i$'s unscaled score on key token $j$) and \`copying_score(M)\`, the sum of the real parts of the eigenvalues over the sum of their absolute values.`,
starter:md`import numpy as np

def attn_head(X, W_Q, W_K, W_V, W_O):
    pass

def run_attn_only(tokens, W_E, layers, W_U):
    pass

def direct_logit_attribution(cache, W_U, targets):
    pass

def logit_lens(cache, W_U, n_layers):
    pass

def ov_circuit(W_E, W_V, W_O, W_U):
    pass

def qk_circuit(W_E, W_Q, W_K):
    pass

def copying_score(M):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
V, d, dh = 12, 16, 4
W_E = rng.normal(size=(V, d)) / np.sqrt(d)
W_U = rng.normal(size=(d, V))
def head():
    return tuple(rng.normal(size=s) / np.sqrt(d) for s in [(d, dh), (d, dh), (d, dh), (dh, d)])
layers = [[head(), head()], [head()]]
toks = rng.integers(0, V, 7)
X = W_E[toks]
out, A = attn_head(X, *layers[0][0])
assert np.allclose(A.sum(1), 1) and np.allclose(np.triu(A, 1), 0), "causal attention"
assert np.allclose(out[0], X[0] @ layers[0][0][2] @ layers[0][0][3]), "the first position can only attend to itself"
logits, cache = run_attn_only(toks, W_E, layers, W_U)
assert logits.shape == (7, V)
r1 = cache[("resid", 0)]
assert np.allclose(r1, X + cache[(0, 0)] + cache[(0, 1)]), "heads in a layer read the same residual stream and add to it"
tg = rng.integers(0, V, 7)
dla = direct_logit_attribution(cache, W_U, tg)
assert set(dla) == {"embed", (0, 0), (0, 1), (1, 0)}
total = sum(dla.values())
assert np.allclose(total, logits[np.arange(7), tg]), "with no layer norm, the logit is exactly the sum of the components' direct contributions"
ll = logit_lens(cache, W_U, 2)
assert len(ll) == 3 and np.allclose(ll[-1], logits) and np.allclose(ll[0], W_E[toks] @ W_U)
Wv, Wo, Wq, Wk = layers[0][0][2], layers[0][0][3], layers[0][0][0], layers[0][0][1]
assert np.allclose(ov_circuit(W_E, Wv, Wo, W_U), W_E @ Wv @ Wo @ W_U) and ov_circuit(W_E, Wv, Wo, W_U).shape == (V, V)
Q = qk_circuit(W_E, Wq, Wk)
assert np.isclose(Q[toks[3], toks[1]], (X[3] @ Wq) @ (X[1] @ Wk)), "entry [i, j] is the score of query token i on key token j, before scaling"
assert np.isclose(copying_score(np.eye(5)), 1) and np.isclose(copying_score(-np.eye(5)), -1)
assert abs(copying_score(np.array([[0, 1], [-1, 0.0]]))) < 1e-12, "a rotation neither copies nor suppresses"
W_Ec = np.eye(V, d)
Wv_c = np.eye(d, dh); Wo_c = np.eye(dh, d)
W_Uc = np.eye(d, V)
assert copying_score(ov_circuit(W_Ec, Wv_c, Wo_c, W_Uc)) > 0.99, "a head that moves token identity unchanged copies"
assert copying_score(ov_circuit(W_E, Wv, Wo, W_U)) < 0.9
print("all good")
`,
solution:md`import numpy as np


def attn_head(X, W_Q, W_K, W_V, W_O):
    T = len(X)
    S = (X @ W_Q) @ (X @ W_K).T / np.sqrt(W_Q.shape[1])
    S = np.where(np.tril(np.ones((T, T), bool)), S, -np.inf)
    A = np.exp(S - S.max(1, keepdims=True))
    A /= A.sum(1, keepdims=True)
    return A @ X @ W_V @ W_O, A


def run_attn_only(tokens, W_E, layers, W_U):
    X = W_E[tokens]
    cache = {"embed": X.copy()}
    for li, heads in enumerate(layers):
        outs = []
        for hi, (W_Q, W_K, W_V, W_O) in enumerate(heads):
            out, A = attn_head(X, W_Q, W_K, W_V, W_O)
            cache[(li, hi)] = out
            cache[("pattern", li, hi)] = A
            outs.append(out)
        X = X + sum(outs)
        cache[("resid", li)] = X.copy()
    return X @ W_U, cache


def direct_logit_attribution(cache, W_U, targets):
    comps = {k: v for k, v in cache.items() if k == "embed" or (isinstance(k, tuple) and isinstance(k[0], int))}
    cols = W_U[:, targets].T
    return {k: np.sum(v * cols, axis=1) for k, v in comps.items()}


def logit_lens(cache, W_U, n_layers):
    out = [cache["embed"] @ W_U]
    for li in range(n_layers):
        out.append(cache[("resid", li)] @ W_U)
    return out


def ov_circuit(W_E, W_V, W_O, W_U):
    return W_E @ W_V @ W_O @ W_U


def qk_circuit(W_E, W_Q, W_K):
    return W_E @ W_Q @ W_K.T @ W_E.T


def copying_score(M):
    ev = np.linalg.eigvals(M)
    return float(np.sum(ev.real) / np.sum(np.abs(ev)))
`}},
{id:"mi2",title:"Probes, linear representations and steering",
brief:md`
## Asking what a representation contains

The simplest interpretability question is whether some property can be read off a model's activations. A **probe** is a small classifier trained to predict the property, such as part of speech, sentiment or whether a statement is true, from the activations at one layer. Alain and Bengio (2016) introduced linear probes for this; Hewitt and Manning (2019) found that a linear transformation of BERT's activations recovered the distances between words in their syntax trees.

Probes are easy and informative, but their results are easy to over-read, and Belinkov's review (2022) catalogues the traps. Comparative psychology has a cautionary tale for this: the horse Clever Hans appeared to do arithmetic, until Oskar Pfungst showed in 1907 that it was reading its questioner's unconscious cues. A successful probe can be a Clever Hans of its own.

**The probe may be doing the work.** A sufficiently expressive probe can learn the property from almost any representation, including random ones. Hewitt and Liang (2019) proposed **control tasks**: assign each word type a random label and train the same probe on it. A probe that also does well on the control task is memorising, not reading. The difference, **selectivity**, is what should be reported. The lab shows this concretely: in a high-dimensional representation, a linear probe learns arbitrary labels almost perfectly.

**Decodable is not used.** That information can be extracted does not mean the model relies on it. The information might be present incidentally, carried along in the residual stream and never read by anything downstream. Only an **intervention**, removing or changing the information and observing the model's behaviour, can show use.

## Linear representations

Why should linear probes work at all? The **linear representation hypothesis** holds that models represent many concepts as directions in activation space. Its earliest evidence was word-vector arithmetic: Mikolov et al. (2013) found that the vector for "king" minus "man" plus "woman" lay close to "queen". Park, Choe and Veitch (2023) formalised the hypothesis for language models, relating the directions used to read a concept (probes) to the directions used to add it (steering), and showed they coincide under a particular "causal" inner product. Marks and Tegmark (2023) found a direction separating true from false statements that generalised across datasets.

The simplest estimate of a concept direction is the **difference of class means**, which is often as good as a trained probe and less prone to fitting noise.

## Erasure

If a concept lives in a direction, removing that direction should remove the concept. Projecting activations onto the orthogonal complement of the mean-difference direction makes the class means equal, and the proof in this module shows that equal class means are exactly what it takes for every linear function to have the same average in both classes. Belrose et al.'s **LEACE** (2023) found the least-damaging linear transformation that achieves this, accounting for the covariance; it renders every linear classifier no better than a constant. Erasure is an intervention: if erasing the gender direction changes the model's pronoun predictions, the model was using it.

Linear erasure removes linear information only. The lab plants a concept in two ways, as a shift of the mean along one direction and as a change of variance along another, and shows that after erasing the first, a linear probe falls to chance while a quadratic probe still finds the concept.

## Steering

The reverse intervention adds a direction. **Activation addition** (Turner et al., 2023) computed the difference in activations between two prompts, such as "Love" and "Hate", and added it to the residual stream during generation, shifting the sentiment of the output without any training. Representation engineering generalised the idea. Arditi et al. (2024) found that refusal of harmful requests in many open chat models is mediated largely by a single direction: ablating it made the models comply, and adding it made them refuse harmless requests. This is a striking demonstration of linear structure and an uncomfortable one for safety training, as DE 506 discusses.

:::check A truth probe trained on simple factual statements reaches 95% on held-out statements of the same kind. What else would you want before calling its direction "the model's representation of truth"?
Generalisation to different kinds of statements and to negations; a control for confounds such as statement length or word frequency; and an intervention, such as showing that adding or removing the direction changes the model's judgements of truth in the expected way.
:::

:::pitfall Steering with the wrong magnitude
A steering vector that is too small does nothing, and one that is too large pushes activations far off the distribution the model was trained on, producing gibberish that looks like an effect. Sweep the coefficient, and measure side effects on unrelated tasks as well as the intended change.
:::

## The lab

You will train logistic-regression probes, measure selectivity with control tasks, estimate a concept direction from class means, erase it and confirm that no linear probe survives while a nonlinear one does, and implement steering.
`,
read:[
{min:40,t:"Belinkov, Probing Classifiers: Promises, Shortcomings, and Advances (2022)",u:"https://arxiv.org/abs/2102.12452",req:true},
{min:30,t:"Hewitt and Liang, Designing and Interpreting Probes with Control Tasks (2019)",u:"https://arxiv.org/abs/1909.03368",req:true},
{min:40,t:"Park, Choe and Veitch, The Linear Representation Hypothesis and the Geometry of Large Language Models (2023)",u:"https://arxiv.org/abs/2311.03658",req:true},
{min:40,t:"Belrose et al., LEACE: Perfect Linear Concept Erasure in Closed Form (2023)",u:"https://arxiv.org/abs/2306.03819",req:false},
{min:30,t:"Turner et al., Steering Language Models With Activation Engineering (2023)",u:"https://arxiv.org/abs/2308.10248",req:false},
{min:35,t:"Marks and Tegmark, The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets (2023)",u:"https://arxiv.org/abs/2310.06824",req:false}],
ex:[
{t:"num",q:md`Two classes of activations are Gaussian with identical isotropic covariance $\sigma^2I$, $\sigma = 1$, and means $4$ units apart. What is the best accuracy any classifier can reach with equal priors? (4 decimal places)`,a:0.97725,tol:2e-4,why:md`The optimal boundary is the perpendicular bisector, at distance 2 from each mean, so accuracy is $\Phi(2)\approx0.977$. Here the optimal classifier is linear, and a linear probe can reach it.`},
{t:"num",q:md`A probe reaches 92% on a linguistic task and 78% on a control task that assigns random labels to word types. What is its selectivity?`,a:0.14,tol:1e-9,why:md`$0.92 - 0.78$. Low selectivity means the probe can memorise arbitrary labels from the representation, so its task accuracy says more about the probe than about the model.`},
{t:"num",q:md`Adding a steering vector $\alpha u$ with $\alpha = 5$ to the final residual stream, where $u\cdot W_U[:, t] = 0.8$, changes token $t$'s logit by how much (ignoring layer norm)?`,a:4,tol:1e-9,why:md`The unembedding is linear: $5\times0.8$. Steering earlier in the network acts through every later layer and has to be measured.`},
{t:"mc",q:md`A linear probe recovers part-of-speech tags from layer 6 with 97% accuracy. What does this establish?`,o:["That the information is linearly decodable from layer 6, not that the model uses it; showing use requires an intervention, such as erasing or changing the direction and observing the model's behaviour change","That layer 6 computes part of speech","That the model uses part of speech to predict the next token","That no other layer contains the information"],a:0,why:md`Probing is correlational. Erasure, as with LEACE, and steering are the interventional counterparts.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The difference of class means is a simple and often strong estimate of a concept direction","After erasing the mean-difference direction, no linear classifier can do better than chance on a binary concept with equal priors, if the class means are estimated exactly","Nonlinear information about the concept may remain after linear erasure","Adding a steering vector to the residual stream can change a model's behaviour without any training","A probe's accuracy is independent of its capacity"],a:[0,1,2,3],why:md`A more expressive probe can learn more, including from noise; hence control tasks and selectivity.`},
{t:"proof",q:md`Let $X\in\mathbb R^d$ be a random vector with class-conditional means $\mu_0, \mu_1$ for a binary label $Y$, and let $u = (\mu_1 - \mu_0)/\lVert\mu_1 - \mu_0\rVert$ and $P = I - uu^\top$. Prove that $\mathbb E[w^\top PX\mid Y = 1] = \mathbb E[w^\top PX\mid Y = 0]$ for every $w$, and conversely that if $\mu_1\ne\mu_0$ there is a $w$ with $\mathbb E[w^\top X\mid Y = 1]\ne\mathbb E[w^\top X\mid Y = 0]$.`,sol:md`By linearity of expectation, $\mathbb E[w^\top PX\mid Y = y] = w^\top P\mu_y$, so the difference between the classes is $w^\top P(\mu_1 - \mu_0)$. Since $\mu_1 - \mu_0 = \lVert\mu_1 - \mu_0\rVert u$ and $Pu = u - u(u^\top u) = 0$, the difference is 0 for every $w$.

Conversely, take $w = \mu_1 - \mu_0$: then $w^\top\mu_1 - w^\top\mu_0 = \lVert\mu_1 - \mu_0\rVert^2 > 0$. ∎

So equal class means are exactly the condition under which every linear function has the same average in both classes. Belrose et al. show that this is the right notion of linear erasure: it makes every linear classifier no better than a constant under convex losses, and LEACE achieves it with the least possible change to the data (an oblique rather than orthogonal projection, which also accounts for the covariance). The proof is the binary case with an orthogonal projection.`}
],
lab:{title:"Lab: probes, control tasks, concept erasure and steering",pkgs:["numpy"],
prompt:md`1. \`train_logreg(X, y, l2=1e-3, iters=500, lr=0.5)\`: full-batch gradient descent on the mean logistic loss plus $\frac{l_2}2\lVert w\rVert^2$ (no penalty on the bias), from zeros. Return \`(w, b)\`.
2. \`probe_accuracy(w, b, X, y)\`, \`fit_and_score(Xtr, ytr, Xte, yte, **kw)\` and \`selectivity(Xtr, ytr, ctr, Xte, yte, cte, **kw)\`: accuracy on the real task minus accuracy on the control task.
3. \`mean_diff_direction(X, y)\`: the unit vector from the class-0 mean to the class-1 mean.
4. \`erase(X, u)\`: project every row onto the orthogonal complement of \`u\`.
5. \`steer(X, u, alpha)\`: add \`alpha\` times the unit vector along \`u\` to every row.`,
starter:md`import numpy as np

def train_logreg(X, y, l2=1e-3, iters=500, lr=0.5):
    pass

def probe_accuracy(w, b, X, y):
    pass

def fit_and_score(Xtr, ytr, Xte, yte, **kw):
    pass

def selectivity(Xtr, ytr, ctr, Xte, yte, cte, **kw):
    pass

def mean_diff_direction(X, y):
    pass

def erase(X, u):
    pass

def steer(X, u, alpha):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
d, n = 32, 4000
c = rng.normal(size=d); c[1] = 0; c /= np.linalg.norm(c)
y = (rng.random(n) < 0.5).astype(float)
X = rng.normal(size=(n, d)) + np.outer(2 * y - 1, c)
X[:, 1] *= 1 + 2 * y
tr, te = slice(0, 3000), slice(3000, None)
w, b = train_logreg(X[tr], y[tr])
p = 1 / (1 + np.exp(-(X[tr] @ w + b)))
assert np.linalg.norm(X[tr].T @ (p - y[tr]) / 3000 + 1e-3 * w) < 1e-3, "gradient descent should reach the regularised optimum"
acc = probe_accuracy(w, b, X[te], y[te])
assert 0.8 < acc < 0.95, acc
u = mean_diff_direction(X[tr], y[tr])
assert np.isclose(np.linalg.norm(u), 1) and u @ c > 0.95, "the difference of class means recovers the concept direction"
E = erase(X, u)
assert np.allclose(E @ u, 0), "nothing remains along u"
assert np.allclose(E[tr][y[tr] == 1].mean(0), E[tr][y[tr] == 0].mean(0), atol=1e-9), "class means coincide after erasure"
assert fit_and_score(E[tr], y[tr], E[te], y[te]) < 0.56, "no linear probe can recover the concept"
Q = np.hstack([E, E ** 2]); Q = (Q - Q[tr].mean(0)) / Q[tr].std(0)
assert fit_and_score(Q[tr], y[tr], Q[te], y[te]) > 0.65, "but a nonlinear probe still can: the concept also lives in a variance"
assert np.allclose(steer(np.zeros((2, d)), 3 * c, 2.0), 2.0 * c)
def control_setup(d, T=200):
    emb = rng.normal(size=(T, d)); types = rng.integers(0, T, n)
    Xw = emb[types] + 0.3 * rng.normal(size=(n, d))
    true = (emb[:, 0] > 0).astype(float)[types]
    ctrl = (rng.random(T) < 0.5).astype(float)[types]
    return Xw, true, ctrl
Xs, ts, cs = control_setup(16)
s_small = selectivity(Xs[tr], ts[tr], cs[tr], Xs[te], ts[te], cs[te])
Xb, tb, cb = control_setup(256)
s_big = selectivity(Xb[tr], tb[tr], cb[tr], Xb[te], tb[te], cb[te])
assert s_small > 0.2 and s_big < 0.1, "in a large space a linear probe memorises arbitrary word-type labels: high accuracy, low selectivity"
print("all good")
`,
solution:md`import numpy as np


def train_logreg(X, y, l2=1e-3, iters=500, lr=0.5):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / n + l2 * w)
        b -= lr * g.mean()
    return w, b


def probe_accuracy(w, b, X, y):
    return float(np.mean(((X @ w + b) > 0) == (y > 0.5)))


def fit_and_score(Xtr, ytr, Xte, yte, **kw):
    w, b = train_logreg(Xtr, ytr, **kw)
    return probe_accuracy(w, b, Xte, yte)


def selectivity(Xtr, ytr, ctr, Xte, yte, cte, **kw):
    return fit_and_score(Xtr, ytr, Xte, yte, **kw) - fit_and_score(Xtr, ctr, Xte, cte, **kw)


def mean_diff_direction(X, y):
    u = X[y == 1].mean(0) - X[y == 0].mean(0)
    return u / np.linalg.norm(u)


def erase(X, u):
    u = u / np.linalg.norm(u)
    return X - np.outer(X @ u, u)


def steer(X, u, alpha):
    return X + alpha * u / np.linalg.norm(u)
`}},
{id:"mi3",title:"Superposition and polysemanticity",
brief:md`
## The neuron problem

If every neuron in a network represented one interpretable thing, interpretability would be a matter of cataloguing neurons. Some neurons are like that: curve detectors, a neuron for a specific programming language. Many are not. A single neuron in InceptionV1 responds both to cat faces and to the fronts of cars; neurons in language models fire for unrelated mixtures of contexts. These are **polysemantic** neurons, and they are the rule rather than the exception.

Arora et al. (2018) found the same phenomenon in word embeddings: the vector for a polysemous word such as "tie" is approximately a weighted sum of vectors for its separate senses, which can be recovered by sparse coding. Elhage et al.'s "Toy Models of Superposition" (2022) offered an explanation for networks in general.

## Superposition

The hypothesis is that networks represent **more features than they have dimensions**, by assigning features to directions that are not orthogonal. Two facts make this possible. First, in high dimensions there are exponentially many **nearly orthogonal** directions: the Johnson–Lindenstrauss lemma implies that a space of a few thousand dimensions can hold millions of directions with small pairwise overlaps. Second, real features are **sparse**: any given token involves only a tiny fraction of all the concepts a model knows. If two features are rarely active together, their interference rarely matters.

Superposition is lossy compression with a decoder that can tolerate collisions. Signal processing has a precise theory of the same trade. **Compressed sensing** (Candès, Romberg and Tao; Donoho, 2006) shows that a sparse signal in a high-dimensional space can be recovered exactly from far fewer random linear measurements than its dimension, by exploiting sparsity at decoding time. A network in superposition is doing something similar, with learned rather than random measurements and a ReLU in place of an optimisation solver.

## The toy model

Elhage et al. studied a deliberately minimal setting. Take $n$ features, each zero with probability $S$ (the sparsity) and otherwise uniform on $[0, 1]$, with importances $I_i$. Compress them into $m < n$ dimensions with a matrix $W$ and reconstruct with $\operatorname{ReLU}(W^\top Wx + b)$, minimising importance-weighted squared error. Then vary the sparsity.

When features are dense, the model behaves like principal component analysis: it represents the $m$ most important features in orthogonal directions and ignores the rest. As sparsity increases, it begins storing extra features in superposition, and at high sparsity it stores all of them, in strikingly regular geometric arrangements: antipodal pairs, triangles, and, for five features in two dimensions, a regular pentagon. The lab reproduces exactly this transition. The ReLU and negative biases are essential: they clip the small positive interference that appears when only one feature is active, and negative interference is clipped for free. The proof in this module shows why a linear model cannot do the same: its interference cost does not shrink with sparsity.

The paper found much more: phase diagrams with sharp boundaries between representing a feature, storing it in superposition, and dropping it; "sticky" values of the dimensions per feature at simple fractions, corresponding to these geometric arrangements; and superposition persisting when the model must also compute with the features, not just store them.

:::check In the toy model, why do antipodal pairs (a feature and its negative direction sharing one dimension) appear first as sparsity increases?
Two features stored as $+v$ and $-v$ interfere only negatively: when one is active, the other's output is pushed below zero and the ReLU removes it entirely. Negative interference is free, so this is the cheapest way to fit a second feature into one dimension.
:::

## Privileged bases

The toy model also clarifies when individual neurons can be meaningful at all. A representation has a **privileged basis** if something in the architecture treats its coordinates differently from other directions, as an elementwise nonlinearity does. The residual stream has no privileged basis: it is only read and written linearly, and the exam proves that rotating it, with the weights rotated to match, leaves the model unchanged. MLP neurons do have one, so features can align with neurons, but superposition means they often do not. Either way, the natural unit of analysis is the feature, a direction, not the neuron.

## What follows

If superposition is real, then neither neurons nor residual dimensions are the right units, and interpretability needs a way to extract the features from their compressed representation. Gurnee et al. (2023) used sparse probing to find features spread across a few neurons and others concentrated in one, varying with layer and scale. The approach that came to dominate is dictionary learning, the subject of module 4.

:::pitfall Toy models are existence proofs
The toy model shows that superposition is the optimal solution in a setting built to elicit it. It does not prove that large language models use it in the same way, or that their features are as sparse or as cleanly arranged. The evidence for real models comes from the dictionaries of module 4, with their own uncertainties.
:::

## The lab

You will derive the toy model's gradients by hand, train it with Adam at different sparsities, and confirm that dense features yield two orthogonal directions while sparse features yield all five, arranged as a regular pentagon with negative biases.
`,
read:[
{min:120,t:"Elhage et al., Toy Models of Superposition (2022)",u:"https://transformer-circuits.pub/2022/toy_model/index.html",req:true},
{min:30,t:"Arora, Li, Liang, Ma and Risteski, Linear Algebraic Structure of Word Senses, with Applications to Polysemy (2018)",u:"https://arxiv.org/abs/1601.03764",req:true},
{min:40,t:"Gurnee et al., Finding Neurons in a Haystack: Case Studies with Sparse Probing (2023)",u:"https://arxiv.org/abs/2305.01610",req:false},
{min:30,t:"Goh et al., Multimodal Neurons in Artificial Neural Networks (2021)",u:"https://distill.pub/2021/multimodal-neurons/",req:false}],
ex:[
{t:"num",q:md`A toy model stores 5 features in 2 dimensions as a regular pentagon of unit vectors. What is the cosine between adjacent features? (4 decimal places)`,a:0.309017,tol:2e-4,why:md`$\cos72°\approx0.309$. Non-adjacent features have cosine $\cos144°\approx-0.809$; negative interference is cheap, because the ReLU filters it out.`},
{t:"num",q:md`Elhage et al. measure dimensions per feature as $m/\lVert W\rVert_F^2$. What is it for the unit-norm pentagon in 2 dimensions?`,a:0.4,tol:1e-9,why:md`$2/5$. Values below 1 mean more features than dimensions; the paper found that this quantity sticks at simple fractions such as 1/2 and 2/5, corresponding to geometric arrangements.`},
{t:"num",q:md`Two features are each active independently with probability 0.05. How often are both active at once?`,a:0.0025,tol:1e-9,why:md`$0.05^2$. Interference costs something only when features co-occur, which sparse features rarely do; that is the trade superposition exploits.`},
{t:"mc",q:md`Why does a purely linear model $\hat x = W^\top Wx$ not benefit from superposition, while the ReLU model does?`,o:["In the linear model any overlap between feature directions shows up as interference in every output, in proportion to the other features' variance, whereas a ReLU with a negative bias can zero out the small interference when only one feature is active","The linear model has fewer parameters","ReLU models are always more accurate","The linear model cannot represent any features"],a:0,why:md`The linear model's optimum is principal-component-like: keep the most important features in orthogonal directions and drop the rest.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A polysemantic neuron responds to several unrelated features","In high dimensions there are exponentially many nearly orthogonal directions","Elhage et al. found that superposition increases as features become sparser","The residual stream has a privileged basis","An elementwise nonlinearity gives its layer's neurons a privileged basis"],a:[0,1,2,4],why:md`The residual stream is only ever read and written by linear maps, so any rotation could be absorbed into the weights: its basis is not privileged. Neurons after a ReLU or GELU are.`},
{t:"proof",q:md`Let $x\in\mathbb R^n$ have uncorrelated, zero-mean features with variances $\sigma_i^2$, and let $W\in\mathbb R^{m\times n}$ have columns $W_i$. For the linear model $\hat x = W^\top Wx$ and importances $I_j$, prove that
$$\mathbb E\sum_jI_j(x_j - \hat x_j)^2 = \sum_jI_j\Big[(1 - \lVert W_j\rVert^2)^2\sigma_j^2 + \sum_{i\ne j}(W_j\cdot W_i)^2\sigma_i^2\Big].$$`,sol:md`The $j$th output is $\hat x_j = W_j^\top Wx = \sum_i(W_j\cdot W_i)x_i$, so
$$x_j - \hat x_j = (1 - \lVert W_j\rVert^2)x_j - \sum_{i\ne j}(W_j\cdot W_i)x_i.$$
This is a linear combination of uncorrelated zero-mean variables, so its second moment is the sum of the squared coefficients times the variances: $(1 - \lVert W_j\rVert^2)^2\sigma_j^2 + \sum_{i\ne j}(W_j\cdot W_i)^2\sigma_i^2$. Weight by $I_j$ and sum over $j$. ∎

The first term rewards representing feature $j$ with unit norm; the second charges for interference, in proportion to the other features' variance, whether or not they are sparse. A linear model therefore cannot use sparsity to tolerate overlap. With a ReLU and negative bias, interference that is negative or smaller than the bias is clipped to zero, and when features are rarely active together the remaining cost is small, which is why superposition appears only with sparsity and a nonlinearity.`}
],
lab:{title:"Lab: toy models of superposition",pkgs:["numpy"],
prompt:md`Reproduce the central result of Elhage et al. (2022) with numpy. Features are rows of a batch \`X\` ($B\times n$), the model has weights $W\in\mathbb R^{m\times n}$ and bias $b\in\mathbb R^n$, and $\hat X = \operatorname{ReLU}(XW^\top W + b)$.

1. \`sample_features(n, batch, sparsity, rng)\`: each entry is 0 with probability \`sparsity\`, otherwise uniform on $[0, 1]$; draw the uniforms first, then the mask, each with one \`rng.random\` call.
2. \`forward(W, b, X)\` and \`loss_and_grads(W, b, X, importance)\`: the loss $\frac1B\sum_{\text{batch}}\sum_iI_i(x_i - \hat x_i)^2$ and its gradients with respect to \`W\` (which appears twice) and \`b\`, derived by hand.
3. \`train_toy(n, m, sparsity, importance, steps, lr, rng, batch=1024)\`: initialise $W\sim\mathcal N(0, 1/m)$ with \`rng.normal\` and $b = 0$, then take \`steps\` Adam steps ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, bias-corrected) on fresh batches.
4. \`features_represented(W, thresh=0.5)\`: how many columns have norm above \`thresh\`; and \`interference(W)\`: for each feature $i$, $\sum_{j\ne i}(\hat W_i\cdot W_j)^2$ with $\hat W_i$ the unit vector along column $i$.`,
starter:md`import numpy as np

def sample_features(n, batch, sparsity, rng):
    pass

def forward(W, b, X):
    pass

def loss_and_grads(W, b, X, importance):
    pass

def train_toy(n, m, sparsity, importance, steps, lr, rng, batch=1024):
    pass

def features_represented(W, thresh=0.5):
    pass

def interference(W):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
X = sample_features(6, 20000, 0.8, rng)
assert X.shape == (20000, 6) and abs(np.mean(X == 0) - 0.8) < 0.01 and X.max() <= 1, "each feature is zero with probability S, else uniform on [0, 1]"
W = rng.normal(size=(2, 5)); b = rng.normal(size=5) * 0.1
Xs = sample_features(5, 9, 0.3, rng)
imp = 0.9 ** np.arange(5)
assert np.allclose(forward(W, b, Xs), np.maximum(Xs @ W.T @ W + b, 0))
l, gW, gb = loss_and_grads(W, b, Xs, imp)
assert np.isclose(l, np.sum(imp * (forward(W, b, Xs) - Xs) ** 2) / 9), "importance-weighted squared error, averaged over the batch"
e = 1e-6
for (i, j) in [(0, 0), (1, 3)]:
    W2 = W.copy(); W2[i, j] += e
    assert abs((loss_and_grads(W2, b, Xs, imp)[0] - l) / e - gW[i, j]) < 1e-4, "W gets gradient through both the encoder and the decoder"
b2 = b.copy(); b2[2] += e
assert abs((loss_and_grads(W, b2, Xs, imp)[0] - l) / e - gb[2]) < 1e-4
Wd, bd = train_toy(5, 2, 0.0, imp, 3000, 0.01, np.random.default_rng(0))
assert features_represented(Wd) == 2, "dense features: keep only as many as there are dimensions"
nd = np.linalg.norm(Wd, axis=0)
assert nd[0] > 0.9 and nd[1] > 0.9 and abs(Wd[:, 0] @ Wd[:, 1]) < 0.05, "the two most important features, orthogonal"
Ws, bs = train_toy(5, 2, 0.9, imp, 3000, 0.01, np.random.default_rng(0))
assert features_represented(Ws) == 5, "sparse features: all five squeezed into two dimensions"
ang = np.sort(np.arctan2(Ws[1], Ws[0]))
gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
assert np.allclose(gaps, 2 * np.pi / 5, atol=0.15), "a regular pentagon"
assert np.all(bs < 0), "negative biases filter out the small interference"
assert np.allclose(interference(np.eye(3)), 0) and np.isclose(interference(np.array([[1.0, 1.0]]))[0], 1.0)
assert interference(Ws).mean() > 1.0 > interference(Wd)[:2].mean()
print("all good")
`,
solution:md`import numpy as np


def sample_features(n, batch, sparsity, rng):
    x = rng.random((batch, n))
    return x * (rng.random((batch, n)) >= sparsity)


def forward(W, b, X):
    H = X @ W.T
    return np.maximum(H @ W + b, 0.0)


def loss_and_grads(W, b, X, importance):
    H = X @ W.T
    pre = H @ W + b
    Xh = np.maximum(pre, 0.0)
    B = len(X)
    R = Xh - X
    loss = np.sum(importance * R ** 2) / B
    G = 2 * importance * R / B * (pre > 0)
    gb = G.sum(0)
    gW = H.T @ G + (G @ W.T).T @ X
    return loss, gW, gb


def train_toy(n, m, sparsity, importance, steps, lr, rng, batch=1024):
    W = rng.normal(0, 1 / np.sqrt(m), (m, n))
    b = np.zeros(n)
    mW, vW, mb, vb = 0 * W, 0 * W, 0 * b, 0 * b
    for t in range(1, steps + 1):
        X = sample_features(n, batch, sparsity, rng)
        _, gW, gb = loss_and_grads(W, b, X, importance)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW ** 2
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb ** 2
        W -= lr * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def features_represented(W, thresh=0.5):
    return int(np.sum(np.linalg.norm(W, axis=0) > thresh))


def interference(W):
    norms = np.linalg.norm(W, axis=0)
    U = W / np.maximum(norms, 1e-12)
    G = U.T @ W
    np.fill_diagonal(G, 0.0)
    return np.sum(G ** 2, axis=1)
`}},
{id:"mi4",title:"Dictionary learning with sparse autoencoders",
brief:md`
## Unmixing the features

If a layer's activations are sparse combinations of many more feature directions than the layer has dimensions, then recovering those directions is a classic problem with a classic name: **dictionary learning**. Its most famous instance comes from neuroscience. Olshausen and Field (1996) asked what basis would represent natural image patches as sparsely as possible, learned one, and found localised, oriented, band-pass filters strikingly like the receptive fields of simple cells in the primary visual cortex. Sparse coding became a leading explanation of early visual processing.

Interpretability applies the same idea to network activations. A **sparse autoencoder** (SAE) encodes an activation $x\in\mathbb R^d$ into a code $z$ with many more entries than $d$, few of them nonzero, and decodes it back as a linear combination of learned dictionary directions:
$$z = \sigma\big((x - b_{\text{dec}})W_{\text{enc}} + b_{\text{enc}}\big),\qquad\hat x = zW_{\text{dec}} + b_{\text{dec}}.$$
It is trained to reconstruct $x$ while keeping $z$ sparse. If the superposition hypothesis is right and the training succeeds, each latent should correspond to one feature.

## From one layer to frontier models

Bricken et al.'s "Towards Monosemanticity" (2023) trained SAEs on the MLP activations of a one-layer transformer and found that most latents were far more interpretable than the neurons: features for DNA sequences, Arabic script, base64 strings and HTTP requests, each firing specifically and causally affecting the outputs that made sense. Larger dictionaries split features into finer ones (**feature splitting**), suggesting that the features a dictionary finds depend on its size. Cunningham et al. (2023) reported similar findings independently.

Templeton et al. (2024) scaled the method to Claude 3 Sonnet, a production model, with dictionaries of up to about 34 million latents on the middle layer's residual stream. They found features for highly abstract concepts that responded across languages and between text and images, and features related to safety, such as deception, sycophancy and dangerous code. Features could also be used as controls: clamping a feature representing the Golden Gate Bridge to a high value produced a model that brought the bridge into every answer and, asked what it was, claimed to be the bridge.

## Making SAEs work

The original SAEs used a ReLU encoder with an **L1 penalty** on $z$. The proof in this module shows the cost: L1 shrinks every active latent's value by a constant, so reconstructions are systematically too small. Gao et al. (2024) replaced the penalty with a **TopK** activation that keeps only the $k$ largest pre-activations, which sets the sparsity directly and removes shrinkage; they trained a 16-million-latent SAE on GPT-4 and found clean scaling laws for reconstruction against dictionary size and $k$. Rajamanoharan et al. (2024) proposed **JumpReLU**, a learned threshold per latent. Other practical details matter as much: normalising decoder directions, initialising the encoder as the decoder's transpose, and handling **dead latents**, which never activate and therefore never learn.

The lab gives you what real research never has: ground truth. You will plant 48 feature directions in a 16-dimensional space, generate sparse combinations, train a TopK SAE, and measure how closely its decoder directions match the planted ones.

:::check An SAE reconstructs a layer's activations with 95% of the variance explained. Why might the model still behave very differently when its activations are replaced by the reconstructions?
The remaining 5% may carry information that matters a great deal downstream, and small errors can compound through later layers. The standard check is to splice the reconstruction into the forward pass and measure how much the language-modelling loss rises.
:::

## Honest limitations

SAEs became the field's central tool, and with use came doubts. Reconstructions are imperfect, and the unexplained residual ("dark matter") can matter. Features can be absorbed into one another in ways that make a seemingly clean feature fail to fire where it should. Different random seeds and dictionary sizes find different features, raising the question of which, if any, are the model's own. And in 2025 Google DeepMind's interpretability team reported that SAE features underperformed simple linear probes on a practical task, detecting harmful intent in prompts, and shifted effort elsewhere.

The field's response has been to change what is decomposed. **Transcoders** learn a sparse replacement for an MLP layer, mapping its input to its output, and cross-layer variants can replace a whole model's MLPs. Anthropic's 2025 circuit-tracing work used such replacements to build **attribution graphs** showing how features in one layer drive features in the next on a particular prompt, which modules 5 and 6 return to.

:::pitfall Interpretations are hypotheses
A feature's label, "Golden Gate Bridge", "deception", is a human summary of its top activating examples. Check the label against examples across the whole activation range, not just the top, and test it causally. Many features turn out to mean something narrower or broader than their name.
:::

## The lab

You will implement TopK, derive the SAE's gradients by hand (the decoder bias appears twice), train with Adam and decoder normalisation, and show that the learned dictionary recovers the planted features while a random dictionary does not.
`,
read:[
{min:90,t:"Bricken et al., Towards Monosemanticity: Decomposing Language Models With Dictionary Learning (2023)",u:"https://transformer-circuits.pub/2023/monosemantic-features/index.html",req:true},
{min:60,t:"Templeton et al., Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet (2024)",u:"https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html",req:true},
{min:45,t:"Gao et al., Scaling and Evaluating Sparse Autoencoders (2024)",u:"https://arxiv.org/abs/2406.04093",req:true},
{min:30,t:"Cunningham et al., Sparse Autoencoders Find Highly Interpretable Features in Language Models (2023)",u:"https://arxiv.org/abs/2309.08600",req:false},
{min:30,t:"Rajamanoharan et al., Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders (2024)",u:"https://arxiv.org/abs/2407.14435",req:false},
{min:20,t:"Olshausen and Field, Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images (1996)",u:"https://doi.org/10.1038/381607a0",req:false}],
ex:[
{t:"num",q:md`An SAE with 24,576 latents is trained on a 768-dimensional residual stream. What is its expansion factor?`,a:32,tol:0,why:md`$24576/768$. Anthropic's largest SAE on Claude 3 Sonnet had about 34 million latents.`},
{t:"num",q:md`An SAE's reconstructions leave a residual sum of squares of 12 against a total variance (sum of squares about the mean) of 200. What fraction of variance does it explain?`,a:0.94,tol:1e-9,why:md`$1 - 12/200$. A more telling measure is how much the model's own loss rises when the reconstruction replaces the activation.`},
{t:"num",q:md`With an L1 penalty, a single latent with a unit-norm decoder direction minimises $(a - z)^2 + \lambda z$ over $z\ge0$. For a true activation $a = 1$ and $\lambda = 0.4$, what value does it take?`,a:0.8,tol:1e-9,why:md`$z = a - \lambda/2$. The L1 penalty systematically shrinks activations, one motivation for TopK and JumpReLU SAEs.`},
{t:"mc",q:md`What is a dead latent?`,o:["A latent that never activates on any input in a large sample, so its parameters receive no gradient and it wastes capacity","A latent that is active on every input","A latent with a negative decoder norm","A latent that explains the most variance"],a:0,why:md`Gao et al. reduced dead latents with initialisation of the encoder as the decoder's transpose and an auxiliary loss on the dead latents; TopK keeps sparsity fixed, which also helps.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["An SAE is trained to reconstruct activations from a sparse, overcomplete code","A TopK SAE controls sparsity directly by keeping the k largest pre-activations","Templeton et al. found features for abstract concepts that responded across languages and modalities","Clamping an SAE feature to a high value can change the model's behaviour in the corresponding way","An SAE with zero reconstruction error necessarily recovers the model's true features"],a:[0,1,2,3],why:md`Many dictionaries can reconstruct the same data; sparsity is a prior that favours some, and whether those are the model's "true" features is an empirical question that the lab can answer only because it knows the ground truth.`},
{t:"proof",q:md`For $a\in\mathbb R$ and $\lambda > 0$, prove that the minimiser of $f(z) = (a - z)^2 + \lambda z$ over $z\ge0$ is $z^* = \max(a - \lambda/2, 0)$, and explain why this biases L1-trained sparse autoencoders.`,sol:md`$f$ is a convex quadratic with unconstrained minimiser where $f'(z) = -2(a - z) + \lambda = 0$, that is $z = a - \lambda/2$. If $a - \lambda/2\ge0$ this point is feasible and is the minimiser. Otherwise $f'(z) = 2z - 2a + \lambda > 0$ for all $z\ge0$, so $f$ is increasing on $[0, \infty)$ and the minimiser is $z = 0$. Hence $z^* = \max(a - \lambda/2, 0)$, the **soft-thresholding** operator. ∎

So an L1-trained code reports every active feature smaller than it is by $\lambda/2$, and suppresses features weaker than $\lambda/2$ entirely. The decoder can partly compensate by growing, which is why decoder norms are constrained. TopK SAEs pick which latents are active by rank and then use their pre-activations without shrinkage; JumpReLU SAEs learn a threshold per latent. Both reduce the bias at a given sparsity.`}
],
lab:{title:"Lab: a TopK sparse autoencoder that recovers planted features",pkgs:["numpy"],
prompt:md`Plant 48 ground-truth feature directions in a 16-dimensional space, generate sparse combinations of them, and train an SAE that finds them again.

1. \`make_data(D, n, p, rng)\`: each row of \`D\` is a feature; each is active with probability \`p\` with a coefficient uniform on $[0.5, 1.5]$. Return \`coef @ D\`.
2. \`topk_relu(pre, k)\`: keep the \`k\` largest entries of each row (use \`np.argpartition\`), zero the rest, and apply ReLU.
3. \`init_sae(d, n_latents, rng)\`: decoder rows are random unit vectors, the encoder is the decoder's transpose, biases are zero. Return a dict with \`W_enc\`, \`b_enc\`, \`W_dec\`, \`b_dec\`.
4. \`sae_forward(P, X, k)\`: $z = \operatorname{TopK}((x - b_{\text{dec}})W_{\text{enc}} + b_{\text{enc}})$, $\hat x = zW_{\text{dec}} + b_{\text{dec}}$; return \`(Z, Xhat)\`. And \`sae_loss_grads(P, X, k)\`: mean over the batch of $\lVert\hat x - x\rVert^2$ and its gradients (treat the TopK mask as fixed; note that $b_{\text{dec}}$ appears twice).
5. \`train_sae(X, n_latents, k, steps, lr, rng, batch=256)\`: initialise, set $b_{\text{dec}}$ to the data mean, then Adam on random minibatches, renormalising decoder rows to unit norm after every step.
6. \`fraction_variance_unexplained\`, \`dead_fraction\` (latents never active on the given data) and \`mean_max_cosine(D_true, W_dec)\`: for each true feature, its best cosine with any decoder row, averaged.`,
starter:md`import numpy as np

def make_data(D, n, p, rng):
    pass

def topk_relu(pre, k):
    pass

def init_sae(d, n_latents, rng):
    pass

def sae_forward(P, X, k):
    pass

def sae_loss_grads(P, X, k):
    pass

def train_sae(X, n_latents, k, steps, lr, rng, batch=256):
    pass

def fraction_variance_unexplained(P, X, k):
    pass

def dead_fraction(P, X, k):
    pass

def mean_max_cosine(D_true, W_dec):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
F, d = 48, 16
D = rng.normal(size=(F, d)); D /= np.linalg.norm(D, axis=1, keepdims=True)
X = make_data(D, 20000, 0.04, rng)
assert X.shape == (20000, d)
pre = np.array([[3.0, -1.0, 2.0, 0.5], [-1.0, -2.0, 0.3, -0.1]])
z = topk_relu(pre, 2)
assert np.allclose(z, [[3.0, 0, 2.0, 0], [0, 0, 0.3, 0]]), "keep the k largest, then apply ReLU"
P = init_sae(d, 20, rng)
assert np.allclose(np.linalg.norm(P["W_dec"], axis=1), 1) and P["W_enc"].shape == (d, 20)
P["b_dec"] = rng.normal(size=d) * 0.1; P["b_enc"] = rng.normal(size=20) * 0.1
Xs = X[:5]
Z, Xh = sae_forward(P, Xs, 3)
assert np.all((Z > 0).sum(1) <= 3) and np.allclose(Xh, Z @ P["W_dec"] + P["b_dec"])
l, g = sae_loss_grads(P, Xs, 3)
assert np.isclose(l, np.sum((Xh - Xs) ** 2) / 5)
e = 1e-6
for key, ix in [("W_enc", (2, 3)), ("b_enc", (4,)), ("W_dec", (1, 2)), ("b_dec", (5,))]:
    Q = {k2: v.copy() for k2, v in P.items()}; Q[key][ix] += e
    num = (sae_loss_grads(Q, Xs, 3)[0] - l) / e
    assert abs(num - g[key][ix]) < 1e-4 * max(1, abs(num)), key + ": the decoder bias is subtracted at the input too"
S = train_sae(X, 96, 4, 3000, 3e-3, np.random.default_rng(1))
assert np.allclose(np.linalg.norm(S["W_dec"], axis=1), 1), "renormalise decoder rows after every step"
fvu = fraction_variance_unexplained(S, X[:4000], 4)
mmc = mean_max_cosine(D, S["W_dec"])
R = np.random.default_rng(2).normal(size=(96, d))
assert fvu < 0.15, fvu
assert mmc > 0.95 and mean_max_cosine(D, R) < 0.8, "the learned dictionary recovers the true features; a random one does not"
assert dead_fraction(S, X[:4000], 4) < 0.2
print("all good")
`,
solution:md`import numpy as np


def make_data(D, n, p, rng):
    F = D.shape[0]
    active = rng.random((n, F)) < p
    coef = active * rng.uniform(0.5, 1.5, (n, F))
    return coef @ D


def topk_relu(pre, k):
    z = np.maximum(pre, 0.0)
    if k >= z.shape[1]:
        return z
    idx = np.argpartition(-z, k - 1, axis=1)[:, :k]
    out = np.zeros_like(z)
    np.put_along_axis(out, idx, np.take_along_axis(z, idx, 1), 1)
    return out


def init_sae(d, n_latents, rng):
    W_dec = rng.normal(size=(n_latents, d))
    W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True)
    return {"W_enc": W_dec.T.copy(), "b_enc": np.zeros(n_latents), "W_dec": W_dec, "b_dec": np.zeros(d)}


def sae_forward(P, X, k):
    pre = (X - P["b_dec"]) @ P["W_enc"] + P["b_enc"]
    Z = topk_relu(pre, k)
    return Z, Z @ P["W_dec"] + P["b_dec"]


def sae_loss_grads(P, X, k):
    Z, Xh = sae_forward(P, X, k)
    B = len(X)
    R = Xh - X
    loss = np.sum(R ** 2) / B
    dXh = 2 * R / B
    g = {"W_dec": Z.T @ dXh, "b_dec": dXh.sum(0)}
    dZ = dXh @ P["W_dec"].T * (Z > 0)
    g["W_enc"] = (X - P["b_dec"]).T @ dZ
    g["b_enc"] = dZ.sum(0)
    g["b_dec"] = g["b_dec"] - (dZ @ P["W_enc"].T).sum(0)
    return loss, g


def train_sae(X, n_latents, k, steps, lr, rng, batch=256):
    P = init_sae(X.shape[1], n_latents, rng)
    P["b_dec"] = X.mean(0)
    M = {key: 0 * v for key, v in P.items()}
    V = {key: 0 * v for key, v in P.items()}
    for t in range(1, steps + 1):
        idx = rng.integers(0, len(X), batch)
        _, g = sae_loss_grads(P, X[idx], k)
        for key in P:
            M[key] = 0.9 * M[key] + 0.1 * g[key]
            V[key] = 0.999 * V[key] + 0.001 * g[key] ** 2
            P[key] = P[key] - lr * (M[key] / (1 - 0.9 ** t)) / (np.sqrt(V[key] / (1 - 0.999 ** t)) + 1e-8)
        P["W_dec"] /= np.linalg.norm(P["W_dec"], axis=1, keepdims=True)
    return P


def fraction_variance_unexplained(P, X, k):
    _, Xh = sae_forward(P, X, k)
    return np.sum((X - Xh) ** 2) / np.sum((X - X.mean(0)) ** 2)


def dead_fraction(P, X, k):
    Z, _ = sae_forward(P, X, k)
    return float(np.mean(Z.max(0) == 0))


def mean_max_cosine(D_true, W_dec):
    A = D_true / np.linalg.norm(D_true, axis=1, keepdims=True)
    B = W_dec / np.linalg.norm(W_dec, axis=1, keepdims=True)
    return float(np.mean(np.max(A @ B.T, axis=1)))
`}},
{id:"mi5",title:"Causal interventions: patching, ablation and circuits",
brief:md`
## From correlation to cause

Observation (attention patterns, logit lens, probes, feature activations) shows what is represented. It cannot show what is used. Judea Pearl's distinction between seeing and doing, $P(y\mid x)$ versus $P(y\mid\operatorname{do}(x))$, is the formal version: to learn the causal role of a component, you must set its value and watch what changes. Neural networks are unusually friendly to this, because every intervention is cheap, exact and repeatable.

## Activation patching

The workhorse is **activation patching**, also called causal tracing or interchange intervention. Choose a **clean** input on which the model shows the behaviour and a **corrupted** input that differs minimally and changes the answer: "When Mary and John went to the store, John gave a drink to" (answer: Mary) against the same sentence with the names swapped. Choose a **metric**, typically the logit difference between the correct and incorrect answers. Then run the corrupted input, replace one component's activation with its value from the clean run, and measure how much of the clean behaviour returns. A component that restores most of it carries the information that matters.

Patching has two directions, and they answer different questions. **Denoising** (clean into corrupted) asks whether a component is *sufficient* to restore the behaviour. **Noising** (corrupted into clean) asks whether it is *necessary*. They can disagree sharply. If two components each compute the same thing redundantly, an OR gate, each is sufficient but neither is necessary, and knocking out either alone shows nothing. Geneticists know this as **genetic redundancy**: knocking out one of two paralogous genes often has no visible effect. The lab builds exactly such a network and confirms the asymmetry. Heimersheim and Nanda (2024) give practical guidance on these choices.

## Case studies

Meng et al.'s ROME (2022) used causal tracing on factual recall: corrupt the subject tokens of "The Space Needle is in downtown" with noise, then restore single hidden states. Restoring states at the last subject token in the middle layers, particularly MLP outputs, recovered the answer, suggesting that facts about a subject are retrieved there. They then edited one such MLP with a rank-one update and changed the "fact" (moving the Space Needle to Paris) in a way that generalised to paraphrases. Later work found the localisation less clean than it first appeared: editing success did not depend strongly on where causal tracing localised the fact.

Wang et al. (2022) mapped the circuit GPT-2 small uses for **indirect object identification**, the Mary-and-John task above. Using **path patching**, which patches the effect of one component on another along a specific path, they identified 26 heads in seven functional classes: heads that detect the duplicated name, heads that inhibit attention to it, **name-mover** heads that copy the remaining name to the output, and, unexpectedly, **backup** name movers that took over when the main ones were ablated, and negative name movers that lowered confidence. Models repair themselves when components are removed; McGrath et al. (2023) called this the hydra effect. It is one reason why single-component ablations underestimate importance.

## Scaling up the search

Patching every component at every position takes one forward pass each: thousands for a small model on one prompt. **Attribution patching** (Nanda, 2023) replaces this with a first-order Taylor approximation: the effect of patching is approximately the activation difference dotted with the gradient of the metric, which one backward pass gives for every component at once. The proof in this module bounds its error by the curvature of the metric, so it is exact where the metric is linear in the component and can fail across saturating nonlinearities. **ACDC** (Conmy et al., 2023) automated circuit discovery by pruning edges whose patching effect falls below a threshold; Syed et al. (2023) showed attribution patching over edges finds similar circuits far faster.

The newest methods combine interventions with the dictionaries of module 4. Anthropic's **attribution graphs** (Ameisen et al., 2025) replace a model's MLPs with a cross-layer transcoder, then trace, for a single prompt, which interpretable features drive which others through to the output. The replacement is imperfect, and the graphs come with an error term, but they turn circuit analysis from a months-long project into something closer to a routine inspection.

:::check Patching a head restores 120% of the clean logit difference. What could that mean?
The clean run includes components that *reduce* the logit difference, such as negative name movers, which are absent in the patched run. Restoring only the positive contributors can overshoot. Normalised effects above 1 or below 0 are signs of interacting components, not errors.
:::

:::pitfall Circuits are claims about a distribution
A circuit found on 100 IOI prompts of one template may not be the mechanism on other templates, or on natural text where the task arises implicitly. Test faithfulness by ablating everything outside the proposed circuit and measuring how much behaviour remains, on held-out prompts. Causal scrubbing (Chan et al., 2022) formalises this as a hypothesis test.
:::

## The lab

You will build a small network with a patching hook, implement denoising and noising, derive the metric's gradients for attribution patching and confirm it is exact on the linear layer and approximate through the nonlinear one, and exhibit redundancy that single-unit noising cannot see.
`,
read:[
{min:45,t:"Meng, Bau, Andonian and Belinkov, Locating and Editing Factual Associations in GPT (2022)",u:"https://arxiv.org/abs/2202.05262",req:true},
{min:60,t:"Wang et al., Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small (2022)",u:"https://arxiv.org/abs/2211.00593",req:true},
{min:40,t:"Heimersheim and Nanda, How to use and interpret activation patching (2024)",u:"https://arxiv.org/abs/2404.15255",req:true},
{min:40,t:"Conmy et al., Towards Automated Circuit Discovery for Mechanistic Interpretability (2023)",u:"https://arxiv.org/abs/2304.14997",req:false},
{min:30,t:"Syed, Rager and Conmy, Attribution Patching Outperforms Automated Circuit Discovery (2023)",u:"https://arxiv.org/abs/2310.10348",req:false},
{min:90,t:"Ameisen et al., Circuit Tracing: Revealing Computational Graphs in Language Models (2025)",u:"https://transformer-circuits.pub/2025/attribution-graphs/methods.html",req:false}],
ex:[
{t:"num",q:md`The logit difference is 3.2 on the clean prompt and −0.8 on the corrupted one. Patching one head's clean output into the corrupted run gives 1.6. What fraction of the effect does the head restore?`,a:0.6,tol:1e-9,why:md`$(1.6 - (-0.8))/(3.2 - (-0.8)) = 2.4/4$.`},
{t:"num",q:md`Attribution patching estimates a unit's effect as $\Delta a\cdot\nabla_am$. With activation difference $(0.5, -1, 2)$ and gradient $(1, 0.4, 0.3)$ at the corrupted run, what is the estimate?`,a:0.7,tol:1e-9,why:md`$0.5 - 0.4 + 0.6$. One backward pass gives the gradient for every unit at once.`},
{t:"num",q:md`How many patched forward passes does activation patching need to test every head at every position in a 12-layer, 12-head model on a 20-token prompt?`,a:2880,tol:0,why:md`$12\times12\times20$, plus the clean and corrupted runs. Attribution patching approximates all of them with two forward passes and one backward pass.`},
{t:"mc",q:md`Why do careful studies prefer a counterfactual corrupted prompt (for example, swapping the names) over adding Gaussian noise to the embeddings?`,o:["Noise can push activations off the distribution the model was trained on, so effects may reflect broken computation rather than the mechanism; a minimal counterfactual changes only the information of interest","Noise is too expensive to compute","Counterfactual prompts make every component important","Gaussian noise cannot change the output"],a:0,why:md`Heimersheim and Nanda discuss this and other choices, such as the metric and the direction of patching, that change what a patching experiment measures.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Denoising (patching clean into corrupted) tests whether a component is sufficient to restore behaviour","Noising (patching corrupted into clean) tests whether a component is necessary","Redundant backup components can make a necessary-looking function invisible to single-component ablation","Wang et al.'s IOI circuit in GPT-2 small included name-mover and backup name-mover heads","Attribution patching is exact for components followed by nonlinearities"],a:[0,1,2,3],why:md`Attribution patching is a first-order approximation: exact only where the metric is affine in the component.`},
{t:"proof",q:md`Let the metric $m$ be a twice continuously differentiable function of a component's activation $a$, with $\lVert\nabla^2m\rVert\le H$ on the segment between $a_{\text{corr}}$ and $a_{\text{clean}}$. Prove that the error of attribution patching, $|m(a_{\text{clean}}) - m(a_{\text{corr}}) - \nabla m(a_{\text{corr}})\cdot\Delta|$ with $\Delta = a_{\text{clean}} - a_{\text{corr}}$, is at most $\tfrac12H\lVert\Delta\rVert^2$, and that it is zero when $m$ is affine in $a$.`,sol:md`Let $g(t) = m(a_{\text{corr}} + t\Delta)$ for $t\in[0, 1]$. Then $g'(t) = \nabla m\cdot\Delta$ and $g''(t) = \Delta^\top\nabla^2m\,\Delta$, so $|g''(t)|\le H\lVert\Delta\rVert^2$. Taylor's theorem with the Lagrange remainder gives $g(1) = g(0) + g'(0) + \tfrac12g''(\xi)$ for some $\xi\in(0, 1)$. Hence the error $|g(1) - g(0) - g'(0)| = \tfrac12|g''(\xi)|\le\tfrac12H\lVert\Delta\rVert^2$. If $m$ is affine, $\nabla^2m = 0$ and the error vanishes. ∎

So attribution patching is reliable when the clean and corrupted activations are close or the downstream computation is nearly linear, and it can fail badly across saturating nonlinearities such as attention softmaxes and layer norms. The lab measures both regimes.`}
],
lab:{title:"Lab: activation patching, attribution patching and redundancy",pkgs:["numpy"],
prompt:md`A small network stands in for a model: $a_1 = \operatorname{ReLU}(W_1x)$, $a_2 = \tanh(W_2a_1)$, metric $m = u\cdot a_2$.

1. \`run(params, x, patch=None)\`: return \`(metric, {"a1": a1, "a2": a2})\`. \`patch\` maps \`(layer, unit)\` to a value that replaces that activation right after it is computed, before later layers use it.
2. \`patch_set(params, x_clean, x_corr, units, mode="denoise")\`: in \`"denoise"\` mode, run the corrupted input with the listed units set to their clean values and return $(m - m_{\text{corr}})/(m_{\text{clean}} - m_{\text{corr}})$; in \`"noise"\` mode, run the clean input with the units set to their corrupted values and return $(m_{\text{clean}} - m)/(m_{\text{clean}} - m_{\text{corr}})$.
3. \`activation_patching(params, x_clean, x_corr, layer, mode="denoise")\`: \`patch_set\` for each unit of the layer separately.
4. \`grad_metric(params, x)\`: $\partial m/\partial a_1$ and $\partial m/\partial a_2$ by hand; and \`attribution_patching(params, x_clean, x_corr, layer)\`: $(a_{\text{clean}} - a_{\text{corr}})\odot\nabla m(a_{\text{corr}})$, normalised like the denoising effect.`,
starter:md`import numpy as np

def run(params, x, patch=None):
    pass

def activation_patching(params, x_clean, x_corr, layer, mode="denoise"):
    pass

def grad_metric(params, x):
    pass

def attribution_patching(params, x_clean, x_corr, layer):
    pass

def patch_set(params, x_clean, x_corr, units, mode="denoise"):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
P = {"W1": rng.normal(size=(12, 6)) / np.sqrt(6), "W2": rng.normal(size=(8, 12)) / np.sqrt(12), "u": rng.normal(size=8)}
xc, xr = rng.normal(size=6), rng.normal(size=6)
m, c = run(P, xc)
assert np.isclose(m, P["u"] @ np.tanh(P["W2"] @ np.maximum(P["W1"] @ xc, 0)))
m2, c2 = run(P, xc, {("a1", 3): 5.0})
assert c2["a1"][3] == 5.0 and not np.isclose(m2, m), "a patched activation propagates downstream"
ap2 = activation_patching(P, xc, xr, "a2")
assert np.isclose(patch_set(P, xc, xr, [("a2", i) for i in range(8)]), 1.0), "patching a whole layer restores the clean metric"
assert np.isclose(ap2.sum(), 1.0), "the metric is linear in a2, so single-unit effects add up"
assert np.allclose(attribution_patching(P, xc, xr, "a2"), ap2), "where the metric is linear, attribution patching is exact"
g = grad_metric(P, xr)
e = 1e-6
m0 = run(P, xr)[0]
for i in (0, 5):
    a1 = run(P, xr)[1]["a1"].copy()
    num = (run(P, xr, {("a1", i): a1[i] + e})[0] - m0) / e
    assert abs(num - g["a1"][i]) < 1e-4, "backpropagate through tanh by hand"
ap1, at1 = activation_patching(P, xc, xr, "a1"), attribution_patching(P, xc, xr, "a1")
assert np.corrcoef(ap1, at1)[0, 1] > 0.9 and not np.allclose(ap1, at1, atol=0.05), "through a nonlinearity it is only a first-order approximation"
xn = xc + 0.05 * rng.normal(size=6)
assert np.corrcoef(activation_patching(P, xc, xn, "a1"), attribution_patching(P, xc, xn, "a1"))[0, 1] > 0.999, "and a very good one for small differences"
OR = {"W1": np.eye(2), "W2": np.array([[10.0, 10.0]]), "u": np.array([1.0])}
clean, corr = np.array([1.0, 1.0]), np.array([0.0, 0.0])
den = activation_patching(OR, clean, corr, "a1", "denoise")
noi = activation_patching(OR, clean, corr, "a1", "noise")
assert np.all(den > 0.99), "either unit alone is sufficient"
assert np.all(noi < 0.01), "neither unit alone is necessary"
assert patch_set(OR, clean, corr, [("a1", 0), ("a1", 1)], "noise") > 0.99, "only removing both breaks it: redundancy hides from single-unit ablation"
print("all good")
`,
solution:md`import numpy as np


def run(params, x, patch=None):
    W1, W2, u = params["W1"], params["W2"], params["u"]
    patch = patch or {}
    a1 = np.maximum(W1 @ x, 0.0)
    for (layer, i), v in patch.items():
        if layer == "a1":
            a1[i] = v
    a2 = np.tanh(W2 @ a1)
    for (layer, i), v in patch.items():
        if layer == "a2":
            a2[i] = v
    return float(u @ a2), {"a1": a1, "a2": a2}


def activation_patching(params, x_clean, x_corr, layer, mode="denoise"):
    n = len(run(params, x_clean)[1][layer])
    return np.array([patch_set(params, x_clean, x_corr, [(layer, i)], mode) for i in range(n)])


def grad_metric(params, x):
    _, c = run(params, x)
    g2 = params["u"].copy()
    gpre2 = g2 * (1 - c["a2"] ** 2)
    g1 = params["W2"].T @ gpre2
    return {"a1": g1, "a2": g2}


def attribution_patching(params, x_clean, x_corr, layer):
    m_clean, c_clean = run(params, x_clean)
    m_corr, c_corr = run(params, x_corr)
    g = grad_metric(params, x_corr)[layer]
    return (c_clean[layer] - c_corr[layer]) * g / (m_clean - m_corr)


def patch_set(params, x_clean, x_corr, units, mode="denoise"):
    m_clean, c_clean = run(params, x_clean)
    m_corr, c_corr = run(params, x_corr)
    if mode == "denoise":
        m, _ = run(params, x_corr, {u: c_clean[u[0]][u[1]] for u in units})
        return (m - m_corr) / (m_clean - m_corr)
    m, _ = run(params, x_clean, {u: c_corr[u[0]][u[1]] for u in units})
    return (m_clean - m) / (m_clean - m_corr)
`}},
{id:"mi6",title:"Induction heads, grokking and what training builds",
brief:md`
## Algorithms we fully understand

Most of interpretability is partial: a feature here, a fragment of a circuit there. This module covers two cases where researchers worked out, end to end, the algorithm that training produced, and what they learned about how training produces it. Both are now standard reference points, and both carry lessons about phase changes in learning.

## Induction heads

How does a language model use its context? The simplest useful trick is **induction**: if the current token is A, and earlier in the context A was followed by B, predict B. It is how a model completes a name it has seen once, continues a repeated sequence, or copies a variable name. Elhage et al. (2021) found the mechanism in two-layer attention-only models. It takes two heads in different layers. A **previous-token head** in the first layer writes, at each position, information about the token before it. An **induction head** in the second layer then uses **K-composition**: its keys read the previous-token information, so a query for "A" matches positions whose *preceding* token was A, that is, the positions right after earlier occurrences of A. Its OV circuit copies the token found there.

Olsson et al. (2022) argued that induction heads are the main source of **in-context learning** in small models, and perhaps in large ones. Their central evidence was a **phase change**: early in training, over a narrow window of steps, induction heads form, in-context learning improves sharply (measured as the loss on the 500th token of a context minus that on the 50th), and the training loss curve shows a visible bump. Architectural changes that made induction heads easier to form moved the phase change earlier, and the improvement moved with it. For small attention-only models the causal case was strong; for large models the evidence was correlational, a limitation the paper stated plainly. The lab implements the induction score used to find such heads: present a random sequence twice and measure attention to the token after the current token's previous occurrence.

## Grokking

Power et al. (2022) trained small transformers on algorithmic tasks such as modular addition and observed something strange. Training accuracy reached 100% quickly, while test accuracy stayed near chance; then, thousands of steps later, test accuracy rose suddenly to 100%. They called it **grokking**. Weight decay mattered: without it, the jump came much later or not at all.

Nanda et al. (2023) reverse-engineered a one-layer transformer trained to compute $(a + b)\bmod113$ from 30% of all pairs. The algorithm was unexpected and elegant. The network embeds each number $a$ as $\cos(w_ka)$ and $\sin(w_ka)$ for a handful of key frequencies $w_k = 2\pi k/113$ (it used five). Attention and the MLP combine the two inputs using the angle-addition identities to compute $\cos(w_k(a + b))$ and $\sin(w_k(a + b))$. The unembedding then computes, for each candidate answer $c$,
$$\cos(w_k(a + b - c)) = \cos(w_k(a + b))\cos(w_kc) + \sin(w_k(a + b))\sin(w_kc),$$
which is maximal exactly when $c\equiv a + b$, as the proof in this module shows. Numbers are treated as positions on a set of clocks, and addition as rotation.

Knowing the algorithm let them define **progress measures**: quantities, computed from the weights, that track the circuit's formation. These revealed that grokking is not sudden at all. Training passes through three phases: **memorisation** of the training set; **circuit formation**, in which the Fourier algorithm grows gradually while test accuracy stays flat because memorisation still dominates the output; and **cleanup**, in which weight decay removes the memorisation components, and the generaliser, already present, finally determines test performance. The apparent discontinuity was a smooth process seen through a threshold.

Physics has a vocabulary for such behaviour, phase transitions, in which smooth changes in an underlying quantity produce abrupt changes in an observable. A line of work called developmental interpretability borrows tools from singular learning theory to detect such transitions during the training of larger models.

:::check Why did the grokked network learn a Fourier algorithm rather than a lookup table?
Both fit the training data, but the lookup table cannot generalise and needs large weights for each memorised pair, which weight decay penalises. The Fourier circuit is compact, uses few parameters effectively, and is favoured once the regularisation has time to act.
:::

## The frontier

What does this look like in large models? Anthropic's "Biology of a Large Language Model" (Lindsey et al., 2025) applied attribution graphs (module 5) to Claude 3.5 Haiku and reported mechanisms such as two-step reasoning ("the capital of the state containing Dallas" passing through an internal representation of Texas), **planning** in poetry, where candidate rhyme words were selected before the line leading to them was written, parallel pathways for arithmetic, and cases where a model's written chain of thought did not reflect the computation that produced its answer. These are partial, prompt-specific explanations with acknowledged gaps, and Sharkey et al.'s survey of open problems (2025) is clear that full understanding of frontier models remains distant. But the trajectory, from toy models to production systems in a few years, is why the field matters for the safety questions of DE 506.

:::pitfall Elegant algorithms are found where they are looked for
Clean results come from small models on tasks with known structure. Real models are messier: many partial mechanisms, overlapping heuristics, and behaviour spread across components. A satisfying story about one prompt is a hypothesis about the model, not a description of it.
:::

## The lab

You will compute induction targets and scores on repeated random sequences, implement the clock algorithm for modular addition from the trigonometric identities, and recover the key frequencies from an embedding matrix hidden by a random rotation.
`,
read:[
{min:90,t:"Olsson et al., In-context Learning and Induction Heads (2022)",u:"https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html",req:true},
{min:45,t:"Nanda, Chan, Lieberum, Smith and Steinhardt, Progress Measures for Grokking via Mechanistic Interpretability (2023)",u:"https://arxiv.org/abs/2301.05217",req:true},
{min:20,t:"Power et al., Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets (2022)",u:"https://arxiv.org/abs/2201.02177",req:true},
{min:90,t:"Lindsey et al., On the Biology of a Large Language Model (2025)",u:"https://transformer-circuits.pub/2025/attribution-graphs/biology.html",req:false},
{min:60,t:"Sharkey et al., Open Problems in Mechanistic Interpretability (2025)",u:"https://arxiv.org/abs/2501.16496",req:false}],
ex:[
{t:"num",q:md`A sequence of 50 random distinct tokens is repeated once, giving 100 tokens. At how many positions does an induction head have a target (an earlier position just after a previous occurrence of the current token)?`,a:50,tol:0,why:md`Every position in the second half, including its first token, whose earlier occurrence at position 0 is followed by position 1.`},
{t:"num",q:md`Nanda et al. trained on 30% of all pairs $(a, b)$ with $p = 113$. About how many training examples is that? (nearest whole number)`,a:3831,tol:1,why:md`$0.3\times113^2 = 3830.7$. The remaining 70% are the test set on which the delayed generalisation appears.`},
{t:"num",q:md`With $p = 113$ and frequency $k = 14$, compute $\cos(w_ka)\cos(w_kb) - \sin(w_ka)\sin(w_kb)$ for $a = 3$, $b = 4$, where $w_k = 2\pi k/p$. (4 decimal places)`,a:0.671881,tol:2e-4,why:md`By the angle-addition identity this is $\cos(w_k\cdot7) = \cos(2\pi\cdot98/113)\approx0.672$. The network computes $\cos(w(a + b))$ from separate representations of $a$ and $b$ exactly this way.`},
{t:"mc",q:md`What evidence did Olsson et al. give that induction heads drive in-context learning in small models?`,o:["Induction heads form in a sudden phase change early in training, which coincides with a sharp improvement in in-context learning and a visible bump in the loss curve, and architectural changes that shift when they form shift the improvement too","Induction heads were found only in models over 100 billion parameters","Removing all MLP layers increased in-context learning","Induction heads appear only after fine-tuning"],a:0,why:md`For small attention-only models the causal evidence was strong; for large models the paper's evidence was correlational, and it said so.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["An induction head relies on a previous-token head in an earlier layer, through K-composition","Grokking is a delayed jump in test accuracy long after training accuracy reaches 100%","Nanda et al. found that the grokked network computes modular addition with a few Fourier frequencies and trigonometric identities","Weight decay played an important role in the grokking experiments","Mechanistic interpretability has fully reverse-engineered frontier language models"],a:[0,1,2,3],why:md`Sharkey et al. survey the open problems; full understanding of frontier models remains far off.`},
{t:"proof",q:md`Let $p$ be prime and $K$ a nonempty set of integers in $\{1, \ldots, p - 1\}$, with $w_k = 2\pi k/p$. Prove that $L(c) = \sum_{k\in K}\cos(w_k(a + b - c))$ over $c\in\{0, \ldots, p - 1\}$ is maximised uniquely at $c\equiv a + b\pmod p$.`,sol:md`Each term is at most 1, so $L(c)\le|K|$, with equality if and only if every term equals 1, that is $w_k(a + b - c)\in2\pi\mathbb Z$ for all $k\in K$. For a single $k$ this means $p$ divides $k(a + b - c)$. Since $p$ is prime and $0 < k < p$, $p$ does not divide $k$, so $p$ must divide $a + b - c$. Hence $L(c) = |K|$ exactly when $c\equiv a + b$, and since $c$ ranges over one residue system this $c$ is unique; at every other $c$ some term is below 1, so $L(c) < |K|$. ∎

The network needs several frequencies only for robustness: with one frequency the margin between the right answer and its neighbours is small, and summing a few makes the correct logit stand out. Nanda et al. found five key frequencies in their model.`}
],
lab:{title:"Lab: induction scores and the modular-addition algorithm",pkgs:["numpy"],
prompt:md`1. \`induction_targets(tokens)\`: a boolean $T\times T$ matrix with $[q, p]$ true when $1\le p\le q$ and \`tokens[p - 1] == tokens[q]\`.
2. \`induction_score(pattern, tokens)\`: the attention mass on induction targets, averaged over the query positions that have at least one; and \`ideal_induction_pattern(tokens)\`: uniform over the targets, or all attention on position 0 where there are none.
3. \`icl_score(loss_by_position, early=50, late=500)\`: Olsson et al.'s in-context-learning score, the loss at token \`late\` minus the loss at token \`early\` (1-indexed).
4. \`fourier_embed(p, freqs)\`: row $a$ is $[\cos(w_ka)]_k$ followed by $[\sin(w_ka)]_k$; and \`clock_logits(a, b, p, freqs)\`: using only products of the embeddings of \`a\` and \`b\` (angle-addition identities), compute $\cos(w(a + b))$ and $\sin(w(a + b))$, then return the logits $\sum_k\cos(w_k(a + b - c))$ for every $c$.
5. \`key_frequencies(E, top)\`: take the real FFT of an embedding matrix along the token axis, sum the power over embedding dimensions, ignore frequency 0, and return the \`top\` strongest frequencies in increasing order.`,
starter:md`import numpy as np

def induction_targets(tokens):
    pass

def induction_score(pattern, tokens):
    pass

def ideal_induction_pattern(tokens):
    pass

def icl_score(loss_by_position, early=50, late=500):
    pass

def fourier_embed(p, freqs):
    pass

def clock_logits(a, b, p, freqs):
    pass

def key_frequencies(E, top):
    pass
`,
tests:md`import numpy as np
rng = np.random.default_rng(0)
seq = rng.integers(0, 50, 20)
while len(set(seq)) < 20:
    seq = rng.integers(0, 50, 20)
toks = np.concatenate([seq, seq])
M = induction_targets(toks)
assert M[25, 6] and M[25].sum() == 1, "at position 25 (token seq[5]) attend to the token after its previous occurrence"
assert not M[:20].any(), "no repeats in the first half"
ideal = ideal_induction_pattern(toks)
assert np.allclose(ideal.sum(1), 1) and np.allclose(np.triu(ideal, 1), 0)
assert np.isclose(induction_score(ideal, toks), 1.0)
prev = np.zeros((40, 40)); prev[0, 0] = 1
for q in range(1, 40): prev[q, q - 1] = 1
assert induction_score(prev, toks) < 0.1, "a previous-token head is not an induction head"
unif = np.tril(np.ones((40, 40))); unif /= unif.sum(1, keepdims=True)
assert 0 < induction_score(unif, toks) < 0.1
L = 4.0 - 0.3 * np.log(np.arange(1, 1001))
assert np.isclose(icl_score(L), L[499] - L[49]) and icl_score(L) < 0
p, freqs = 113, [14, 35, 41]
E = fourier_embed(p, freqs)
assert E.shape == (113, 6) and np.allclose(E[0], [1, 1, 1, 0, 0, 0])
ok = all(np.argmax(clock_logits(a, b, p, freqs)) == (a + b) % p for a in range(0, p, 7) for b in range(0, p, 5))
assert ok, "the trig identities compute a + b mod p"
lg = clock_logits(3, 4, p, freqs)
assert np.isclose(lg[7], 3.0), "each frequency contributes cos(0) = 1 at the right answer"
Q, _ = np.linalg.qr(rng.normal(size=(64, 64)))
W = np.hstack([E, np.zeros((p, 58))]) @ Q + 0.05 * rng.normal(size=(p, 64))
assert key_frequencies(W, 3) == [14, 35, 41], "a rotation hides the frequencies from the neuron basis but not from the Fourier transform over tokens"
print("all good")
`,
solution:md`import numpy as np


def induction_targets(tokens):
    T = len(tokens)
    M = np.zeros((T, T), bool)
    for q in range(T):
        for p in range(1, q + 1):
            if tokens[p - 1] == tokens[q]:
                M[q, p] = True
    return M


def induction_score(pattern, tokens):
    M = induction_targets(tokens)
    rows = M.any(1)
    if not rows.any():
        return 0.0
    return float(np.mean((pattern * M).sum(1)[rows]))


def ideal_induction_pattern(tokens):
    M = induction_targets(tokens).astype(float)
    T = len(tokens)
    for q in range(T):
        if M[q].sum() == 0:
            M[q, 0] = 1.0
    return M / M.sum(1, keepdims=True)


def icl_score(loss_by_position, early=50, late=500):
    return float(loss_by_position[late - 1] - loss_by_position[early - 1])


def fourier_embed(p, freqs):
    a = np.arange(p)[:, None]
    w = 2 * np.pi * np.asarray(freqs)[None, :] / p
    return np.concatenate([np.cos(w * a), np.sin(w * a)], axis=1)


def clock_logits(a, b, p, freqs):
    E = fourier_embed(p, freqs)
    K = len(freqs)
    ca, sa, cb, sb = E[a, :K], E[a, K:], E[b, :K], E[b, K:]
    cab = ca * cb - sa * sb
    sab = sa * cb + ca * sb
    return E[:, :K] @ cab + E[:, K:] @ sab


def key_frequencies(E, top):
    p = E.shape[0]
    F = np.fft.rfft(E, axis=0)
    power = np.sum(np.abs(F) ** 2, axis=1)
    power[0] = 0
    return sorted(int(k) for k in np.argsort(-power)[:top])
`}}
],
exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`How many embedding-to-unembedding paths does a one-layer attention-only transformer with 12 heads have?`,a:13,tol:0,why:md`The direct path plus one path per head.`},
{t:"num",q:md`What is $m/\lVert W\rVert_F^2$ for 6 unit-norm features stored as a regular hexagon in 2 dimensions? (4 decimal places)`,a:0.333333,tol:2e-4,why:md`$2/6$.`},
{t:"num",q:md`The metric is 2.0 clean and 0.5 corrupted; denoising one component gives 1.1. What fraction of the effect does it restore?`,a:0.4,tol:1e-9,why:md`$0.6/1.5$.`},
{t:"num",q:md`Under L1 soft thresholding with $\lambda = 1$, what code does a true activation of 2 receive?`,a:1.5,tol:1e-9,why:md`$2 - \lambda/2$.`},
{t:"num",q:md`Two isotropic unit-variance Gaussian classes have means 2 apart. What is the best achievable accuracy with equal priors? (4 decimal places)`,a:0.841345,tol:2e-4,why:md`$\Phi(1)$.`},
{t:"mc",q:md`Which activations have a privileged basis?`,o:["The outputs of an elementwise nonlinearity such as the neurons of an MLP, because the nonlinearity treats each coordinate separately","The residual stream","The keys and queries of an attention head","Every activation in a transformer"],a:0,why:md`Anything only read and written linearly can be rotated without changing the function, if the weights are rotated to match.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Probing accuracy alone does not show that the model uses the information","Superposition is favoured when features are sparse","TopK SAEs avoid the shrinkage of L1 penalties","Attribution patching is exact through softmax and layer norm","Induction heads use composition between heads in different layers"],a:[0,1,2,4],why:md`Attribution patching is exact only where the metric is affine in the patched activation.`},
{t:"proof",q:md`A model's residual stream is only read and written through linear maps: the embedding $W_E$ writes, each component reads with some $W_{\text{in}}$ and writes with some $W_{\text{out}}$, and the unembedding $W_U$ reads (ignore layer norm). Let $R$ be any orthogonal matrix. Show that replacing $W_E\to W_ER$, every $W_{\text{out}}\to W_{\text{out}}R$, every $W_{\text{in}}\to R^\top W_{\text{in}}$ and $W_U\to R^\top W_U$ leaves the model's outputs unchanged, and explain what this implies for interpreting individual residual-stream dimensions.`,sol:md`Use row vectors. Claim: at every point the new residual stream is $r' = rR$, where $r$ is the original. Initially $r'_0 = e\,W_ER = r_0R$. A component reads $r'W'_{\text{in}} = rRR^\top W_{\text{in}} = rW_{\text{in}}$, its original input, because $RR^\top = I$; whatever it computes from that input, including nonlinearities inside it, is unchanged, and it writes $o\,W'_{\text{out}} = (oW_{\text{out}})R$. So each addition to the stream is the original addition times $R$, and by induction $r' = rR$ throughout. Finally the logits are $r'W'_U = rRR^\top W_U = rW_U$. ∎

Since any rotation gives an equivalent model, the standard basis of the residual stream has no special status: nothing forces a concept to align with one coordinate, and looking for "residual neurons" is meaningless. Interpretable directions must be found by other means, such as probes, steering vectors or sparse dictionaries. An elementwise nonlinearity breaks this symmetry, which is why MLP neurons can be (though are often not) individually meaningful.`}
]},
project:{hours:28,title:"Find, verify and explain a circuit",
brief:md`Reverse-engineer a behaviour of a real open model, using TransformerLens or nnsight on GPT-2 small, Pythia or a similar model that fits a free notebook GPU.

**Requirements**

1. **Behaviour.** Choose a narrow behaviour the model performs reliably (for example, indirect object identification, greater-than comparisons of years, closing brackets, or a factual recall template) and build a dataset of at least 200 clean prompts with matched counterfactual corruptions.
2. **Observation.** Use direct logit attribution and the logit lens to see where the answer appears, and attention patterns for the relevant heads.
3. **Localisation.** Run activation patching over layers, positions and heads, in both denoising and noising directions, and compare with attribution patching. Explain any disagreement.
4. **Circuit.** Propose a circuit: which components do what, and how they compose. Test it by ablating everything outside it (with mean ablation) and reporting how much of the behaviour remains, and by ablating inside it.
5. **Features.** Train a small sparse autoencoder (or use a published one) on a layer in your circuit and find features involved in the behaviour; show at least one intervention on a feature that changes the output predictably.
6. **Honesty.** Report where the explanation is incomplete: backup components, unexplained effect, prompts where the circuit fails.

**Write-up (six pages):** the behaviour, each piece of evidence with figures, the circuit diagram with its faithfulness numbers, the feature analysis, and a limitations section.`,
rubric:["Clean behaviour dataset with matched counterfactuals","Observational analysis (DLA, logit lens, attention)","Patching in both directions, compared with attribution patching","A circuit with measured faithfulness","An SAE feature with a causal intervention","Candid limitations"]}
});
