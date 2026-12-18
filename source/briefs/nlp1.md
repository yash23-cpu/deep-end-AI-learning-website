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
