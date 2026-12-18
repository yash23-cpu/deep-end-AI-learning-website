## Silent failure

Ordinary software fails loudly: a crash, an exception, a wrong answer on a test. Neural network code usually fails silently. A wrong sign in a gradient, a mask applied to the wrong axis, a learning rate a factor of ten too high, labels shuffled independently of inputs: each may still produce a loss that decreases and a model that works, just worse than it should. Karpathy's "recipe" is a catalogue of defences, and its central advice is to build trust incrementally, checking each piece in isolation before combining them. This module turns that advice into tests.

## Checks before training

**Look at the data.** Before writing a model, read examples, plot distributions, and check labels by hand. Many papers' errors trace back to data that nobody looked at.

**Check the initial loss.** A freshly initialised classifier should be nearly uniform, so the first cross-entropy should be close to $\ln C$ for $C$ classes. A much larger value means badly scaled logits; a much smaller one suggests the labels leak into the inputs.

**Check gradients.** Compare analytic gradients with central differences $(f(x + \epsilon) - f(x - \epsilon))/2\epsilon$, whose error is of order $\epsilon^2$. A relative error near $10^{-7}$ is correct; $10^{-2}$ is a bug. Automatic differentiation makes this rarer, but custom layers, fused kernels and hand-written backward passes still need it.

**Overfit one batch.** Train on a handful of examples until the loss is essentially zero. A correct model with enough capacity must be able to memorise eight examples, even with random labels. If it cannot, something between the data, the model and the optimiser is broken, and the tiny problem lets you find it in seconds.

**Find the learning-rate range.** Smith's range test trains briefly at increasing learning rates and plots the loss. Too small and nothing happens; too large and the loss explodes. A good learning rate sits somewhat below the point where the loss is lowest, before it turns upward.

:::example Ablate to zero
A powerful debugging habit is to replace components with trivial versions and check that behaviour changes as predicted. Zero the input: does the model reach the loss of predicting the label prior? Shuffle labels: does validation accuracy fall to chance? If performance survives the removal of the input, the model is reading something it should not.
:::

## Leakage

**Leakage** is any path by which information about the evaluation targets reaches the model during training or selection. Kapoor and Narayanan (2023) surveyed applied machine learning across seventeen scientific fields and found leakage affecting hundreds of papers, in many cases reversing their conclusions. Common forms are: duplicates or near-duplicates across splits; features that are computed using future information or the label itself; normalisation statistics computed on all data before splitting; patients, users or documents split across train and test at the level of records rather than entities; and model selection on the test set.

Duplicates are surprisingly common. Barz and Denzler found that about 3% of CIFAR-10 and 10% of CIFAR-100 test images have near-duplicates in the training set. Lee et al. (2022) found that standard language-model corpora contain large numbers of near-duplicate documents, including copies of evaluation examples, and that deduplicating them reduced memorisation and made evaluation more trustworthy.

## Deduplication at scale

Exact duplicates are found by hashing a normalised form of each item: lowercase, strip punctuation, collapse whitespace. Near-duplicates need a similarity measure. Represent each document by its set of word $k$-grams (**shingles**) and measure overlap with the **Jaccard similarity** $|A\cap B|/|A\cup B|$. Comparing every pair is impossible for billions of documents, so Broder's **MinHash**, invented in 1997 to find near-duplicate web pages for the AltaVista search engine, summarises each set by the minimum of several random hash functions. The proof in this module shows that two sets' minima agree with probability equal to their Jaccard similarity, so the fraction of agreeing minima is an unbiased estimate. Banding the signatures, a form of **locality-sensitive hashing**, then finds similar pairs without comparing all of them.

:::pitfall Fresh test sets
Recht et al. collected new test sets for CIFAR-10 and ImageNet following the original procedures. Accuracy dropped by 3 to 15 points, though the ranking of models was largely preserved. Years of adaptive reuse of a fixed test set, and subtle distribution shift, both erode what a benchmark number means. When you can, evaluate on data collected after your method was designed.
:::

## The lab

You will write a gradient checker that catches a sign error, a small multilayer perceptron with hand-written backpropagation that passes it and memorises random labels, a learning-rate range test, exact leak detection with normalisation, and MinHash similarity estimation over shingles.
