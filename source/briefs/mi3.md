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
