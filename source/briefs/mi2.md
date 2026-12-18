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
