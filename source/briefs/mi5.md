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
