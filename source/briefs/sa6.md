## Aligned to what?

Every technique in this course assumes a target: a reward, a set of preferences, a policy. Iason Gabriel (2020) pointed out that "aligning AI with human values" hides several distinct targets, and they can conflict: the instructions a user gives, their underlying intentions, their revealed preferences, their idealised preferences on reflection, their interests and wellbeing, and moral values that may differ from all of these. A model serves many people, whose preferences differ. The question "whose values?" is not a detour from technical alignment. It determines what the technical machinery is aimed at.

## Writing values down

One answer is to write the values down. Anthropic's **Constitutional AI** (Bai et al., 2022) trained a harmless assistant with a short list of natural-language principles. In a supervised phase the model critiqued and revised its own responses according to the principles; in an RL phase, AI-generated preference labels, guided by the principles, replaced most human harmlessness labels (**RLAIF**). The approach made the values legible: anyone can read the constitution and argue with it. Developers now publish detailed **model specifications** describing intended behaviour, and OpenAI's **deliberative alignment** (Guan et al., 2024) trained reasoning models to recall and reason about the relevant parts of the specification before answering.

Writing values down does not settle which values. It moves the disagreement into the document, where it can at least be seen.

## Aggregation is a choice

When feedback comes from many people, it must be combined, and combining preferences is the subject of **social choice theory**, a field of economics and political philosophy with sharp results. In 1785 the Marquis de Condorcet observed that majority preferences can be cyclic: with voters ranking A > B > C, B > C > A and C > A > B, a majority prefers A to B, B to C and C to A. The exam asks you to prove it. In 1951 Kenneth Arrow proved that, with three or more options, no rule for turning individual rankings into a collective ranking satisfies three mild conditions at once: unanimity, independence of irrelevant alternatives and non-dictatorship.

Voting rules make different trade-offs, and the lab shows them disagreeing on a single election: plurality picks the candidate with the most first places, while the Borda count and the Condorcet criterion pick another, who beats every rival head to head. **Kemeny** aggregation finds the ranking that agrees with the most pairwise preferences and has strong axiomatic support, but is computationally hard.

A reward model trained on pooled preference comparisons is an aggregation rule, chosen implicitly by the loss function and the annotator pool. Conitzer et al. (2024) argued that alignment should make these choices explicitly, using what social choice theory knows: which properties a rule has, how it treats minorities, and how strategic annotators could manipulate it.

## Fairness has several definitions

The same lesson appears in algorithmic fairness. In 2016 ProPublica reported that COMPAS, a risk score used in US criminal courts, had a higher false positive rate for Black defendants than for white defendants. The developer replied that the score was equally *calibrated* for both: a given score meant the same reoffending rate regardless of race. Both were right. Chouldechova (2017) and Kleinberg, Mullainathan and Raghavan (2016) proved that, when base rates differ between groups, an imperfect classifier cannot simultaneously equalise calibration (or positive predictive value) and both error rates. The proof in this module derives Chouldechova's identity, which pins the false positive rate to the base rate, positive predictive value and false negative rate. Choosing which property to give up is a value judgement about which errors matter more and to whom.

:::check A team proposes to make its reward model "fair" by training it on preferences from an annotator pool that matches the population's demographics. What has it decided, and what has it left undecided?
It has decided that the aggregate should weight groups in proportion to their population share. It has not decided how to handle disagreements within or between groups, whether minority views should be protected, or whether some preferences (for example, to demean others) should count at all. Each of these is a choice the pooled loss makes silently.
:::

:::pitfall Treating disagreement as noise
Annotator disagreement is often modelled as noise around a true label. On contested questions there may be no true label, only different values. Averaging them produces a model aligned with nobody in particular. Recording and reporting disagreement, and conditioning on context where appropriate, is more honest.
:::

## The lab

You will compute pairwise majorities, plurality, Borda, Condorcet and Kemeny winners, exhibit a Condorcet cycle, compute group error rates, and verify Chouldechova's identity on simulated data.
