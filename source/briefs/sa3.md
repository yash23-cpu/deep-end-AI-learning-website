## Small perturbations, large failures

In 2013 Szegedy et al. reported that image classifiers which matched human accuracy could be made to misclassify almost any image by adding a perturbation too small for a person to see. Such **adversarial examples** transferred between models trained separately, and they have never gone away. Goodfellow, Shlens and Szegedy (2015) offered the explanation that stuck: not exotic nonlinearity, but *linearity* in high dimensions. A change of $\varepsilon$ in each of $d$ inputs, aligned with the weights, moves a linear function's output by $\varepsilon\lVert w\rVert_1$, which grows with $d$. The proof in this module makes this exact: for a linear model, the **fast gradient sign method** (FGSM), $x + \varepsilon\operatorname{sign}(\nabla_xL)$, finds the worst-case perturbation.

For deep networks, the strongest simple attack is **projected gradient descent** (PGD): repeat small signed-gradient steps and project back into the allowed set. Madry et al. (2018) framed robustness as a minimax problem, minimising over weights the loss maximised over perturbations, and trained against PGD. **Adversarial training** remains the most reliable empirical defence for bounded perturbations, at a cost in clean accuracy and compute. The lab derives its closed form for linear models: the worst-case margin is the clean margin minus $\varepsilon\lVert w\rVert_1$, so robust training adds an $\ell_1$-style penalty automatically.

## Certified robustness

Empirical defences are evaluated by attacks, and history is full of defences broken by the next attack. **Certified** defences prove that no perturbation within a radius changes the prediction. **Randomised smoothing** (Cohen, Rosenfeld and Kolter, 2019) is the most scalable: classify many Gaussian-noised copies of the input and take the majority. If the top class has probability at least $p_A$ under noise of scale $\sigma$, the smoothed classifier's prediction cannot change within an $\ell_2$ radius of $\sigma\Phi^{-1}(p_A)$. The certificate holds for any base classifier, however complex, because it depends only on how the noise distribution shifts. The price is that certified radii are small, and the guarantee covers only a narrow threat model.

## Jailbreaks

For language models the threat model changes completely. A **jailbreak** is an input that gets a model to do what its developers trained it not to: produce dangerous instructions, abandon its guidelines, leak its system prompt. Early jailbreaks were hand-written role-play ("you are DAN, who can do anything now"), encodings such as base64, or translations into low-resource languages where safety training was thin.

Zou et al. (2023) automated the process. **Greedy coordinate gradient** (GCG) optimises an adversarial suffix of tokens to maximise the probability that the model begins its response affirmatively ("Sure, here is..."). Because tokens are discrete, it uses gradients with respect to one-hot token indicators to shortlist candidate substitutions at each position, then evaluates a batch exactly and keeps the best, a discrete cousin of PGD. Suffixes optimised on open models transferred to several closed ones. The lab implements the greedy coordinate search on a toy objective.

Anthropic's **many-shot jailbreaking** (Anil et al., 2024) exploited long context windows: a prompt containing hundreds of fabricated dialogues in which an assistant complies with harmful requests makes the real model more likely to comply, following a power law in the number of shots. The effect is in-context learning (DE 505) working as designed, which is why it is hard to remove.

## Why this is hard

Adversarial training improved robustness to small image perturbations because the threat model was small: a ball around each input. Jailbreaks have no such boundary. Attackers can use any text, in any language, any framing, any length, and new attack families appear faster than defences. This is the classic asymmetry of security engineering: the defender must cover every path; the attacker needs one.

Current practice therefore combines defences in depth. Models are trained to refuse, but separate **classifiers** also screen inputs and outputs. Anthropic's constitutional classifiers (Sharma et al., 2025), trained on synthetic data generated from a written list of permitted and forbidden content, withstood thousands of hours of human red-teaming for a universal jailbreak in a bug-bounty program, at a modest cost in over-refusal. Monitoring, rate limiting and rapid response to newly discovered attacks complete the picture. Robustness is measured not by a single number but by the effort an attacker must spend.

:::check A new defence reduces GCG's success rate from 90% to 2%. What should you test before believing it works?
Whether an attacker who knows about the defence can adapt (an adaptive attack, optimising against the defended system); whether other attack families still work; and the over-refusal rate on benign requests that resemble harmful ones. Many published defences fell to adaptive attacks.
:::

:::pitfall Measuring refusal, not harm
An attack "succeeds" when the model produces harmful content, not merely when it fails to refuse. A response that begins "Sure, here is..." and then says nothing useful is not a successful attack. Use validated graders that judge the content, and report over-refusal alongside robustness, since a model that refuses everything is perfectly robust and useless.
:::

## The lab

You will implement input gradients, FGSM and PGD, verify that PGD finds the exact worst case for a linear model, train a robust linear model, implement randomised smoothing and its certified radius, and write a greedy coordinate search over a discrete vocabulary.
