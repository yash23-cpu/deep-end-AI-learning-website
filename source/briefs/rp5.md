## Writing is part of the research

A result nobody understands has not been communicated, and in practice has not been contributed. Peyton Jones's advice, from decades of writing and reviewing in programming languages, is to write the paper early, before the research is finished, because writing exposes what you do not yet understand and what experiment is missing. A paper should convey one clear idea. The introduction should state the problem, why it matters, and a list of specific, checkable contributions, each a claim the paper then supports. Use examples before generalities. Put the reader's questions in the order they will arise.

## The anatomy of an ML paper

A conventional structure has emerged for good reasons. The **abstract** states the problem, the approach and the main result with numbers. The **introduction** motivates and lists contributions. **Related work** places the paper in context, saying how it differs, not merely citing. The **method** section is precise enough to reimplement. **Experiments** answer questions stated in advance ("Does X improve Y? Is the gain due to Z?"), each with baselines, intervals and ablations. **Limitations** say honestly where the claims stop; reviewers trust papers that state their weaknesses before being asked. Reproducibility checklists, now required at most conferences, list the details that readers need, and Model Cards (Mitchell et al.) extend the idea to released models: intended use, evaluation across groups, and known failures.

:::example Reading a paper
Keshav's three-pass method saves time. The first pass, five minutes, reads the title, abstract, introduction, headings and conclusions, enough to decide whether to continue. The second, an hour, reads the figures and arguments without the proofs. The third reconstructs the work as if you were to redo it, and is where you find the hidden assumptions. Most papers deserve only the first pass.
:::

## Peer review is a noisy measurement

In 2014 the NeurIPS programme chairs, Corinna Cortes and Neil Lawrence, ran an experiment. Ten percent of submissions were reviewed independently by two separate committees. The committees disagreed on about a quarter of the papers in the experiment, and since only about a quarter of submissions are accepted, that meant roughly half of the papers accepted by one committee would have been rejected by the other. Revisiting the data seven years later, they found that the review scores of accepted papers did not predict their eventual citations, though reviewers were reasonably consistent in identifying weak papers. The 2021 repetition, with a much larger conference, found similar levels of inconsistency.

A simple model explains this. If a paper's score is its quality plus independent reviewer noise, and the acceptance threshold sits in the dense middle of the quality distribution, then small amounts of noise reorder the many borderline papers. The lab simulates it: with noise comparable to the spread of quality, about half of accepts change between committees, and more reviewers per paper help only slowly, since the noise falls as $1/\sqrt n$.

## Reviewer bias

Some reviewers are systematically harsh and others lenient. If each paper is scored by a few reviewers and each reviewer scores several papers, the model $s_{pr} = q_p + b_r + \text{noise}$ can be fitted by least squares. The proof in this module shows that the biases are identifiable, up to one shared constant, exactly when the bipartite graph of papers and reviewers is connected; a constraint such as zero average bias pins the constant. This is the same structure as rating chess players from games (Elo) or combining sensor readings with unknown offsets in metrology. In the lab, debiased scores rank papers measurably closer to their true quality than raw averages.

:::check Your paper is rejected with scores of 4, 5 and 6 out of 10. What should you take from it?
The written reviews matter more than the scores. Separate points that reveal a real gap, such as a missing baseline, an unclear method or an overstated claim, from noise. Given the measured inconsistency of review, a borderline rejection is weak evidence about the work's quality. Fix what is real and resubmit.
:::

## Reviewing well

When you review, summarise the paper's claims in your own words first; if you cannot, say so, because that is a finding about the writing. Then judge whether the evidence supports each claim, separating fatal problems from fixable ones. Suggest specific experiments. Be as kind as you would want a reviewer to be, and as rigorous. Shah's survey covers the many systemic problems that program chairs face, from reviewer assignment and strategic behaviour to biases towards well-known authors, and the computational tools being tried to address them.

:::pitfall Writing for yourself
After months on a project, you no longer see what is obvious only to you. Give a draft to someone outside the project and watch where they get lost. Every question they ask marks a place where the paper needs a sentence.
:::

## The lab

You will simulate two independent committees and measure their agreement as noise, acceptance rate and the number of reviewers vary, fit an additive reviewer-bias model by constrained least squares, and use Kendall's $\tau$ to show that debiasing improves the ranking of papers.
