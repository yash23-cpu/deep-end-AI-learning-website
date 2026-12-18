## Two kinds of memory

A language model stores knowledge in its weights, its **parametric memory**. That memory is expensive to update, impossible to cite, and blurs rare facts. **Retrieval augmentation** adds a **non-parametric memory**: a corpus that is searched at inference time, whose relevant passages are placed in the model's context. The knowledge can be updated by editing the index, the answer can cite its source, and a small model with a large datastore can rival a much larger model without one.

Lewis et al.'s **RAG** (2020) coined the term, training a DPR retriever and a BART generator end to end and treating the retrieved passage as a latent variable, marginalised over the top $k$. REALM (Guu et al., 2020) pre-trained with retrieval from the start. DeepMind's **RETRO** (Borgeaud et al., 2022) retrieved chunks from a 2-trillion-token database and matched GPT-3's performance on the Pile with 25 times fewer parameters. Today the dominant pattern is simpler: an off-the-shelf retriever, an off-the-shelf instruction-tuned model, and a prompt that says "answer using these passages and cite them".

A third design retrieves at the level of individual tokens. The **kNN-LM** (Khandelwal et al., 2020) stores, for every token position in a corpus, the model's hidden state as a key and the next token as the value. At inference it finds the nearest stored states to the current one and turns their next tokens into a distribution, interpolated with the model's own:
$$p(y\mid x) = \lambda\,p_{\text{kNN}}(y\mid x) + (1 - \lambda)\,p_{\text{LM}}(y\mid x).$$
With no extra training it set a new state of the art in perplexity on WikiText-103, with the largest gains on rare patterns such as names, which the datastore had seen verbatim.

## The pipeline, stage by stage

A production RAG system is a sequence of decisions, each with failure modes.

**Chunking.** Documents are split into passages small enough to be specific and large enough to be self-contained, typically a few hundred tokens, with some overlap so that a sentence straddling a boundary appears whole in at least one chunk. Splitting on document structure (sections, paragraphs) usually beats fixed windows. A chunk that says "it was ratified in 1791" without saying what "it" is cannot be used; prepending the document title or a short summary to each chunk helps.

**Hybrid retrieval and fusion.** Module 1 showed that lexical and dense retrievers fail on different queries. **Reciprocal rank fusion** (Cormack, Clarke and Büttcher, 2009) combines ranked lists by summing $1/(k + \text{rank})$, with $k = 60$ by convention. It uses only ranks, so it needs no calibration between scores on incomparable scales; the proof in this module shows it is invariant to any order-preserving rescaling of each retriever's scores, which summing raw scores is not.

**Reranking.** Retrievers encode queries and passages separately, which makes them fast but shallow. A **cross-encoder** reads query and passage together through a full transformer and outputs a relevance score; it is far more accurate and far too slow to apply to a whole corpus, so it reranks the top 50 to 200 candidates. This retrieve-then-rerank cascade is the standard architecture of search.

**Diversity.** The top results are often near-duplicates. **Maximal marginal relevance** (Carbonell and Goldstein, 1998) selects greedily, balancing relevance to the query against similarity to what is already selected, with a parameter $\lambda$ trading one for the other.

**Packing the context.** A token budget forces a choice of passages, and their order matters. Liu et al. (2023) found a U-shaped curve: models used information at the beginning and end of a long context much better than information in the middle, echoing the primacy and recency effects of human memory studied by psychologists since Ebbinghaus. Placing the strongest passages at the edges is a cheap mitigation.

:::check Long-context models can read a million tokens. Why retrieve at all?
Cost and latency scale with context length; most corpora are far larger than any context; and models still use long contexts unevenly. Retrieval concentrates the evidence. The two are complementary: retrieve generously, then let a long-context model read more than a few passages.
:::

## Faithfulness and attribution

Retrieval does not guarantee that the answer uses the evidence. Models may ignore retrieved passages in favour of memorised beliefs, blend several sources incorrectly, or cite a passage that does not support the claim. A RAG system therefore needs its own evaluation, separate from retrieval metrics: is each claim **supported** by a cited passage, and is the answer **correct**? Automated checks with natural-language-inference models or LLM judges help, but must themselves be validated against human labels (module 5). When nothing relevant is retrieved, the right behaviour is to say so; measuring abstention on unanswerable questions belongs in every RAG test set.

Library scientists and cognitive psychologists have a name for the larger activity: **information foraging** (Pirolli and Card, 1999), which models searchers as animals deciding when to leave one patch of information for the next, borrowing optimal-foraging theory from ecology. Agentic RAG, in which a model decides when to search again, what to read, and when it knows enough (module 4), is information foraging by machine.

:::pitfall Evaluating the generator on retrieval failures
If the gold passage was not retrieved, the generator cannot be blamed for a wrong answer. Report end-to-end accuracy, but also split it by whether retrieval succeeded; otherwise you will tune the prompt to fix what is really a retrieval problem.
:::

## The lab

You will implement chunking with overlap, reciprocal rank fusion, MMR, budgeted context packing with edges-first ordering, and the kNN-LM interpolation, each checked against exact expected outputs.
