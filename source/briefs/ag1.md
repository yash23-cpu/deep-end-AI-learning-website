## Fifty years of finding things

Information retrieval is older than machine learning as a discipline, and its habits are worth inheriting. In the early 1960s Cyril Cleverdon's Cranfield experiments established the method the field still uses: a fixed collection of documents, a set of queries, human judgements of which documents are relevant to which query, and metrics computed against those judgements. Every retrieval benchmark in this course, and every RAG evaluation you will build, is a Cranfield experiment. The discipline it imposes, measure against judged relevance rather than impressions, is the first lesson.

## Lexical retrieval

The classical approach represents a document by the words it contains. An **inverted index** maps each term to the list of documents containing it, so a query touches only the documents that share at least one term with it; this is what made web search possible on 1990s hardware. Documents are then scored by how well their terms match.

Two intuitions shape every lexical scoring function. A term that occurs often in a document is evidence the document is about it, but with diminishing returns. And a term that occurs in few documents is more informative than one that occurs everywhere: Karen Spärck Jones's **inverse document frequency** (1972) weights a term by roughly $\log(N/n)$ for a term in $n$ of $N$ documents.

**BM25**, developed by Stephen Robertson and colleagues for the Okapi system at City University London and refined through the TREC evaluations of the 1990s, combines these in a form derived from a probabilistic model of relevance:
$$\text{BM25}(q, d) = \sum_{t\in q}\text{IDF}(t)\cdot\frac{tf_{t,d}\,(k_1 + 1)}{tf_{t,d} + k_1\left(1 - b + b\frac{|d|}{\overline{|d|}}\right)}.$$
The parameter $k_1$ (typically 1.2 to 2) controls how quickly term frequency saturates; $b$ (typically 0.75) controls length normalisation, so a long document does not win merely by containing more words. The proof in this module shows that the frequency factor is increasing, concave and bounded by $k_1 + 1$, which is why matching several query terms beats repeating one. BM25 has no learned parameters, needs no training data, and remains a baseline that new methods must beat, often with difficulty.

:::check Why does BM25 add 0.5 to the counts inside its IDF?
It is a smoothing term from the probabilistic derivation (the Robertson–Spärck Jones weight), which avoids division by zero and infinite weights for terms in no or all documents. The Lucene variant adds 1 inside the logarithm as well, so the IDF is never negative even for terms in more than half the documents.
:::

## Dense retrieval

Lexical matching fails when the query and the relevant document use different words for the same thing: "heart attack" and "myocardial infarction". **Dense retrieval** maps queries and documents into a shared vector space with neural encoders and ranks by similarity, usually the dot product or cosine. Karpukhin et al.'s **Dense Passage Retrieval** (DPR, 2020) trained two BERT encoders, one for questions and one for passages, on question–passage pairs, and improved top-20 passage retrieval accuracy over BM25 by 9 to 19 points on open-domain question-answering benchmarks. Module 2 covers how such encoders are trained and how to search billions of vectors quickly.

Dense retrieval has its own blind spots. Thakur et al.'s **BEIR** benchmark (2021) evaluated retrievers zero-shot on eighteen datasets from different domains and found that BM25 was remarkably robust, beating several dense models that had been trained on a single large dataset. Dense models struggle with rare identifiers, names and numbers they have not seen, exactly where lexical matching is strongest. That complementarity is why production systems usually run both and fuse the results (module 3).

Between the two lie **late interaction** models such as ColBERT (Khattab and Zaharia, 2020), which keep one vector per token and score a document by summing, over query tokens, the maximum similarity to any document token, and **learned sparse** models such as SPLADE, which use a transformer to produce weighted term vectors that an inverted index can serve.

## Measuring a ranking

A retriever returns a ranked list, and different metrics answer different questions about it.

- **Recall@k** is the fraction of relevant documents that appear in the top $k$. For retrieval-augmented generation it is often the metric that matters most, because a passage that is not retrieved cannot be used.
- **Mean reciprocal rank** (MRR) averages $1/\text{rank}$ of the first relevant result: appropriate when one good answer suffices.
- **Average precision** averages the precision at each rank where a relevant document appears; its mean over queries (MAP) was TREC's workhorse.
- **Normalised discounted cumulative gain** (nDCG; Järvelin and Kekäläinen, 2002) handles graded relevance, discounting a document's gain by $\log_2(\text{rank} + 1)$ and dividing by the best achievable score, so it lies between 0 and 1.

:::pitfall Incomplete judgements
Large collections cannot be fully judged. TREC judges only the **pool** of documents that some participating system ranked highly, and treats the rest as non-relevant. A genuinely new system can retrieve relevant documents that nobody judged and be penalised for it. When you build your own test set for the project, judge the union of all your systems' top results, not one system's.
:::

## The lab

You will implement BM25 exactly as Lucene does, cosine retrieval, and all four metrics, with tests that check the formulas against hand calculations and confirm the saturation and length-normalisation behaviour. These functions are the measuring instruments for the rest of the course.
