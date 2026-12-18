## The cost of exact search

A dense retriever turns a corpus into vectors. Finding the nearest neighbours of a query exactly means comparing it with every one: for a billion 768-dimensional vectors, about $1.5\times10^{12}$ multiply-adds and 3 TB of memory per query. In high dimensions, classical space-partitioning structures such as k-d trees degrade to nearly this brute-force cost, a symptom of the **curse of dimensionality**. Practical vector search is therefore **approximate**: accept that a small fraction of the true top-$k$ may be missed in exchange for orders of magnitude less work, and measure that fraction as recall against exact search.

## Hashing

**Locality-sensitive hashing** (Indyk and Motwani, 1998) uses hash functions under which nearby points collide more often than distant ones. For angular distance, Charikar (2002) used random hyperplanes: a bit records which side of a random hyperplane the vector falls on, and two vectors at angle $\theta$ agree with probability $1 - \theta/\pi$, as the proof in this module shows. Concatenating many bits makes buckets selective; using several independent tables restores recall. LSH comes with clean guarantees but in practice has largely been overtaken by data-dependent methods that adapt to the actual distribution of vectors.

## Partitioning and compression

An **inverted-file index** (IVF) clusters the database with k-means and stores each vector in the list of its nearest centroid. A query is compared with the centroids, and only the lists of the `nprobe` nearest are scanned. With a thousand lists and `nprobe` of ten, roughly 1% of the database is touched. The lab shows recall climbing towards exact search as `nprobe` grows.

Memory is the other constraint. **Product quantisation** (Jégou, Douze and Schmid, 2011) splits each vector into $m$ sub-vectors, runs k-means separately in each subspace with, typically, 256 centroids, and stores each vector as $m$ one-byte centroid indices. A 768-dimensional float32 vector of 3,072 bytes becomes, say, 64 bytes. Distances are computed **asymmetrically**: the query stays exact, and for each subspace a table of distances from the query's sub-vector to all 256 centroids is computed once; the distance to any database vector is then a sum of $m$ table lookups. Combined with IVF (IVFADC), this is the core of Meta's Faiss library, which made billion-scale search on a single machine routine. Google's ScaNN refined the quantisation to preserve inner products better.

## Graphs

The most widely deployed index today is a graph. **HNSW** (Hierarchical Navigable Small World; Malkov and Yashunin, 2016) links each vector to a few dozen near neighbours, and search walks greedily along edges towards the query. The name borrows from sociology: Stanley Milgram's 1960s letter-forwarding experiments suggested that strangers are linked by short chains of acquaintances, and Kleinberg later showed that such chains can be *found* greedily only when the network mixes many short links with a few long ones at the right distribution. HNSW builds exactly that structure, with sparse upper layers of long links for coarse navigation and a dense bottom layer for precision. It gives excellent recall at low latency, at the cost of memory for the graph and slower construction.

:::check Why do vector databases expose recall–latency knobs such as nprobe or efSearch rather than guaranteeing exact results?
Exact search costs time linear in the corpus. The knobs let each application pick its point on the trade-off curve; a retrieval-augmented system often tolerates 95% recall@10 if a reranker follows, while deduplication may need near-exact results.
:::

## Training the encoder

Where do good embeddings come from? Retrieval encoders are trained **contrastively**. Given a batch of $B$ query–passage pairs, each query should score its own passage above every other passage in the batch. The **InfoNCE** loss (van den Oord, Li and Vinyals, 2018) is the cross-entropy of picking the right passage:
$$\mathcal L = -\frac1B\sum_i\log\frac{\exp(q_i\cdot p_i/\tau)}{\sum_j\exp(q_i\cdot p_j/\tau)},$$
with temperature $\tau$. Using the other examples' passages as negatives, **in-batch negatives**, costs nothing extra, so larger batches give more negatives for free. Van den Oord et al. showed that $\ln B - \mathcal L$ lower-bounds the mutual information between query and passage, a bound that can never exceed $\ln B$; this is one reason contrastive training benefits from large batches.

Random negatives are mostly easy. **Hard negatives**, passages that look relevant but are not, such as BM25's top non-answers in DPR, or the current model's own mistakes, refreshed periodically, as in ANCE, teach far more per example. Modern general-purpose embedding models add large-scale weakly supervised pre-training on web pairs (titles and bodies, questions and answers) before fine-tuning on curated data.

:::pitfall False negatives
In a large corpus, some "negatives" are actually relevant: another passage that also answers the question. Contrastive training then pushes apart things that belong together. Mining hard negatives makes this worse, since the hardest negatives are the likeliest to be unlabelled positives. Filtering with a stronger cross-encoder is the usual remedy.
:::

## The lab

You will verify LSH's collision probability empirically, build an inverted-file index on your own k-means and measure its recall and scan cost, implement product quantisation with asymmetric distances, and write the InfoNCE loss with in-batch negatives.
