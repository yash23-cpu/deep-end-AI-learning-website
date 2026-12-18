## Priority queues and binary heaps

A **priority queue** supports two operations: insert an item with a key, and extract the item with the smallest (or largest) key. It is the engine inside Dijkstra's algorithm, event simulators, schedulers, A\* search and top-$k$ selection.

The standard implementation is a **binary heap**: a complete binary tree stored in an array, with the children of index $i$ at $2i + 1$ and $2i + 2$ (0-based) and the parent at $\lfloor(i-1)/2\rfloor$. The *heap property* says every parent's key is at most its children's, so the minimum sits at index 0. Insert appends at the end and **sifts up** (swap with the parent while smaller); extract-min moves the last element to the root and **sifts down** (swap with the smaller child while larger). Both cost $O(\log n)$, the height of the tree.

Building a heap from $n$ items by sifting down from the last parent to the root costs only $O(n)$, not $O(n\log n)$. A node at height $h$ sifts down at most $h$ levels, and there are at most $\lceil n/2^{h+1}\rceil$ such nodes, so the total is $\sum_h h\,n/2^{h+1} = O(n)$ because $\sum_h h/2^h = 2$.

**Top-$k$.** To keep the $k$ largest of a stream of $n$ items, maintain a *min*-heap of size $k$. Each new item is compared with the root, the smallest of the current top $k$; if it is larger, it replaces the root and sifts down. That's $O(n\log k)$ time and $O(k)$ memory, and it works on a stream you can only read once. Top-$k$ sampling in language models, $k$-nearest-neighbour classification and leaderboard maintenance all use this pattern.

:::check Why a min-heap for the $k$ largest, not a max-heap?
The decision for each new item is "does it beat the *weakest* member of the current top $k$?" A min-heap puts the weakest member at the root, where it can be inspected in $O(1)$ and replaced in $O(\log k)$. A max-heap would put the strongest member at the root, which is useless for that question.
:::

## Beam search: approximate search over sequences

A language model defines $p(y_1, \ldots, y_T) = \prod_tp(y_t\mid y_{<t})$. Finding the most probable output sequence exactly is hopeless: with a vocabulary of 50,000 tokens there are $50{,}000^T$ sequences. **Greedy decoding** takes the most probable token at each step. **Beam search** keeps the $k$ highest-scoring partial sequences (the *beam*), extends each by every possible next token, and keeps the best $k$ of the extensions, scoring by the sum of log-probabilities. Hypotheses that emit the end-of-sequence token are set aside as finished. With $k = 1$ it is greedy decoding; as $k\to\infty$ it becomes exhaustive search.

:::example How greedy decoding walks into a trap
Suppose $p(\text{A}) = 0.6$ and $p(\text{B}) = 0.4$ for the first token. After A, the model is uncertain: $p(\text{end}\mid\text{A}) = 0.5$. After B it is certain: $p(\text{end}\mid\text{B}) = 1$. Greedy picks A and ends with a sequence of probability $0.6\times0.5 = 0.3$. A beam of width 2 keeps B alive and finds $0.4\times1 = 0.4$. Locally best is not globally best, which is the whole reason search algorithms exist. You test exactly this case in the lab.
:::

:::pitfall Beam search prefers short, bland outputs
Every token adds a negative log-probability, so shorter hypotheses have higher scores, and wide beams in machine translation notoriously return truncated or even empty translations. Systems use *length normalisation* (divide the score by the length raised to some power) or a length penalty. More fundamentally, Meister, Cotterell and Vieira (2020) argue that the most probable sequence is often *not* what we want, and that beam search's errors are partly a useful bias. For open-ended generation, sampling methods (top-$k$, nucleus) usually produce better text than any search for the mode.
:::

## Hashing

A **hash table** stores keys in an array of $m$ buckets at position $h(\text{key})$. With $n$ keys and load factor $\alpha = n/m$ kept below a constant (by resizing), lookups cost $O(1)$ *in expectation*. That expectation needs randomness somewhere. A fixed hash function can be attacked with keys that all collide, so theory uses a **universal family** (Carter and Wegman, 1979): for any two distinct keys $x\ne y$, $\Pr_h[h(x) = h(y)]\le1/m$ when $h$ is drawn at random from the family. The classic family is $h_{a,b}(x) = ((ax + b)\bmod p)\bmod m$ for a prime $p$. Python randomises its string hashing for each process for the same reason, which is also why `hash("cat")` differs between runs.

## Similarity search at scale: MinHash and LSH

Deduplicating a pretraining corpus means finding *near*-duplicate documents among billions. Lee et al. (2021) showed that deduplicating training data makes language models memorise less and train more efficiently, and near-duplicate detection by MinHash is now a standard step in building pretraining corpora.

Represent each document as the set of its word $n$-grams (*shingles*). The **Jaccard similarity** of sets $A$ and $B$ is $J(A, B) = |A\cap B|/|A\cup B|$. Comparing all pairs is quadratic in the number of documents, and each comparison touches whole sets. **MinHash** (Broder, 1997) compresses each set to a short signature that preserves Jaccard similarity.

**The key fact.** Apply a random permutation $\pi$ to the universe of shingles. Then
$$\Pr\big[\min\pi(A) = \min\pi(B)\big] = J(A, B).$$
Look at the element of $A\cup B$ that comes first under $\pi$. Every element of $A\cup B$ is equally likely to be first, and the two minima agree exactly when that first element is in $A\cap B$. So with $k$ independent hash functions (standing in for permutations), the fraction of agreeing coordinates is an unbiased estimate of $J$ with variance $J(1 - J)/k$. With $k = 400$ the standard error is at most $0.025$.

**Locality-sensitive hashing.** Signatures still need pairwise comparison. **Banding** fixes that: split each signature into $b$ bands of $r$ rows, hash each band, and call two documents *candidates* if they collide in at least one band. Two documents with similarity $s$ agree on a whole band with probability $s^r$, so
$$\Pr[\text{candidate}] = 1 - (1 - s^r)^b.$$
This is an S-shaped curve in $s$, with its steep part near $s\approx(1/b)^{1/r}$. With $b = 20$ and $r = 5$, that threshold is about $0.55$: pairs at similarity $0.8$ become candidates with probability above $0.99$, and pairs at $0.3$ with probability under $0.05$. Choosing $b$ and $r$ trades false positives against false negatives.

:::pitfall Linear hashes on structured keys
The hash $h(x) = (ax + b)\bmod p$ is universal, but MinHash needs something closer to a random permutation, and on highly structured keys such as consecutive integers the linear hash's minima are correlated, which biases the estimate. Real pipelines first hash shingles with a strong hash function (so the keys look random) and then apply the cheap linear family.
:::

## Bloom filters

A **Bloom filter** (Bloom, 1970) answers "have I seen this item?" with no false negatives and a tunable false-positive rate, using far less memory than storing the items. It is an array of $m$ bits and $k$ hash functions. Insertion sets the $k$ bits $h_1(x), \ldots, h_k(x)$; a query answers "yes" if all $k$ bits are set. After $n$ insertions, a given bit is still 0 with probability $(1 - 1/m)^{kn}\approx e^{-kn/m}$, so the false-positive rate is about
$$\big(1 - e^{-kn/m}\big)^k,$$
which is minimised at $k = (m/n)\ln2$, giving about $0.6185^{m/n}$. Ten bits per item gives under 1% false positives, whatever the items are. Bloom filters are used for exact-duplicate removal in data pipelines, in databases to skip disk reads, and in web crawlers to avoid revisiting URLs.

:::check With $m/n = 10$ bits per item and $k = 7$, what is the false-positive rate?
$(1 - e^{-0.7})^7\approx(0.5034)^7\approx0.0082$, about 0.8%.
:::

## Vector search for retrieval

Retrieval-augmented generation embeds documents as vectors and retrieves the nearest neighbours of a query embedding. Exact search costs $O(nd)$ per query for $n$ vectors in $d$ dimensions, too slow at billions of vectors, and in high dimensions tree-based indexes degrade towards brute force (one face of the *curse of dimensionality*). Production systems therefore use approximate methods. **HNSW** (Malkov and Yashunin, 2016) builds a layered proximity graph and searches it greedily from coarse to fine layers, giving high recall with roughly logarithmic query cost in practice. **Product quantisation** (Jégou, Douze and Schmid, 2011) compresses vectors into short codes so billions fit in memory. Libraries like FAISS combine both ideas.

## In the lab

You will implement heap-based top-$k$ over a stream, beam search over a toy language model (checked against exhaustive search, and against the greedy trap above), MinHash signatures with a Jaccard estimator, and the LSH candidate probability.
