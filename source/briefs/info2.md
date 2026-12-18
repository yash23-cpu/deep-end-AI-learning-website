## Codes and the Kraft inequality

A **code** maps each symbol $x$ of a source to a binary codeword $c(x)$. To decode a stream of concatenated codewords without separators, we want a **prefix code**: no codeword is a prefix of another. Then a decoder reading bits left to right knows exactly when a codeword ends. Prefix codes are the leaves of a binary tree, with each codeword the path from the root.

**Kraft's inequality.** Codeword lengths $\ell_1, \ldots, \ell_K$ are achievable by a prefix code if and only if
$$\sum_i2^{-\ell_i}\le1.$$
*Why.* Think of each codeword of length $\ell$ as claiming the interval of binary numbers that start with it, which has width $2^{-\ell}$ in $[0, 1)$. Prefix-freeness says the intervals are disjoint, so their widths sum to at most 1. Conversely, sort the lengths in increasing order and assign intervals left to right; they always fit. (McMillan showed that the same inequality holds for every *uniquely decodable* code, so restricting to prefix codes loses nothing.)

## The source coding theorem

What is the shortest possible expected length $L = \sum_ip_i\ell_i$? Minimise $L$ subject to Kraft. Relax the integer constraint and use a Lagrange multiplier: the optimum is $\ell_i = -\log_2p_i$, giving $L = H(X)$. Since lengths must be integers, take the **Shannon code** $\ell_i = \lceil-\log_2p_i\rceil$, which still satisfies Kraft ($\sum2^{-\lceil-\log p_i\rceil}\le\sum p_i = 1$) and costs less than one extra bit. So the optimal expected length $L^\ast$ satisfies
$$H(X)\le L^\ast < H(X) + 1.$$
The lower bound holds for every uniquely decodable code: $L - H = \sum_ip_i\log_2\frac{p_i}{2^{-\ell_i}}\ge0$ by Gibbs' inequality (module 3) together with Kraft. By coding blocks of $n$ symbols at once, the overhead of one bit is spread over $n$ symbols, so the achievable rate per symbol approaches $H(X)$. **Entropy is the limit of lossless compression.** This is Shannon's first theorem.

## Huffman coding

Huffman (1952, as a student term paper) found the optimal prefix code exactly: repeatedly merge the two least probable symbols into a single node with their combined probability, until one node remains. The codewords are the paths in the resulting tree.

*Why it is optimal (sketch).* In some optimal code, the two least probable symbols have the longest codewords, and we can rearrange them to be siblings at the deepest level. Merging them into one symbol reduces the expected length by exactly their combined probability, whatever code is used for the rest, so an optimal code for the merged problem gives an optimal code for the original. Induction finishes the proof.

:::example Huffman by hand
Probabilities $(0.4, 0.2, 0.2, 0.1, 0.1)$. Merge $0.1 + 0.1 = 0.2$. Now we have $(0.4, 0.2, 0.2, 0.2)$; merge two of the 0.2s into 0.4, giving $(0.4, 0.4, 0.2)$. Merge $0.2 + 0.4 = 0.6$, then $0.6 + 0.4 = 1$. If the last 0.2 joins the node built from the two original 0.2s, the lengths are $(1, 3, 3, 3, 3)$ and the expected length is $0.4\cdot1 + (0.2 + 0.2 + 0.1 + 0.1)\cdot3 = 2.2$ bits. If it joins the original 0.4 instead, the lengths are $(2, 2, 2, 3, 3)$, and the expected length is $0.8 + 0.4 + 0.4 + 0.3 + 0.3 = 2.2$ bits again. Ties change the code but not its expected length. The entropy is about $2.122$ bits.
:::

:::pitfall A whole bit per symbol is a lot when one symbol dominates
If one symbol has probability 0.99, the entropy is about 0.08 bits, but every prefix code needs at least 1 bit per symbol. Huffman is optimal among *symbol-by-symbol* codes and still wastes over 90%. **Arithmetic coding** fixes this by encoding the whole message as one number: it narrows an interval in $[0, 1)$ by the probability of each symbol in turn and outputs about $-\log_2p(\text{message}) + 2$ bits in total. It works with any sequential probability model, including one that changes as it reads.
:::

## Compression is prediction

Arithmetic coding makes the link between modelling and compression exact: a model that assigns probability $q(x_t\mid x_{<t})$ to each symbol compresses a message to about $\sum_t-\log_2q(x_t\mid x_{<t})$ bits, which is the model's cross-entropy loss on that message measured in bits. Every improvement in a language model's loss is an improvement in a compressor, and vice versa. Delétang et al. (2023) showed that large language models, used this way, compress images and audio better than PNG and FLAC, despite being trained only on text. The *minimum description length* principle turns this into a philosophy of learning: the best model is the one that gives the shortest total description of the data and the model.

:::check A model assigns probability $1/8$ to each of the 4 characters of a message, and $1/2$ to the end-of-message symbol. About how many bits does arithmetic coding need?
About $4\times3 + 1 = 13$ bits, plus a constant overhead of about 2 bits. Each character costs $-\log_2(1/8) = 3$ bits.
:::

## Tokenisation as compression: byte-pair encoding

Language models don't read characters; they read **tokens** produced by a tokeniser, and the most common algorithm is **byte-pair encoding** (BPE). It began as a data compression algorithm (Gage, 1994) and was adapted for neural machine translation by Sennrich, Haddow and Birch (2016):

1. Start with each word as a sequence of characters, plus an end-of-word marker.
2. Count every adjacent pair of symbols across the corpus, weighted by word frequency.
3. Merge the most frequent pair into a new symbol, everywhere, and record the merge.
4. Repeat until the vocabulary reaches the desired size.

To tokenise new text, apply the recorded merges in order. Frequent words become single tokens, and rare words are spelled out of common pieces, so there are no unknown words. GPT-2 and its successors run BPE on bytes rather than characters, so any string at all can be encoded.

:::example The first merges on a toy corpus
On Sennrich et al.'s example (low ×5, lower ×2, newest ×6, widest ×3), the pairs (e, s), (s, t) and (t, end) each occur 9 times. Breaking ties alphabetically, BPE merges e+s, then es+t, then est+end, giving the suffix token `est</w>`. Then l+o and lo+w (7 times each) build low. The unseen word lowest is then tokenised as `low` + `est</w>`: the model can understand a word it never saw, from its parts.
:::

Tokenisation has real consequences. Numbers split into arbitrary chunks make arithmetic harder for models. Languages under-represented in the tokeniser's training data need several times more tokens for the same content, so they cost more and fit less into the context window. And a model cannot easily count letters in a word it sees as one token.

## In the lab

You will implement Huffman coding (checked for optimality against every possible set of prefix-code lengths on small alphabets, and against the bound $H\le L < H + 1$), a decoder, and BPE training and application, reproducing Sennrich et al.'s first merges.
