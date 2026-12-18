## Mapping sequences to sequences

Translation, summarisation, speech recognition and question answering all map an input sequence to an output sequence of different length. **Sequence-to-sequence** models (Sutskever, Vinyals and Le, 2014; Cho et al., 2014) solve this with two networks. An **encoder** RNN reads the source and compresses it into its final hidden state; a **decoder** RNN, initialised with that state, generates the target one token at a time, each conditioned on the tokens before it:
$$p(y\mid x) = \prod_{t=1}^{|y|}p(y_t\mid y_{<t}, x).$$
Trained end to end on sentence pairs, a deep LSTM seq2seq model matched phrase-based statistical translation systems that had taken decades of engineering. Sutskever et al. found one odd trick that helped a lot: reversing the source sentence, so the first source words sat close to the first target words.

## Training: teacher forcing

During training, the decoder is fed the **gold** previous token at every step rather than its own prediction (**teacher forcing**), and the loss is the sum of per-token cross-entropies. This makes training parallel across target positions in principle, stable, and efficient. The cost is **exposure bias**: at test time the model conditions on its own, possibly wrong, outputs, a situation it never saw in training, and errors can compound.

## Attention

That reversing trick hinted at the real problem: the whole source had to pass through one fixed-size vector. Quality dropped on long sentences. Bahdanau, Cho and Bengio (2015) let the decoder look back at all encoder states. At each decoder step $t$, with decoder state $s_t$ and encoder states $h_1, \ldots, h_n$:
$$e_{tj} = v^\top\tanh(W s_t + U h_j),\qquad\alpha_{tj} = \frac{e^{e_{tj}}}{\sum_ke^{e_{tk}}},\qquad c_t = \sum_j\alpha_{tj}h_j.$$
The **context vector** $c_t$ is a weighted average of the source states, recomputed for every output token, and it joins $s_t$ in predicting $y_t$. The weights $\alpha_{tj}$ are a soft, differentiable **alignment**, learned without supervision, and plotting them shows them tracking word correspondences, including reorderings such as French adjective–noun order. Luong et al. (2015) simplified the score to a dot product, $s_t^\top h_j$, which leads directly to the scaled dot-product attention of the transformer.

:::check In attention, what plays the roles of "query", "keys" and "values"?
The decoder state $s_t$ is the query; the encoder states are both the keys (compared with the query to produce weights) and the values (averaged with those weights). The transformer separates keys from values with different learned projections, and lets every position query every other: self-attention.
:::

## Decoding

At test time we want $\arg\max_yp(y\mid x)$, a search over exponentially many sequences. **Greedy decoding** takes the most probable token at each step; it is fast but can commit early to a prefix that leads nowhere good. **Beam search** keeps the $B$ highest-scoring partial hypotheses at each step, expands each by every possible token, and keeps the best $B$ of the results, setting aside hypotheses that emit end-of-sequence. Typical widths are 4 to 10.

:::pitfall Length bias, and the beam search curse
Every extra token multiplies in a probability below 1, so unnormalised scores favour short outputs (the proof exercise). Normalise by length, $\log p(y)/|y|^\alpha$ with $\alpha$ around 0.6 to 1, or GNMT's $((5 + |y|)/6)^\alpha$. And wider is not always better: translation quality often *drops* for very large beams (Koehn and Knowles, 2017), and Stahlberg and Byrne (2019) found that exact search often returns the empty translation. The model's mode is not the best translation, a mismatch that returns, sharply, in module 6.
:::

## Evaluation: BLEU

Human evaluation is the gold standard and is slow. **BLEU** (Papineni et al., 2002) compares a candidate with one or more references through modified $n$-gram precision: for each $n$ from 1 to 4, the fraction of candidate $n$-grams that appear in a reference, with counts **clipped** at the maximum count in any reference (so "the the the the" doesn't score perfectly against "the cat"). BLEU combines the four precisions with a geometric mean and multiplies by a **brevity penalty** $\min(1, e^{1 - r/c})$ for candidates shorter than the references:
$$\text{BLEU} = \text{BP}\cdot\exp\Big(\tfrac14\sum_{n=1}^4\log p_n\Big).$$
BLEU is computed over a whole corpus, summing counts before dividing; averaging sentence-level BLEU gives a different, noisier number.

:::example Report BLEU properly
BLEU depends on tokenisation, casing and the reference set, and differences between papers of a point or two were often just preprocessing (Post, 2018). Use **sacreBLEU**, which standardises all of this and prints a signature string, and report confidence intervals with paired bootstrap resampling (DE 201). Metrics based on characters (chrF) or learned from human judgements (COMET) correlate better with humans and are now reported alongside BLEU.
:::

## Why this module matters

Seq2seq with attention was the bridge between the recurrent era and today. The encoder–decoder structure survives in T5 and Whisper; attention became the transformer's only mechanism; beam search and its pathologies inform every discussion of decoding; and the evaluation problem, how to score free text automatically, has only grown harder with large language models.

## In the lab

You will implement Bahdanau attention, greedy decoding and beam search with length normalisation (on a model built so that greedy fails and beam succeeds), and corpus-level BLEU with clipping, multiple references and the brevity penalty, checked against hand-computed values.
