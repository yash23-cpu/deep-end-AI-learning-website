import sys; sys.path.insert(0,'/tmp/gen')
from common import *
LABDIR[0]='/tmp/nlplab'
SLP="https://web.stanford.edu/~jurafsky/slp3/"
N224="https://web.stanford.edu/class/cs224n/"
mods=[]
mods.append(r'''{id:"nlp1",title:"Word meaning: distributional semantics and word vectors",
brief:md`x`,
'''+reads(
rd(150,"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, chapter on vector semantics and embeddings",SLP,True),
rd(45,"Mikolov, Sutskever, Chen, Corrado and Dean, Distributed Representations of Words and Phrases and their Compositionality (2013)","https://arxiv.org/abs/1310.4546",True),
rd(45,"Levy and Goldberg, Neural Word Embedding as Implicit Matrix Factorization (2014)","https://papers.nips.cc/paper/2014/hash/feab05aa91085b7a8012516bc3533958-Abstract.html",True),
rd(45,"Pennington, Socher and Manning, GloVe: Global Vectors for Word Representation (2014)","https://aclanthology.org/D14-1162/",False),
rd(30,"Bolukbasi et al., Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings (2016)","https://arxiv.org/abs/1607.06520",False))+r'''ex:[
{t:"num",q:md`A word and a context co-occur with probability 0.01; the word alone has probability 0.05 and the context 0.1. What is their PMI in nats? (4 decimal places)`,a:0.693147,tol:2e-4,why:md`$\ln\frac{0.01}{0.05\times0.1} = \ln2$: they co-occur twice as often as independence predicts.`},
{t:"num",q:md`word2vec raises unigram probabilities to the power 0.75 before sampling negatives. With two words of probability 0.9 and 0.1, what is the rare word's negative-sampling probability? (4 decimal places)`,a:0.16139,tol:2e-4,why:md`$0.1^{0.75}/(0.9^{0.75} + 0.1^{0.75})\approx0.1614$. The power flattens the distribution so rare words are sampled more often than their frequency.`},
{t:"num",q:md`What is the cosine similarity of $(1, 2, 2)$ and $(2, 1, 2)$? (4 decimal places)`,a:0.888889,tol:2e-4,why:md`$8/(3\times3) = 8/9$.`},
{t:"mc",q:md`What is the distributional hypothesis?`,o:["Words that occur in similar contexts tend to have similar meanings","Word frequencies follow a power law","Every word has a fixed set of senses listed in a dictionary","The meaning of a sentence is the sum of its word meanings"],a:0,why:md`Harris (1954) and Firth (1957): "You shall know a word by the company it keeps." Every embedding method, and every language model, operationalises it.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Skip-gram with negative sampling implicitly factorises a shifted PMI matrix","word2vec gives each word type one vector, whatever its context","Vector-arithmetic analogies such as king − man + woman are solved almost perfectly by embeddings","Embeddings trained on web text can encode social biases present in the text","GloVe fits the logarithm of co-occurrence counts by weighted least squares"],a:[0,1,3,4],why:md`Analogy accuracy is far from perfect, and the standard evaluation excludes the input words, which flatters it. One vector per type means "bank" gets one vector for both river and money senses, which contextual models (module 5) fix.`},
{t:"proof",q:md`In skip-gram with $k$ negative samples drawn from $P_n(c) = \#(c)/|D|$, the expected objective for a word–context pair is $\#(w, c)\log\sigma(x) + k\frac{\#(w)\#(c)}{|D|}\log\sigma(-x)$, where $x = u_c^\top v_w$. Assuming $x$ can be chosen freely for each pair, prove that the optimum is $x = \operatorname{PMI}(w, c) - \log k$.`,sol:md`Let $a = \#(w, c)$ and $b = k\#(w)\#(c)/|D|$. Using $\frac{d}{dx}\log\sigma(x) = 1 - \sigma(x) = \sigma(-x)$ and $\frac{d}{dx}\log\sigma(-x) = -\sigma(x)$, the derivative of $a\log\sigma(x) + b\log\sigma(-x)$ is
$$a\sigma(-x) - b\sigma(x).$$
Setting it to zero: $a\sigma(-x) = b\sigma(x)$, so $e^x = \sigma(x)/\sigma(-x) = a/b$, giving
$$x = \log\frac{\#(w, c)|D|}{\#(w)\#(c)} - \log k = \operatorname{PMI}(w, c) - \log k.$$
The objective is concave in $x$ (both log-sigmoid terms are concave), so this is the maximum. So SGNS embeddings are a low-rank factorisation of the shifted PMI matrix, which is why the count-based PPMI-SVD method of the lab behaves so similarly (Levy and Goldberg, 2014). ∎`}
],
'''+lab("Lab: PPMI, SVD embeddings, skip-gram with negative sampling and analogies",r'''1. \`cooccurrence(tokens, vocab, window)\`: symmetric counts of words within \`window\` positions of each other.
2. \`ppmi(C)\`: positive pointwise mutual information, with zero counts giving 0.
3. \`svd_embeddings(M, k)\`: $U_k\sqrt{S_k}$ from the SVD of \`M\`.
4. \`sig(z)\` and \`sgns_loss_grad(v, u_pos, U_neg)\`: the skip-gram negative-sampling loss $-\log\sigma(u_+^\top v) - \sum_j\log\sigma(-u_j^\top v)$ for one centre vector \`v\`, its true context vector and the rows of \`U_neg\`, with gradients for all three.
5. \`train_sgns(pairs, V, d, k, lr, epochs, seed, noise)\`: SGD over shuffled (centre, context) index pairs, drawing \`k\` negatives per pair from \`noise\` with \`np.random.default_rng(seed)\`. Input vectors start $\mathcal N(0, 0.1^2)$, output vectors at zero. Return \`(W_in, W_out)\`.
6. \`cosine_sim(E)\` and \`analogy(E, vocab, a, b, c)\`: the word closest in cosine to $b - a + c$ (normalised vectors), excluding \`a\`, \`b\` and \`c\`.''',"nlp1_sol.py","nlp1_test.py")+r'''},''')
mods.append(r'''{id:"nlp2",title:"Recurrent networks, backpropagation through time and LSTMs",
brief:md`x`,
'''+reads(
rd(150,"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, chapter on RNNs and LSTMs",SLP,True),
rd(30,"Olah, Understanding LSTM Networks (2015)","https://colah.github.io/posts/2015-08-Understanding-LSTMs/",True),
rd(45,"Pascanu, Mikolov and Bengio, On the difficulty of training recurrent neural networks (2013)","https://arxiv.org/abs/1211.5063",True),
rd(30,"Karpathy, The Unreasonable Effectiveness of Recurrent Neural Networks (2015)","https://karpathy.github.io/2015/05/21/rnn-effectiveness/",False),
rd(60,"Hochreiter and Schmidhuber, Long Short-Term Memory (1997)","https://doi.org/10.1162/neco.1997.9.8.1735",False))+r'''ex:[
{t:"num",q:md`How many parameters does a vanilla RNN layer with input size 100 and hidden size 256 have (input weights, recurrent weights and bias)?`,a:91392,tol:0,why:md`$100\cdot256 + 256\cdot256 + 256 = 91{,}392$.`},
{t:"num",q:md`How many parameters does an LSTM layer with input size 100 and hidden size 256 have (one bias per gate)?`,a:365568,tol:0,why:md`Four gates, each the size of a vanilla RNN layer: $4\times91{,}392$.`},
{t:"num",q:md`A gradient passes back through 50 time steps, and each step's Jacobian shrinks it by a factor of 0.9. What fraction survives? (4 significant figures)`,a:0.005154,tol:5e-5,why:md`$0.9^{50}\approx0.0052$. Over 200 steps it would be about $7\times10^{-10}$.`},
{t:"mc",q:md`Why does an LSTM suffer much less from vanishing gradients than a vanilla RNN?`,o:[md`Its cell state is updated additively, $c_t = f_t\odot c_{t-1} + i_t\odot g_t$, so the gradient along the cell path is scaled by the forget gate, which can stay near 1`,"It uses ReLU activations","It has more parameters","It processes the sequence backwards"],a:0,why:md`Hochreiter and Schmidhuber's "constant error carousel": no repeated matrix multiplication or squashing on the cell path. The same idea reappears in residual connections.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Backpropagation through time needs memory proportional to the sequence length","Truncated BPTT limits how far back the gradient can carry credit","Gradient clipping addresses exploding gradients, not vanishing ones","RNNs process the positions of a training sequence in parallel","A GRU has fewer gates than an LSTM"],a:[0,1,2,4],why:md`An RNN's hidden state at step $t$ depends on step $t - 1$, so training is sequential in time. This is the bottleneck transformers removed (DE 404).`},
{t:"proof",q:md`For the linear RNN $h_t = Wh_{t-1} + Ux_t$, prove that $\partial h_T/\partial h_t = W^{T-t}$. Deduce that if $\|W\|_2 = \rho < 1$ the gradient norm is at most $\rho^{T-t}$, and that if $W$ is symmetric with an eigenvalue $\lambda > 1$, some gradient component grows like $\lambda^{T-t}$.`,sol:md`Since $h_s$ depends on $h_{s-1}$ only through $Wh_{s-1}$, $\partial h_s/\partial h_{s-1} = W$, and by the chain rule $\partial h_T/\partial h_t = \prod_{s=t+1}^TW = W^{T-t}$.

For the spectral norm, submultiplicativity gives $\|W^{T-t}\|_2\le\|W\|_2^{T-t} = \rho^{T-t}$, which vanishes exponentially.

If $W$ is symmetric with eigenvector $q$ for eigenvalue $\lambda > 1$, then $W^{T-t}q = \lambda^{T-t}q$, so an upstream gradient with a component along $q$ is amplified by $\lambda^{T-t}$. With a nonlinearity, the Jacobian becomes $\operatorname{diag}(\phi'(\cdot))W$ at each step; for tanh, $|\phi'|\le1$, so the vanishing bound still applies (Pascanu et al., 2013). ∎`}
],
'''+lab("Lab: an RNN with backpropagation through time, an LSTM cell and gradient clipping",r'''1. \`rnn_forward(xs, h0, Wx, Wh, b)\`: $h_t = \tanh(x_tW_x + h_{t-1}W_h + b)$ for a single sequence \`xs\` of shape \`(T, D)\`. Return all hidden states as a \`(T, H)\` array.
2. \`rnn_bptt(xs, hs, h0, Wx, Wh, dhs)\`: given \`dhs[t]\` $= \partial L/\partial h_t$ from the loss directly, return \`(dWx, dWh, db, dh0)\`, accumulating the gradient flowing back through time.
3. \`sigmoid(z)\` and \`lstm_step(x, h, c, W, b)\`: \`W\` has shape \`(D + H, 4H)\` acting on the concatenation of \`x\` and \`h\`; the four blocks of the pre-activation are, in order, the input gate, forget gate, output gate and candidate. Return \`(h_new, c_new)\`.
4. \`clip_grad_norm(grads, max_norm)\`: rescale a list of arrays so their combined norm is at most \`max_norm\`. Return \`(clipped, total_norm_before)\`.

The tests check BPTT against finite differences, then use it to show gradients vanishing through 60 steps, and show an LSTM holding a value for 100 steps.''',"nlp2_sol.py","nlp2_test.py")+r'''},''')
mods.append(r'''{id:"nlp3",title:"Sequence-to-sequence models, attention and decoding",
brief:md`x`,
'''+reads(
rd(45,"Sutskever, Vinyals and Le, Sequence to Sequence Learning with Neural Networks (2014)","https://arxiv.org/abs/1409.3215",True),
rd(45,"Bahdanau, Cho and Bengio, Neural Machine Translation by Jointly Learning to Align and Translate (2015)","https://arxiv.org/abs/1409.0473",True),
rd(45,"Papineni, Roukos, Ward and Zhu, BLEU: a Method for Automatic Evaluation of Machine Translation (2002)","https://aclanthology.org/P02-1040/",True),
rd(20,"Post, A Call for Clarity in Reporting BLEU Scores (2018)","https://aclanthology.org/W18-6319/",False),
rd(120,"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, chapter on machine translation",SLP,False))+r'''ex:[
{t:"num",q:md`A candidate translation has 18 tokens and its reference has 20. What is BLEU's brevity penalty? (4 decimal places)`,a:0.894839,tol:2e-4,why:md`$\exp(1 - 20/18) = e^{-1/9}\approx0.8948$.`},
{t:"num",q:md`Beam search with width 4 over a vocabulary of 32,000 tokens. How many candidate extensions are scored at each step, before pruning?`,a:128000,tol:0,why:md`$4\times32{,}000$. In practice each beam's top candidates are found with a partial sort.`},
{t:"num",q:md`What is the clipped (modified) unigram precision of the candidate "the the the the" against the reference "the cat"?`,a:0.25,tol:1e-9,why:md`"the" appears once in the reference, so only one of the four candidate tokens counts. Without clipping the precision would be a meaningless 1.`},
{t:"mc",q:md`What problem did Bahdanau et al.'s attention solve in sequence-to-sequence models?`,o:["The encoder had to squeeze the whole source sentence into one fixed-size vector, and quality fell on long sentences","Training was too slow on GPUs","The decoder could not produce rare words","The models could not be trained end to end"],a:0,why:md`Attention lets the decoder consult every encoder state at every step, with learned weights that turned out to resemble word alignments.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Beam search is guaranteed to find the highest-probability output","Teacher forcing feeds the ground-truth previous token to the decoder during training","Exposure bias is the mismatch between training on gold prefixes and generating from the model's own prefixes","Without length normalisation, beam search favours short outputs","BLEU correlates perfectly with human judgements of translation quality"],a:[1,2,3],why:md`Beam search is a heuristic; exact search is intractable, and Stahlberg and Byrne (2019) found the exact mode of NMT models is often the empty string. BLEU correlates only moderately with human judgement at the sentence level.`},
{t:"proof",q:md`For an autoregressive model, prove that $\log p(y_{1:t+1}\mid x)\le\log p(y_{1:t}\mid x)$ for every extension, and explain why this biases unnormalised beam search toward short outputs.`,sol:md`By the chain rule of probability, $\log p(y_{1:t+1}\mid x) = \log p(y_{1:t}\mid x) + \log p(y_{t+1}\mid y_{1:t}, x)$, and the last term is at most 0 because a probability is at most 1. So every additional token can only lower the score.

In beam search, a hypothesis that emits end-of-sequence early stops accumulating negative terms, while longer hypotheses keep paying, so short outputs win unless the model is very confident about every later token. Dividing by length (or GNMT's $((5 + |y|)/6)^\alpha$) compares average per-token log-probabilities instead. ∎`}
],
'''+lab("Lab: additive attention, greedy and beam search, and BLEU",r'''1. \`additive_attention(s, Hs, Wa, Ua, va)\`: Bahdanau attention for decoder state \`s\` over encoder states \`Hs\` (rows): scores $v_a^\top\tanh(W_a^\top s + U_a^\top h_j)$, computed as \`np.tanh(s @ Wa + Hs @ Ua) @ va\`. Return \`(context, weights)\`.
2. \`greedy_decode(logprob_fn, bos, eos, max_len)\`: \`logprob_fn(prefix_tuple)\` returns an array of next-token log-probabilities. Return \`(sequence, total_logprob)\`, with the sequence starting at \`bos\`.
3. \`beam_search(logprob_fn, bos, eos, beam, max_len, alpha=0.0)\`: keep the \`beam\` best unfinished hypotheses at each step; set finished ones aside. Choose the finished hypothesis with the best score divided by $(\text{length})^\alpha$, where length counts generated tokens (including \`eos\`). Return \`(sequence, total_logprob)\`.
4. \`ngrams(tokens, n)\` as a \`Counter\`, and \`corpus_bleu(cands, refs, max_n=4)\`: corpus-level BLEU with counts clipped by the maximum count in any reference, uniform weights, and the brevity penalty using, for each sentence, the reference length closest to the candidate's (shorter on ties). Return 0 if any n-gram precision is zero.''',"nlp3_sol.py","nlp3_test.py")+r'''},''')
mods.append(r'''{id:"nlp4",title:"Linguistic structure: syntax and parsing",
brief:md`x`,
'''+reads(
rd(150,"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, chapters on constituency grammars, constituency parsing and dependency parsing",SLP,True),
rd(45,"Chen and Manning, A Fast and Accurate Dependency Parser using Neural Networks (2014)","https://aclanthology.org/D14-1082/",True),
rd(45,"Hewitt and Manning, A Structural Probe for Finding Syntax in Word Representations (2019)","https://aclanthology.org/N19-1419/",True),
rd(60,"Nivre, Algorithms for Deterministic Incremental Dependency Parsing (2008)","https://aclanthology.org/J08-4003/",False),
rd(30,"Linzen, Dupoux and Goldberg, Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies (2016)","https://arxiv.org/abs/1611.01368",False))+r'''ex:[
{t:"num",q:md`How many distinct binary-branching trees have 6 leaves (words) in a fixed order?`,a:42,tol:0,why:md`The Catalan number $C_5 = 42$. The count grows like $4^n$, which is why parsers need dynamic programming.`},
{t:"num",q:md`CKY considers every split point $k$ of every span $(i, j)$ with $0\le i < k < j\le n$. How many such triples are there for a 10-word sentence?`,a:165,tol:0,why:md`$\binom{11}{3} = 165$. In general $\binom{n+1}{3}$, which is $\Theta(n^3)$.`},
{t:"num",q:md`How many transitions does the arc-standard system take to parse a 15-word sentence?`,a:30,tol:0,why:md`Exactly $2n$: every word is shifted once and receives its head through exactly one arc transition.`},
{t:"mc",q:md`What makes a dependency tree projective?`,o:["No two arcs cross when drawn above the sentence","Every word has exactly one head","The root is the first word","Every arc points to the right"],a:0,why:md`Every dependency tree has one head per word. Projectivity is the extra no-crossing condition; non-projective trees are common in languages with freer word order, such as Czech or Dutch.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A PCFG applies the same rule probability regardless of where the rule is used","CKY requires the grammar in Chomsky normal form (or a binarised equivalent)","Greedy transition-based parsers run in linear time","The arc-standard system can produce non-projective trees","The inside algorithm computes a sentence's total probability, summing over all its parses"],a:[0,1,2,4],why:md`Arc-standard only builds projective trees; arc-eager or swap-based systems, or graph-based parsers, handle non-projectivity.`},
{t:"proof",q:md`Prove that the arc-standard system (SHIFT, LEFT-ARC, RIGHT-ARC, starting with only the root on the stack and all $n$ words in the buffer, ending with only the root on the stack and an empty buffer) uses exactly $2n$ transitions.`,sol:md`Each SHIFT moves one word from the buffer to the stack, and the buffer starts with $n$ words and ends empty, so there are exactly $n$ SHIFTs.

Each arc transition (LEFT or RIGHT) removes exactly one word from the stack and gives it its head. The stack starts with only the root, receives $n$ words by SHIFT, and ends with only the root, so exactly $n$ words are removed, one per arc transition. That is $n$ arc transitions, and $2n$ in total. Each transition is $O(1)$, so a greedy classifier-driven parser runs in linear time (Chen and Manning, 2014). ∎`}
],
'''+lab("Lab: CKY, the inside algorithm and an arc-standard oracle",r'''Grammars are in Chomsky normal form: \`lexical\` maps \`(A, word)\` to $P(A\to\text{word})$ and \`binary\` maps \`(A, B, C)\` to $P(A\to B\,C)$.

1. \`cky(words, lexical, binary, start="S")\`: Viterbi CKY. Return \`(best_logprob, tree)\` with trees as nested tuples \`(A, left, right)\` or \`(A, word)\`, or \`(-inf, None)\` if there is no parse.
2. \`inside(words, lexical, binary, start="S")\`: the total probability of the sentence.
3. \`is_projective(heads)\`: \`heads[i]\` is the head of word \`i + 1\` (words are numbered from 1, the root is 0).
4. \`arc_standard_oracle(heads)\`: for a projective tree, the transition sequence (\`"SHIFT"\`, \`"LEFT"\`, \`"RIGHT"\`) that builds it. LEFT makes the top of the stack the head of the item below it; RIGHT makes the item below the head of the top. Only do RIGHT once the top has collected all its dependents.
5. \`apply_transitions(n, transitions)\`: replay a sequence and return the heads.
6. \`uas(pred, gold)\`: the unlabelled attachment score.''',"nlp4_sol.py","nlp4_test.py",pkgs=())+r'''},''')
mods.append(r'''{id:"nlp5",title:"Pretrained language models and transfer learning",
brief:md`x`,
'''+reads(
rd(45,"Bengio, Ducharme, Vincent and Jauvin, A Neural Probabilistic Language Model (2003)","https://www.jmlr.org/papers/v3/bengio03a.html",True),
rd(60,"Devlin, Chang, Lee and Toutanova, BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (2019)","https://arxiv.org/abs/1810.04805",True),
rd(45,"Radford et al., Language Models are Unsupervised Multitask Learners (GPT-2, 2019)","https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf",True),
rd(60,"Brown et al., Language Models are Few-Shot Learners (GPT-3, 2020), sections 1–3","https://arxiv.org/abs/2005.14165",True),
rd(60,"Raffel et al., Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5, 2020)","https://arxiv.org/abs/1910.10683",False),
rd(30,"Peters et al., Deep contextualized word representations (ELMo, 2018)","https://arxiv.org/abs/1802.05365",False))+r'''ex:[
{t:"num",q:md`BERT selects 15% of a 512-token sequence for prediction, and replaces 80% of those with [MASK]. How many [MASK] tokens does a sequence contain on average?`,a:61.44,tol:1e-6,why:md`$512\times0.15\times0.8 = 61.44$. Another 7.68 tokens are replaced at random and 7.68 left unchanged.`},
{t:"num",q:md`A language model's average loss is 2.0 nats per token. What is its perplexity? (4 decimal places)`,a:7.389056,tol:2e-4,why:md`$e^{2}\approx7.389$: on average the model is as uncertain as a uniform choice among about 7.4 tokens.`},
{t:"num",q:md`A causal attention mask over 1,024 tokens allows how many (query, key) pairs, including each token attending to itself?`,a:524800,tol:0,why:md`$1024\cdot1025/2 = 524{,}800$, just over half of the $1024^2$ pairs.`},
{t:"mc",q:md`Why does BERT replace 10% of the selected tokens with random tokens and leave 10% unchanged, instead of always using [MASK]?`,o:["[MASK] never appears during fine-tuning, so the model must also learn to represent real tokens at the positions it predicts","To make pre-training faster","To prevent overfitting to the vocabulary","Because the tokenizer cannot handle too many [MASK] tokens"],a:0,why:md`If every predicted position were [MASK], the model could ignore the representations of real tokens there; mixing in random and unchanged tokens reduces the pre-train/fine-tune mismatch.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["ELMo produced contextual word vectors from bidirectional LSTM language models","BERT is naturally suited to left-to-right text generation","T5 casts every task as mapping input text to output text","GPT-3 showed that a large language model can perform new tasks from a few examples in its prompt","A masked language model computes its loss on about 15% of positions, a causal one on every position"],a:[0,2,3,4],why:md`BERT's bidirectional attention sees both sides of each position, so it has no left-to-right factorisation to sample from. Decoder-only causal models came to dominate partly because they both generate and use every token for training.`},
{t:"proof",q:md`Let $q$ be a model and $p$ the true next-token distribution. Prove that the expected per-token cross-entropy $H(p, q) = -\sum_xp(x)\log q(x)$ is at least the entropy $H(p)$, with equality iff $q = p$. Deduce that a model's perplexity on a stationary source is at least $e^{h}$, where $h$ is the source's entropy rate, and that a uniform model over $V$ tokens has perplexity $V$.`,sol:md`$H(p, q) - H(p) = \sum_xp(x)\log\frac{p(x)}{q(x)} = D_{\mathrm{KL}}(p\,\|\,q)\ge0$ by Gibbs' inequality (DE 204), with equality iff $q = p$.

Applying this to each conditional next-token distribution and averaging over positions, the model's average cross-entropy is at least the average conditional entropy of the source, which converges to the entropy rate $h$. Exponentiating (a monotone map), perplexity $= e^{\text{cross-entropy}}\ge e^h$.

A uniform model assigns $q(x) = 1/V$, so its cross-entropy is $\log V$ for any source, and its perplexity is $V$. The lab trains a model on a source with known entropy rate and checks that it gets close to this floor. ∎`}
],
'''+lab("Lab: BERT masking, attention masks, pooling, perplexity and a neural language model",r'''1. \`mlm_mask(tokens, rng, mask_id, vocab_size, p=0.15)\`: select positions with probability \`p\`; of those, 80% become \`mask_id\`, 10% a uniformly random token, 10% unchanged. Return \`(inputs, labels)\` with label \`-100\` at unselected positions.
2. \`attention_mask(lengths, n, causal)\`: an additive mask of shape \`(batch, n, n)\`, 0 where query $i$ may attend to key $j$ and $-\infty$ elsewhere: keys beyond the sequence's length are padding, and with \`causal\` keys after the query are hidden too.
3. \`masked_mean_pool(H, lengths)\` and \`perplexity(token_logprobs)\`.
4. \`make_windows(ids, k)\`: inputs of the \`k\` previous tokens and their targets.
5. A Bengio-style neural language model: \`init_lm(V, k, d, h, seed)\` returns a dict with embeddings \`E\` $(V\times d)$, \`W1\` $(kd\times h)$, \`b1\`, \`W2\` $(h\times V)$ and \`b2\`, with $\mathcal N(0, 0.1^2)$ embeddings, $\mathcal N(0, 1/(kd))$ and $\mathcal N(0, 1/h)$ weights and zero biases; \`lm_loss_grad(P, X, y)\` concatenates the \`k\` context embeddings, applies a tanh hidden layer and a softmax, and returns the mean cross-entropy and gradients for every parameter; \`train_lm(ids, V, k, d, h, steps, lr, seed)\` trains it with full-batch Adam.

The final test samples text from a second-order Markov source and requires your model to come within 0.1 nats of its entropy rate.''',"nlp5_sol.py","nlp5_test.py")+r'''},''')
mods.append(r'''{id:"nlp6",title:"Generating and evaluating text",
brief:md`x`,
'''+reads(
rd(45,"Holtzman, Buys, Du, Forbes and Choi, The Curious Case of Neural Text Degeneration (2020)","https://arxiv.org/abs/1904.09751",True),
rd(45,"Chen et al., Evaluating Large Language Models Trained on Code (Codex, 2021), sections 1–2","https://arxiv.org/abs/2107.03374",True),
rd(45,"Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (2023)","https://arxiv.org/abs/2306.05685",True),
rd(20,"Lin, ROUGE: A Package for Automatic Evaluation of Summaries (2004)","https://aclanthology.org/W04-1013/",False),
rd(60,"Liang et al., Holistic Evaluation of Language Models (HELM, 2022), sections 1–3","https://arxiv.org/abs/2211.09110",False))+r'''ex:[
{t:"num",q:md`A model produces 200 samples for a coding problem and 50 pass the tests. What is the unbiased estimate of pass@1?`,a:0.25,tol:1e-9,why:md`For $k = 1$ the estimator reduces to $c/n$.`},
{t:"num",q:md`With $n = 5$ samples of which $c = 2$ are correct, what is the unbiased pass@2 estimate?`,a:0.7,tol:1e-9,why:md`$1 - \binom32/\binom52 = 1 - 3/10$.`},
{t:"num",q:md`What is the entropy, in nats, of the next-token distribution $(0.5, 0.25, 0.25)$? (4 decimal places)`,a:1.039721,tol:2e-4,why:md`$-(0.5\ln0.5 + 2\times0.25\ln0.25) = 1.5\ln2\approx1.0397$.`},
{t:"mc",q:md`Why does maximisation-based decoding (greedy or beam search) produce bland, repetitive text from a good language model?`,o:["Human text is not the most probable text; high-likelihood continuations favour repetition and generic phrases, which then reinforce themselves","The model's probabilities are miscalibrated toward rare tokens","Beam search samples too randomly","Language models cannot represent repetition"],a:0,why:md`Holtzman et al. showed that human text has much lower likelihood under the model than maximisation-decoded text, and that once a phrase repeats, the model assigns ever higher probability to repeating it again.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Sampling at temperature approaching 0 approaches greedy decoding","Nucleus sampling adapts the number of candidate tokens to the shape of the distribution","Lower perplexity always means better performance on downstream tasks","Contamination of test sets in pre-training data can inflate benchmark scores","LLM judges show biases toward particular answer positions and toward longer answers"],a:[0,1,3,4],why:md`Perplexity is measured on the training distribution; it predicts downstream ability only loosely, and not at all across tokenizers.`},
{t:"proof",q:md`$n$ samples are drawn independently, each correct with probability $p$, and $C$ of them are correct. Prove that $\hat\pi = 1 - \binom{n - C}k/\binom nk$ is an unbiased estimator of pass@k $= 1 - (1 - p)^k$, for $k\le n$.`,sol:md`$\binom{n - C}k/\binom nk$ is the probability, given the $n$ samples, that a uniformly random $k$-subset of them contains no correct sample. Taking expectations over the samples, $\mathbb E[\binom{n - C}k/\binom nk]$ is the probability that $k$ samples, chosen at random without replacement from $n$ i.i.d. samples, are all incorrect.

But any fixed $k$ of the $n$ samples are themselves i.i.d. with success probability $p$, and choosing which $k$ independently of their values doesn't change that. So the probability that all are incorrect is $(1 - p)^k$, and $\mathbb E[\hat\pi] = 1 - (1 - p)^k$.

The naive estimate $1 - (1 - C/n)^k$ is biased downward, because $x\mapsto(1 - x)^k$ is convex (Jensen). That is why Chen et al. (2021) introduced this estimator. ∎`}
],
'''+lab("Lab: temperature, top-k and nucleus sampling, ROUGE-L, diversity and pass@k",r'''1. \`softmax(z)\` (ignoring \`-inf\` entries when subtracting the maximum) and \`temperature_probs(logits, T)\`.
2. \`top_k_filter(logits, k)\` and \`top_p_filter(logits, p)\`: set the excluded logits to \`-inf\`. Nucleus filtering keeps the smallest set of most probable tokens whose total probability reaches \`p\`.
3. \`sample_token(logits, rng, T=1.0, k=None, p=None)\`: apply temperature, then top-k, then top-p, and sample with \`rng.choice\`.
4. \`entropy(probs)\` in nats.
5. \`lcs_len(a, b)\` by dynamic programming and \`rouge_l(cand, ref)\`, the F-measure of LCS precision and recall.
6. \`distinct_n(texts, n)\`: distinct n-grams divided by total n-grams across all texts.
7. \`pass_at_k(n, c, k)\`: the unbiased estimator of Chen et al. (2021).''',"nlp6_sol.py","nlp6_test.py")+r'''},''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`How many parameters does an LSTM layer with input size 50 and hidden size 100 have?`,a:60400,tol:0,why:md`$4\times(100\cdot150 + 100) = 60{,}400$.`},
{t:"num",q:md`A word–context pair has joint probability 0.02, and the marginals are 0.1 and 0.05. What is its PMI in nats? (4 decimal places)`,a:1.386294,tol:2e-4,why:md`$\ln(0.02/0.005) = \ln4$.`},
{t:"num",q:md`What is the BLEU-2 score of the candidate "a cat" against the single reference "a cat sat"? (4 decimal places)`,a:0.606531,tol:2e-4,why:md`Both precisions are 1, and the brevity penalty is $\exp(1 - 3/2) = e^{-0.5}\approx0.6065$.`},
{t:"num",q:md`What is the perplexity of a uniform model over a 50,000-token vocabulary?`,a:50000,tol:0,why:md`Cross-entropy $\ln50000$, so perplexity $50{,}000$.`},
{t:"num",q:md`How many binary-branching trees have 5 leaves in a fixed order?`,a:14,tol:0,why:md`The Catalan number $C_4 = 14$.`},
{t:"mc",q:md`What is exposure bias?`,o:["A model trained only on gold prefixes never learns to recover from its own mistakes, which it meets at generation time","The tendency of models to repeat the training data","Bias in the training data toward common topics","The extra loss from padding tokens"],a:0,why:md`Teacher forcing makes training efficient and stable but creates this train–test mismatch. Scheduled sampling and sequence-level training (including the reinforcement learning of the Hadal zone) address it.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Bahdanau attention computes a different context vector at every decoder step","Gradient clipping fixes vanishing gradients in RNNs","The inside algorithm and CKY share the same dynamic programme with sum replaced by max","Nucleus sampling with p = 1 is ordinary sampling from the full distribution","BERT's masked-language-model loss uses every token in the sequence"],a:[0,2,3],why:md`Clipping only caps large gradients. BERT computes its loss only at the selected 15% of positions.`},
{t:"proof",q:md`Show that greedy decoding can be arbitrarily worse than the most probable output: for any $\varepsilon > 0$, construct a two-step model where the greedy sequence has probability below $\varepsilon$ while the best sequence has probability above $\tfrac13$.`,sol:md`Let the first token be $a$ with probability $0.5 + \delta$ or $b$ with probability $0.5 - \delta$, for small $\delta > 0$. After $a$, let there be $m$ equally likely second tokens, each with probability $1/m$; after $b$, a single second token with probability 1.

Greedy picks $a$ (the larger first probability), then any second token, for a total probability of $(0.5 + \delta)/m$, which is below $\varepsilon$ once $m > 1/\varepsilon$. The sequence starting with $b$ has probability $0.5 - \delta > \tfrac13$ for $\delta < \tfrac16$.

So greedy decoding's local choices can miss the global mode by an unbounded factor. Beam search with width 2 finds the better sequence here, but similar constructions defeat any fixed beam width. ∎`}
]},'''
project=r'''project:{hours:18,title:"Neural machine translation, from recurrence to pre-training",
brief:md`Build a translation system three ways and compare them honestly.

**Data.** A German–English or Spanish–English corpus of about 200,000 sentence pairs (for example IWSLT or the Tatoeba-derived sets on OPUS), with its standard development and test sets. Learn a joint BPE vocabulary of about 8,000 tokens (DE 204).

**Requirements**

1. **Sequence-to-sequence with attention.** A bidirectional LSTM encoder and an LSTM decoder with Bahdanau or Luong attention, in PyTorch, trained with teacher forcing and gradient clipping.
2. **Decoding.** Greedy decoding and your own beam search with length normalisation; tune the beam width and length penalty on the development set.
3. **Evaluation.** Report sacreBLEU (with its signature string) and chrF, with bootstrap confidence intervals (DE 201), plus a blind human-style evaluation of 50 sentences that you score yourself for adequacy and fluency.
4. **A transformer baseline.** Train a small transformer encoder–decoder on the same data and budget (DE 404 covers the architecture; you may use library components).
5. **Pre-training.** Fine-tune a pre-trained translation model (for example a MarianMT checkpoint) on a few thousand of your training pairs and compare it with both.
6. **Analysis.** Plot attention maps for ten sentences and say whether they look like alignments; analyse BLEU by sentence length; and categorise 30 errors.

**Write-up (four pages):** the systems, a results table with uncertainty, decoding ablations, the human evaluation and the error analysis.`,
rubric:["LSTM attention model trained correctly, with clipping and teacher forcing","Own beam search with tuned length normalisation","sacreBLEU and chrF with confidence intervals, plus a small human evaluation","Transformer and pre-trained baselines under comparable budgets","Attention, length and error analysis","Clear write-up"]}
});'''
head=r'''DE.course({
id:"nlp",code:"DE 403",zone:4,order:3,title:"Sequence Models and Natural Language Processing",
tagline:"Word vectors, recurrent networks and LSTMs, sequence-to-sequence models with attention, syntax and parsing, pre-trained language models, and how to generate and evaluate text.",
modeled:[["Stanford CS224n Natural Language Processing with Deep Learning","https://web.stanford.edu/class/cs224n/"],["Princeton COS 484 Natural Language Processing","https://princeton-nlp.github.io/cos484/"]],
texts:[["Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft (free)","https://web.stanford.edu/~jurafsky/slp3/"],["Eisenstein, Introduction to Natural Language Processing (MIT Press, 2019)","https://mitpress.mit.edu/9780262042840/introduction-to-natural-language-processing/"],["Goldberg, A Primer on Neural Network Models for Natural Language Processing (free)","https://arxiv.org/abs/1510.00726"]],
prereq:["dl"],
intro:md`Language is where AI met its hardest test and, eventually, its biggest success. This course covers the road from counting words to pre-trained language models: distributional semantics and word vectors, recurrent networks and the vanishing gradient, sequence-to-sequence models and the invention of attention, the linguistic structure models are expected to capture, pre-training and transfer, and the surprisingly subtle problem of generating and evaluating text.

It follows Stanford's CS224n with Jurafsky and Martin's *Speech and Language Processing* as the main text. DE 404 then takes the transformer, introduced here, all the way to modern large language models.

**Format.** Six modules, each with a lab tested against exact answers or finite differences: PPMI and skip-gram embeddings, backpropagation through time and an LSTM, beam search and BLEU, CKY and an arc-standard parser, a neural language model that must approach the entropy rate of its source, and the decoding and evaluation toolkit (nucleus sampling, ROUGE-L, pass@k).`,
modules:[
'''
assemble(head,mods,exam,project,'/home/user/deepend/content/4-3-nlp.js')
