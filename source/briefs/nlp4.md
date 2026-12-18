## Why structure?

"I saw the man with the telescope" has two meanings: I used the telescope, or the man had it. The words are identical; what differs is their **structure**, how they group and depend on each other. Linguistics describes this structure in two complementary ways, and NLP built parsers for both. Even in the age of end-to-end models, structure matters: it is how we test what models have learned, it underlies semantic parsing and code generation, and parsing algorithms are classic dynamic programming you should be able to write.

## Constituency grammars

A **context-free grammar** (Chomsky, 1956) describes how phrases nest: a sentence is a noun phrase followed by a verb phrase ($S\to NP\ VP$), a verb phrase can be a verb and a noun phrase ($VP\to V\ NP$) or a verb phrase followed by a prepositional phrase ($VP\to VP\ PP$), and so on. A **parse tree** records one derivation. Ambiguous sentences have several trees; the telescope sentence has two, one attaching the PP to the verb phrase and one to the noun phrase.

A **probabilistic CFG** gives each rule a probability, with the rules for each left-hand side summing to 1, and scores a tree by the product of its rules' probabilities. To find the best tree, the **CKY algorithm** requires the grammar in **Chomsky normal form** (every rule is $A\to B\,C$ or $A\to\text{word}$) and fills a chart bottom-up: for each span $(i, j)$ and each nonterminal $A$, the best score of $A$ deriving words $i$ to $j$ is
$$\delta(i, j, A) = \max_{A\to BC,\ i<k<j}P(A\to BC)\,\delta(i, k, B)\,\delta(k, j, C).$$
That is $O(n^3|G|)$ time, against the exponentially many trees (the Catalan numbers grow like $4^n$). Replacing max with sum gives the **inside algorithm**, which computes the total probability of the sentence; with an outside pass it yields expected rule counts for EM training of the grammar (DE 302 module 5).

:::check What independence assumption makes CKY's dynamic programme valid?
Context-freeness: the probability of how $A$ expands over words $i$ to $j$ doesn't depend on anything outside that span. That assumption is also PCFGs' main weakness; it is why "lexicalised" and latent-annotation grammars, and later neural span scorers, did much better.
:::

## Dependency grammars

A **dependency tree** links each word directly to its **head**: in "she ate fish", "ate" is the root, with "she" as its subject and "fish" as its object. There are no phrase nodes, just $n$ labelled arcs. Dependencies are closer to meaning (who did what to whom), handle free word order more naturally, and are the basis of **Universal Dependencies**, a consistent annotation scheme across more than 100 languages.

A tree is **projective** if no arcs cross when drawn above the sentence. English is mostly projective; Czech, Dutch and German have frequent non-projective constructions.

## Transition-based parsing

A **transition-based** parser builds the tree with a sequence of actions on a stack and a buffer, like a shift-reduce parser for a programming language. In the **arc-standard** system:

- SHIFT moves the next buffer word onto the stack;
- LEFT-ARC makes the top of the stack the head of the word below it, and pops that word;
- RIGHT-ARC makes the word below the top the head of the top, and pops the top.

Every projective tree corresponds to exactly $2n$ transitions (the proof exercise), and a classifier that predicts the next transition from the current configuration parses in **linear time**. To train it, you need an **oracle**: given the gold tree, which transition is correct at each step? For arc-standard, prefer LEFT-ARC when the gold tree says so, then RIGHT-ARC only once the top word has collected all its own dependents (otherwise it would be popped too early), and otherwise SHIFT.

:::pitfall Greedy parsing compounds errors
A greedy parser can't undo a transition, so one early mistake forces more. Remedies are beam search over transition sequences, **dynamic oracles** that teach the parser the best action from wrong configurations (Goldberg and Nivre, 2012), and graph-based parsers that score all arcs and find the maximum spanning tree globally.
:::

Chen and Manning (2014) replaced hand-engineered features with a small neural network over embeddings of the top stack and buffer words, giving a parser that was both more accurate and faster. Later biaffine graph-based parsers on top of BiLSTMs, and then pre-trained transformers, pushed English unlabelled attachment scores to about 97%.

## Do language models know syntax?

Nobody tells a language model about trees. Do they learn them anyway? **Probing** trains a small classifier to predict linguistic properties from a frozen model's representations. Hewitt and Manning's **structural probe** (2019) found a linear transformation under which squared distances between BERT's word vectors approximate distances in the parse tree, so whole syntax trees are approximately embedded in the representation geometry.

:::example Probing has pitfalls of its own
A powerful probe can learn the task itself rather than read it off the representation. Hewitt and Liang (2019) proposed **control tasks**: train the same probe to predict random labels assigned per word type. A good probe has high accuracy on the real task and low accuracy on the control. Causal methods, which intervene on representations and observe the behaviour change, give stronger evidence; they are the starting point of DE 505's mechanistic interpretability.
:::

## In the lab

You will implement Viterbi CKY with backpointers and the inside algorithm, checking both on the telescope sentence by hand, a projectivity test, the arc-standard oracle and a transition replayer (checked on 200 random projective trees), and unlabelled attachment score.
