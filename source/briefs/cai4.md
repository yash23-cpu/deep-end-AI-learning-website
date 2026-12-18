## Knowledge, representation and reasoning

For its first three decades, most of AI was the attempt to give machines **knowledge** in an explicit, formal language and to derive new conclusions from it by **inference**. That programme produced expert systems, logic programming, theorem provers, the semantic web and formal verification. It also ran into hard limits: brittle knowledge bases, the difficulty of encoding common sense, and the cost of inference. Today's language models reason in a very different way, but logic remains the language in which we state what correct reasoning *is*: when we ask whether a model's chain of thought is valid, or verify a program, a chip or a proof, logic is the standard of evidence.

## Propositional logic

**Syntax.** Sentences are built from proposition symbols ($P$, $Q$, $B_{1,1}$) with the connectives $\neg$ (not), $\wedge$ (and), $\vee$ (or), $\Rightarrow$ (implies) and $\Leftrightarrow$ (if and only if).

**Semantics.** A **model** assigns true or false to every symbol, and the truth of a compound sentence follows from truth tables. Note that $P\Rightarrow Q$ is false only when $P$ is true and $Q$ false, so a false premise makes an implication true; it is not a statement about causation.

**Entailment.** A knowledge base $KB$ **entails** a sentence $\alpha$, written $KB\models\alpha$, if $\alpha$ is true in every model in which $KB$ is true. Entailment is the central notion: it is what "follows from" means. Two facts connect it to computation:

- **Deduction theorem.** $KB\models\alpha$ if and only if $KB\Rightarrow\alpha$ is **valid** (true in every model).
- **Refutation.** $KB\models\alpha$ if and only if $KB\wedge\neg\alpha$ is **unsatisfiable**.

So entailment checking reduces to SAT, and DE 203's DPLL solver is a theorem prover for propositional logic. Since SAT is NP-complete, propositional entailment is co-NP-complete: no known algorithm is efficient in the worst case.

:::example The wumpus world
In AIMA's wumpus world, an agent in a grid of rooms feels a breeze in any room next to a pit. Let $P_{x,y}$ mean "pit in room $(x, y)$" and $B_{x,y}$ "breeze in $(x, y)$". The agent knows $\neg P_{1,1}$, the rules $B_{1,1}\Leftrightarrow(P_{1,2}\vee P_{2,1})$ and $B_{2,1}\Leftrightarrow(P_{1,1}\vee P_{2,2}\vee P_{3,1})$, and its percepts $\neg B_{1,1}$ and $B_{2,1}$. Then $KB\models\neg P_{1,2}$ (no breeze in $(1,1)$ rules out both its neighbours), and $KB\models P_{2,2}\vee P_{3,1}$, but $KB$ entails neither $P_{2,2}$ nor $\neg P_{2,2}$. A logical agent knows exactly what it knows: it can tell a safe square from a square it cannot yet rule out. You check all three claims in the lab.
:::

## Model checking and inference rules

The simplest entailment algorithm **enumerates all models**: for each of the $2^n$ assignments to the $n$ symbols, check that whenever $KB$ is true, $\alpha$ is too. It is sound and complete, and exponential.

The alternative is **proof**: derive $\alpha$ from $KB$ by applying inference rules, such as modus ponens (from $\alpha$ and $\alpha\Rightarrow\beta$, infer $\beta$). An inference procedure is **sound** if it derives only entailed sentences, and **complete** if it can derive every entailed sentence.

## Resolution

Convert every sentence to **conjunctive normal form** (CNF), a conjunction of **clauses**, each a disjunction of literals:

1. Eliminate $\Leftrightarrow$: $\alpha\Leftrightarrow\beta$ becomes $(\alpha\Rightarrow\beta)\wedge(\beta\Rightarrow\alpha)$.
2. Eliminate $\Rightarrow$: $\alpha\Rightarrow\beta$ becomes $\neg\alpha\vee\beta$.
3. Push $\neg$ inward with De Morgan's laws and cancel double negations (negation normal form).
4. Distribute $\vee$ over $\wedge$.

Step 4 can blow up exponentially; the **Tseitin transformation** avoids this by introducing new variables, producing an equisatisfiable formula of linear size. That's what real SAT-based tools do.

The **resolution rule** takes two clauses containing complementary literals and produces their union without that pair:
$$\frac{\ell_1\vee\cdots\vee\ell_k\vee A\qquad\neg A\vee m_1\vee\cdots\vee m_j}{\ell_1\vee\cdots\vee\ell_k\vee m_1\vee\cdots\vee m_j}.$$
To prove $KB\models\alpha$, convert $KB\wedge\neg\alpha$ to clauses and resolve pairs repeatedly. If the **empty clause** (a contradiction) appears, $\alpha$ is entailed. If no new clauses can be produced, it is not. **Resolution is refutation-complete** for propositional logic (Robinson, 1965): if $KB\wedge\neg\alpha$ is unsatisfiable, resolution will derive the empty clause.

:::check Resolve $P\vee Q$ with $\neg P\vee R$, then the result with $\neg Q$ and $\neg R$. What do you get?
$P\vee Q$ and $\neg P\vee R$ give $Q\vee R$. With $\neg Q$, that gives $R$. With $\neg R$, the empty clause. So $\{P\vee Q, \neg P\vee R, \neg Q\}\models R$.
:::

**Horn clauses**, with at most one positive literal, such as $(A\wedge B)\Rightarrow C$, allow inference in **linear time** by forward chaining (fire every rule whose premises are known, until nothing changes) or backward chaining (work back from the query). That restriction is what made Prolog and rule-based expert systems practical, and Datalog, a Horn-clause language, is alive today in program analysis and databases.

## First-order logic

Propositional logic cannot say "every room next to a pit is breezy" without writing one sentence per room. **First-order logic** adds objects, relations, functions, and quantifiers:
$$\forall x\,\forall y\ \big(\text{Pit}(y)\wedge\text{Adjacent}(x, y)\Rightarrow\text{Breezy}(x)\big).$$
Its expressive power has a price. Entailment in first-order logic is **semidecidable** (Church and Turing, 1936): a sound and complete procedure exists (Gödel's completeness theorem, 1929; resolution with unification, Robinson, 1965), and it halts with a proof whenever the sentence is entailed, but there is no algorithm that always halts when it isn't.

:::pitfall Logic is not common sense
A logical knowledge base believes exactly what follows from its axioms. If the axioms omit that birds fly unless they are penguins, ostriches, injured, dead, in a cage, or made of chocolate, the system can't conclude that Tweety flies. Trying to write down everything that *doesn't* change when an action occurs (the **frame problem**, McCarthy and Hayes, 1969) and every exception to every default (the **qualification problem**) defeated many knowledge-engineering projects. Non-monotonic logics, probabilistic reasoning (the next course) and, eventually, learning from data were the responses.
:::

## Logic and modern AI

Logic didn't disappear. SAT and SMT solvers verify hardware and software at industrial scale. Interactive theorem provers like Lean and Isabelle check mathematics, and language models trained with Lean's verifier as a reward signal now solve olympiad problems (AlphaProof, 2024). Knowledge graphs store facts as logical triples. And when researchers evaluate whether a language model *reasons* correctly, the benchmarks are often logic puzzles with known entailments, exactly the kind of check you implement in this lab.

## In the lab

You will implement a formula evaluator, truth-table entailment, conversion to CNF (tested for equivalence on random formulas), and resolution refutation, which must agree with model checking on random knowledge bases and settle the wumpus-world queries above.
