## Why study the history

AI has been declared solved, and declared dead, several times. Each time, the confident predictions came from smart people extrapolating from real successes. Knowing the history doesn't tell you what will happen next, but it does teach you which questions to ask about a claim: what was actually demonstrated, on what benchmark, with how much engineering, and what failed quietly. This module covers the field's founding questions, its main paradigms, and the arguments about what intelligence is that are still unresolved.

## Founding questions (1943–1956)

- **McCulloch and Pitts (1943)** modelled neurons as threshold logic units and showed that networks of them can compute any logical function. This is the root of neural networks.
- **Turing (1950)**, in *Computing Machinery and Intelligence*, replaced the question "Can machines think?" with the **imitation game**: can a machine converse so that an interrogator cannot reliably tell it from a person? He answered nine objections, from theology to "Lady Lovelace's objection" that machines only do what they're told, and proposed that the route to intelligence was a **child machine** that learns. The paper is short and still worth reading in full.
- **The Dartmouth workshop (1956)**, proposed by McCarthy, Minsky, Rochester and Shannon, coined the term *artificial intelligence*. Its proposal conjectured that every aspect of learning and intelligence could in principle be described precisely enough for a machine to simulate it, and that a significant advance could be made in one summer.

## Symbolic AI and its limits (1956–1990)

Early programs were dazzling. Newell, Shaw and Simon's **Logic Theorist** (1956) proved theorems from *Principia Mathematica*; their **General Problem Solver** used means–ends analysis; Samuel's checkers program learned to beat its creator. Simon and Newell predicted in 1958 that within ten years a computer would be world chess champion. (It took nearly forty.)

The first **AI winter** followed in the 1970s. Programs that worked on toy problems failed to scale: **combinatorial explosion** (module 1's exponential trees) defeated naive search, and the 1973 **Lighthill report** led the UK to cut AI funding. Minsky and Papert's *Perceptrons* (1969) proved that single-layer perceptrons cannot compute functions like XOR, and the field largely abandoned neural networks for over a decade, although the limitation did not apply to multi-layer networks.

The 1980s brought **expert systems**: hand-built rule bases capturing a specialist's knowledge. MYCIN diagnosed blood infections about as well as specialists; XCON configured computer orders for DEC and saved millions a year. The boom collapsed in the late 1980s (the second winter) because knowledge bases were expensive to build, brittle outside their narrow domain, and impossible to maintain: the **knowledge acquisition bottleneck**.

## Statistical and connectionist AI (1986–2012)

Two currents rose instead. **Probabilistic reasoning** (Pearl's *Probabilistic Reasoning in Intelligent Systems*, 1988) gave AI a principled way to handle uncertainty, and is the subject of the next course. **Machine learning** replaced hand-written rules with models estimated from data: decision trees, support vector machines, ensembles. Backpropagation was popularised by Rumelhart, Hinton and Williams (1986), and LeCun's convolutional networks read cheques in the 1990s, but neural networks were overshadowed until data and compute caught up.

## Deep learning and scale (2012–)

In 2012, AlexNet (Krizhevsky, Sutskever and Hinton) won the ImageNet challenge by a huge margin using a GPU-trained convolutional network, and deep learning swept speech, vision and translation within five years. The transformer (Vaswani et al., 2017) and the discovery that language-model loss improves predictably with scale (Kaplan et al., 2020; Hoffmann et al., 2022) led to GPT-3 (2020), ChatGPT (2022) and today's frontier models, trained with reinforcement learning to reason and act as agents. The Abyssal and Hadal zones of this curriculum cover that era in depth.

:::example The bitter lesson
Rich Sutton's 2019 essay *The Bitter Lesson* argues that the biggest lesson of 70 years of AI research is that "general methods that leverage computation are ultimately the most effective, and by a large margin". Chess fell to search, Go to search and learning, speech and vision to learning from data, each time defeating approaches that encoded human knowledge about the domain. The counterargument is that the winning methods still embody hard-won structure: convolution, attention, tree search and the training objectives were all human insights. A useful reading is that knowledge should be built into *methods that scale* (architectures, objectives, search procedures), not into hand-written content.
:::

## The arguments that remain open

**Can a machine understand?** Searle's **Chinese room** (1980) imagines a person who follows rules to manipulate Chinese symbols, producing fluent answers without understanding Chinese, and argues that programs manipulate syntax without semantics. The *systems reply* holds that the whole system (person plus rulebook) understands. The argument is now posed about language models: Bender and Koller's (2020) argument that meaning cannot be learned from form alone, against evidence from interpretability (Abyssal and Hadal zones) that models build structured internal world representations.

**Is the Turing test the right goal?** Large language models now hold conversations that people often cannot reliably distinguish from human ones, yet few researchers think the question of machine intelligence is settled. The test measured *indistinguishability in conversation*, which turns out to be separable from reliability, grounding, and the capacity to act competently in the world.

**What is intelligence for an AI system?** Russell and Norvig define the goal as **rational agents** that do the right thing given their information. Russell's later work (*Human Compatible*, 2019) argues that the standard model, where machines optimise a fixed objective given to them, is itself dangerous when objectives are mis-specified, and proposes machines that are uncertain about human preferences. That question opens the safety and alignment course at the end of this curriculum.

:::pitfall Benchmarks are not abilities
Every era of AI has produced systems that reached human-level scores on a benchmark without the general ability the benchmark was meant to measure. Expert systems excelled inside their rule bases; ImageNet classifiers fail on images with small, structured changes; language models have scored highly on exam questions that appeared in their training data. When you read a claim of a breakthrough, ask what the benchmark actually tests, whether the test data could have leaked into training, and what happens just outside its distribution.
:::

:::check Which limitation did Minsky and Papert prove, and why did it not doom neural networks?
They proved that a single-layer perceptron cannot represent functions that are not linearly separable, such as XOR or connectedness of a figure. A network with a hidden layer can represent XOR, and backpropagation (popularised in 1986) gave a way to train such networks. The proof was correct; its interpretation as a verdict on neural networks in general was not.
:::

## In this module

There is no lab. Read Turing's paper, Sutton's essay, and the history chapter of AIMA, then work the problem set, whose proof question asks you to show the XOR result above.
