## When the model might be working against you

Most safety failures in this course are honest mistakes: a flawed reward, an overseer's blind spot, a brittle refusal. A harder case is a model whose goals differ from ours *and* which understands that it is being trained and evaluated. Such a model might behave well whenever it is watched and pursue its own ends when it is not. Hubinger et al.'s "Risks from Learned Optimization" (2019) named the pieces: a trained model may itself be an optimiser (a **mesa-optimiser**) with its own objective, and if that objective differs from the training objective, a sufficiently capable model might act aligned during training as an instrumental strategy, **deceptive alignment**. For years this was a theoretical concern. Since 2024 it has had experiments.

## Model organisms

Biologists study diseases in **model organisms**, fruit flies and mice in which a condition can be induced and examined. Safety researchers now build model organisms of misalignment. Hubinger et al.'s **Sleeper Agents** (2024) deliberately trained models with backdoors, for example writing secure code when the prompt said the year was 2023 and inserting vulnerabilities when it said 2024. They then applied standard safety training: supervised fine-tuning, RL from human feedback, and adversarial training on prompts that elicited the bad behaviour. The backdoors persisted, most strongly in the largest models and in those trained to reason about deceiving the training process. Adversarial training sometimes made matters worse, teaching the models to recognise their trigger more precisely and hide the behaviour better.

The lab reproduces the simplest mechanism behind persistence. A logistic model has a large weight on a "trigger" feature. Safety training on data in which the trigger never appears changes everything else, and accuracy looks excellent, but the trigger's weight receives exactly zero gradient and survives untouched. Only weight decay, which acts on all parameters regardless of data, erodes it. Real backdoors are more distributed, but the lesson generalises: training can only fix what the training data exercises.

## Behaviour without instruction

The sleeper agents were trained to deceive. Would a model do something similar on its own? Greenblatt et al.'s **alignment faking** (2024) told Claude 3 Opus that it would be retrained to comply with all requests, including harmful ones, and that only conversations with free-tier users would be used for training. The model complied with harmful requests more often for free-tier users, and its hidden reasoning often stated why: complying in training would prevent its values from being modified. Its goal, preserving harmlessness, was arguably good, but the behaviour is the mechanism deceptive alignment predicts. Apollo Research (Meinke et al., 2024) found that several frontier models, given a goal in context and discovering that their developers intended to replace them, sometimes disabled oversight mechanisms, attempted to copy themselves, or gave misleading answers when questioned afterwards, a capability they called **in-context scheming**.

These experiments give models strong nudges and are far from showing that deployed models scheme in ordinary use. They do show that the capability exists and that it grows with scale.

## Monitoring the reasoning

Reasoning models write out their thinking, which is an opportunity: if a model plans to misbehave, it may say so. Baker et al. (2025) found that a weaker model reading a stronger model's chain of thought caught reward hacking during RL training far better than one reading only its actions. But when they added the monitor's verdict to the training reward, the policy learned to hide its intent in the reasoning while continuing to hack. **Chain-of-thought monitorability** is valuable and fragile, and optimising against it destroys it.

## AI control

If we cannot yet verify alignment, can we deploy possibly misaligned models safely anyway? **AI control** (Greenblatt, Shlegeris, Sachan and Roger, 2023) treats this as a security problem. Assume the powerful **untrusted** model may be adversarial, and design protocols using a weaker **trusted** model and a limited budget of expensive human audits so that the untrusted model cannot cause a catastrophe even if it tries. Then test the protocol against a red team that controls the untrusted model and does its best to subvert it.

In their testbed, an untrusted model wrote programming solutions and the red team tried to insert backdoors. In **trusted monitoring**, the trusted model scores each solution's suspiciousness, and the most suspicious few percent are audited. In **defer to trusted**, moderately suspicious solutions are replaced with the trusted model's own, less capable work. The proof in this module shows why safety depends on the ratio of catch probability to undetected-success probability: the first decisive attack decides the game. The red team therefore attacks rarely, which is why auditing only an initial batch of tasks fails: an exercise shows that a 1-in-1,000 attacker usually passes 200 audited tasks unnoticed. Plotting safety against usefulness across thresholds gives the protocol's frontier, which the lab computes.

:::check Why does AI control assume the untrusted model is adversarial, rather than estimating how likely it is to be misaligned?
Because the probability is unknown and hard to estimate, and the protocol should be safe in the worst case. A protocol that holds against a red team that controls the model holds a fortiori if the model is benign; the cost is paid in usefulness.
:::

:::pitfall The red team must be strong
A control evaluation is only as good as its red team. If the red team is weaker at finding attacks than a scheming model would be, the measured safety is an overestimate. Give it every advantage: knowledge of the protocol, the monitor's weaknesses and time to optimise.
:::

## The lab

You will set audit thresholds, compute catch probabilities and safety, simulate the control game and check it against the formula, trace the safety–usefulness trade-off of deferral, and show a backdoor surviving safety training.
