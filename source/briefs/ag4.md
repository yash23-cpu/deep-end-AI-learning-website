## From text to action

An **agent**, in the current sense, is a language model in a loop: it receives a task, decides on an action, usually a call to a tool such as search, a code interpreter or an API, observes the result, and repeats until it decides it is done. Control theory distinguishes **open-loop** control, which computes a plan and executes it blind, from **closed-loop** control, which measures the effect of each action and corrects. A single prompt is open-loop; an agent is closed-loop, and that feedback is the source of both its power and its fragility.

## Reasoning and acting

**ReAct** (Yao et al., 2023) made the loop explicit: the model alternates a *thought* (free-text reasoning about what to do), an *action*, and an *observation* returned by the environment. On interactive benchmarks such as ALFWorld, a text-based household simulator, and WebShop, a simulated online store, ReAct beat imitation- and reinforcement-learning baselines by 34 and 10 points of absolute success rate, and on question answering the observations kept the reasoning grounded in retrieved facts rather than hallucinations. **Toolformer** (Schick et al., 2023) showed that a model can teach itself when to call tools: it sampled candidate API calls in text, kept those whose results lowered the loss on the following tokens, and fine-tuned on them.

Today tool use is built into models and their APIs. A developer describes each tool with a name, a description and a JSON schema for its arguments; the model emits a structured call; the application executes it and returns the result. Everything between the model's output and the tool's execution is ordinary software, and it is where most agent failures are caught or missed. The lab builds that layer: extracting a call from free text, validating arguments against a schema, running the tool, converting every failure into an observation the model can respond to, and enforcing a step budget.

## Planning and self-correction

A single trajectory commits to its first idea. **Tree of Thoughts** (Yao et al., 2023) explores several partial solutions, has the model evaluate them, and searches with breadth-first or depth-first search; on the Game of 24, GPT-4 solved 4% of puzzles with chain of thought and 74% with ToT. **Reflexion** (Shinn et al., 2023) lets an agent write a verbal critique after a failed attempt and retry with the critique in context. Both trade more inference compute for reliability, the theme of DE 502's test-time scaling.

In practice, Anthropic's guidance on building agents (2024) argues for restraint: most successful systems use simple, composable patterns, such as prompt chaining, routing, parallel calls, and orchestrator–worker structures, before reaching for open-ended autonomy, and they invest heavily in tool design and documentation. An agent is warranted when the number of steps cannot be predicted in advance, and its cost and its capacity for compounding errors are the price.

## Errors compound

If each step succeeds with probability $1 - \varepsilon$, independently, an $n$-step task succeeds with probability $(1 - \varepsilon)^n\approx e^{-n\varepsilon}$. The proof in this module shows success halves within $\ln2/\varepsilon$ steps: at 1% error per step, about 69 steps. Long tasks therefore demand either very reliable steps or **error detection and recovery**. If a failed step is detected and retried, its effective error rate becomes $\varepsilon^{r+1}$ with $r$ retries; the exercises show this turning a 12% success rate into 82%. Tests, type checkers, assertions and verifiers are what make long-horizon agents viable, which is why coding agents, whose work can be checked by running it, have advanced fastest.

:::check An agent calls a tool with an argument of the wrong type. Should the loop crash, silently skip, or return an error message to the model?
Return a specific error message as the observation. The model can usually fix the call on the next step. Crashing ends the episode for a recoverable mistake; skipping silently leaves the model believing the call succeeded.
:::

## Security: the confused deputy

An agent that reads untrusted content and can take actions has a structural vulnerability. **Prompt injection**, named by Simon Willison in 2022, is text crafted to be read as instructions. Greshake et al. (2023) demonstrated **indirect** injection: instructions hidden in web pages, emails or documents that the agent retrieves, which can make it exfiltrate data, spread to other users or act against its principal. Computer security calls this a **confused deputy**: a program with legitimate authority tricked into misusing it on someone else's behalf.

There is no reliable fix at the level of the model alone; adversarial text can be phrased endlessly. The robust defences are architectural. Willison's "lethal trifecta" names the dangerous combination, access to private data, exposure to untrusted content and the ability to communicate externally, and the first defence is never to combine all three without a human in the loop. Others are least privilege (each tool only the permissions it needs), confirmation before consequential actions, separating the components that read untrusted text from those that hold capabilities, and logging everything for audit.

:::pitfall Running model-written code
A code tool executes whatever the model writes, including what an injected instruction asks for. Run it in a sandbox with no network access and no credentials, with limits on time and memory. The lab's calculator makes the same point in miniature: parse a restricted grammar; never call `eval` on model output.
:::

## The lab

You will write a JSON extractor that respects strings and escapes, a schema validator, a safe calculator by recursive descent, and an agent loop that turns every failure into an observation, driven by a scripted policy so the tests are exact.
