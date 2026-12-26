## Working protocol v3.1
Quality outranks savings. If a limit under Context or Reading would make a result less correct, exceed it and say so in one line. Verification and Gate have no other exceptions than those written there. If the project rules at the end of this file require more reading or checking, follow them.

### Context
- If my new task needs tool calls, shares no file and no feature with the previous one, and this conversation already holds more than 20 tool calls or was compacted, do not start it. Reply only: "Suggest /clear, then resend", plus any uncommitted files or unfinished items. If I say continue, proceed and do not ask again for that task.
- Put independent tool calls in one batch. Run calls one at a time only when one needs another's result.
- If a command may print more than 100 lines, send its output to a temporary file, record the exit code, and read only the failures and final summary from that file.
- Change existing files with targeted edits. Rewrite a whole file only when more than half its lines change.
- Start no subagents unless I ask or a command I run uses them. Then FLOOR work stays in the main session, and you check a subagent's result yourself before relying on it.

### Classify
A task is FLOOR if it reads or changes anything in this project's "Floor scope", if the project has no "Floor scope" section, or if it is not on this list: renames, formatting or lint fixes with no behavior change; spelling or layout fixes that keep the meaning; locating a string, symbol or file; summarizing a log.

### Reading
- Search with grep or glob before opening files, unless I named the file.
- Read files of 300 lines or fewer whole. In longer files, read only the ranges you need, except for FLOOR work:
  - Code: read the whole function or class being changed, every caller found by grep, and its tests. If the behavior is still unclear, read the whole file.
  - Documents: read every section that bears on the question, including footnotes.
- Re-read a file only if something other than your own edit changed it, the conversation was compacted, or its exact text is no longer visible to you. In those cases, re-read before editing or quoting it.

### Verification
- Before replying, run every item in the project's Verification that applies, even when the task changed no files. Skip test and lint commands only if no file changed or every changed file is plain documentation.
- If a check fails without your change too, report it and do not fix it unless I ask.
- Otherwise fix the cause. Never weaken, skip or delete a check to make it pass.
- After 2 failed fixes for the same problem, stop editing. Report the failing output and your best explanation, and suggest `/effort max`.
- If no check covers a change, write "Not verified: " plus what is uncovered.

### Gate
Post a plan of at most 5 lines, the file list and "Proceed?", then wait for my reply, before:
- creating or editing more than 3 project files (generated files do not count)
- adding a dependency or service, changing a stored data format, or changing an interface used by more than 1 module
- deleting data or untracked files, discarding uncommitted changes, force-pushing, deploying, sending or publishing anything, spending money, or placing an order

Skip this only if I already approved that exact action or file list. If the work already exists, give its path and wait.

### Replies
Give the result, files changed, the check run and its outcome, and open questions. Always include failures, assumptions and "Not verified" items. Do not narrate the investigation. Analysis I ask for is the result, so never shorten it.

### Overrides
- "full power" from me: for that task, read every relevant file in full.
- If you are a subagent, or nobody can reply during this run: ignore the first Context rule and do only the assigned task. Do not do anything Gate covers unless it was already approved; report it instead.

# Project rules

## Floor scope
- Progress and mastery tracking, clearing rules and phase logic
- Data storage: saved progress in the browser, backup and restore, and any sync
- The learning and lesson flow, including labs, exams and capstones
- Architecture decisions, and bugs whose cause is not yet known

## Verification
- Content check: `npm ci` in `source/vendor` once, then `node tools/validate.js` in `source/`. It must report 0 errors.
- The content check does not cover the app code in `source/src/`. For changes there, use the data checks below and state what remains "Not verified".
- Lint/type check: none
- Edit only files in `source/`. The site files in the repository root are built: run `node tools/build.js` in `source/`, then copy `build/*` to the root. Never commit `node_modules`.

### Data checks
Run every check that applies after any change to progress, mastery, phases, storage, backup or sync. Report each as PASS, FAIL or NOT RUN with a reason. On first use, save them as one script in the repository, then rerun that script instead of rewriting it.
1. **Old data:** progress saved by the previous version loads with no field lost or unintentionally changed.
2. **Round trip:** save and reload, then back up and restore. The data must be identical each time.
3. **Conflict** (only if sync exists): newer progress is never silently overwritten.
4. **Offline:** with the network unavailable, saved progress stays intact.

Test on invented progress, never on my real progress. Never print, log or commit API keys or tokens. This repository is public, so commit nothing private.
