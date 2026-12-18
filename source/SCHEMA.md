# Deep End v2 — build notes (for future me after context compaction)

Work dir: /home/user/deepend. Mirror to /mnt/project-files/deep-end-v2/ at milestones.
Build: `node tools/build.js` -> build/index.html (single file, fonts + KaTeX inlined) + sw.js + manifest + icons -> build/deep-end-v2.zip
Validate content: `node tools/validate.js`; labs: `python3 tools/run_labs.py` (runs each lab solution + tests in CPython).
Screenshots: `node tools/shot.js <hash> <out.png> [width]`.

## Content files: content/<zone>-<course>.js
Each file calls `DE.course({...})`. Markdown with $inline$ and $$display$$ math (KaTeX). In JS template
literals escape backslashes: use String.raw`...` for md fields (helper `md` = String.raw).

course = {
  id:"la", code:"DE 102", zone:1 (1..5), title, tagline,
  modeled:[["MIT 18.06 Linear Algebra (Strang)", url], ...],   // course(s) it mirrors
  texts:[["Strang, Introduction to Linear Algebra, 6e", url|null], ...],  // primary textbooks
  prereq:["py"],                     // course ids
  // no hours: time is computed from content (see modTime in app.js)
  intro: md,                         // syllabus paragraph
  modules:[ module... ],
  exam:{ intro:md, problems:[exercise...] },    // pass >= 80%
  project:{ title, brief:md, rubric:[string...] }  // self-certified
}
module = {
  id:"la1", title, 
  brief: md,                         // the briefing (rigorous, with math)
  read:[ {t:"Strang ch. 1–2", u:url, req:true, note:"why"} ],
  ex:[ exercise... ],                // problem set, pass >= 80% of auto+self-graded
  lab: { title, prompt:md, starter:py, tests:py, solution:py, pkgs:["numpy"] } // optional
}
exercise types:
  {t:"mc", q:md, o:[md...], a:index, why:md}
  {t:"multi", q:md, o:[md...], a:[indices], why:md}
  {t:"num", q:md, a:number, tol:abs tolerance (default 1e-6 relative-ish), why:md}
  {t:"proof", q:md, sol:md}          // self-graded: got it / partly / missed (1 / .5 / 0)
Exercise ids are positional: `${moduleId}.${i}` and `${courseId}.x${i}`. DON'T reorder after release.

## State (localStorage "deepend.v2")
{ v:2, ex:{ id:{ok:bool, tries:n, last:ts, srs:{due,ivl,ease}} }, mod:{ id:{brief:ts, read:{i:true}, lab:ts} },
  exam:{ courseId:{best:pct, ts} }, proj:{ courseId:{rubric:{i:true}, done:ts} },
  days:{ "YYYY-MM-DD": count }, settings:{ strict:true } }
Gemini key: localStorage "deepend.gemini" (kept from v1).

## Time budget (computed, not hand-set)
- Readings carry `min` (minutes for a first encounter, including any exercises the note asks for). Validator requires it.
- Exercises: mc 5, multi 7, num 12, proof 30 minutes (override with `min`).
- Briefing: words / 60, rounded to 5, at least 10.
- Lab: `lab.min` or 30 + 2.5 × solution lines, rounded to 15, clamped 45–180.
- Exam: 1.25 × problem minutes + 15. Project: `project.hours` (default 12).
