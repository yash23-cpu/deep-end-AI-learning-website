# Deep End

A structured, university-level curriculum that takes you from Python and first-principles mathematics down to the frontier of AI. It is organised as a descent through five depth zones (Sunlit, Twilight, Midnight, Abyssal and Hadal). Each course has modules with deep briefings, required readings from university courses and textbooks, problem sets, Python labs that run in your browser, a final exam and a capstone project.

**Live site:** https://yash23-cpu.github.io/deep-end-AI-learning-website/

## How progress works

Your progress is stored in your own browser (localStorage), never on a server. It survives updates to the site. To move it to another device, or to keep it safe, go to Settings and download a backup file, then restore it on the other device.

The labs run real Python (Pyodide) inside the browser. The first lab downloads the Python runtime once (about 10 MB); after that, labs work offline.

The optional AI tutor uses a Gemini API key that you paste in Settings. The key is stored only in your browser.

## Portfolio: proof on GitHub

Every capstone must be pushed to its own public GitHub repository before it can be marked complete. The capstone page suggests a repository name, opens GitHub's new-repository form, and provides a README template with the rubric filled in. Every passed lab can be downloaded on its own, and the Portfolio page bundles all of them into a ready-to-push `deep-end-labs` folder (your code, the tests it passes, a README index and a requirements file). The tests run locally with `python test_<lab>.py`. The Portfolio page also generates a Markdown summary for a GitHub profile README. Nothing signs in to GitHub; you paste the links.

## Clearing rules

- **Module:** read the briefing, finish the required readings, score at least 80% on the problem set, and pass the lab.
- **Course:** clear every module, score at least 80% on the final exam, and complete the capstone project with its public GitHub repository linked.

## Repository layout

- `index.html`, `sw.js`, `manifest.webmanifest` and the icons are the built site, which GitHub Pages serves from the repository root.
- `source/` holds the source: `src/` (app code and styles), `content/` (one file per course), `briefs/` (module briefings in Markdown), `tools/` (build, validation and test scripts) and `SCHEMA.md` (the content format).

To rebuild, run `npm install` inside `source/vendor` for `katex`, `acorn`, `@fontsource-variable/*` and `puppeteer-core`, then run `node tools/validate.js` and `node tools/build.js` inside `source/`, and copy `build/*` to the repository root.
