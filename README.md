# Deep End

A structured, university-level curriculum that takes you from Python and first-principles mathematics down to the frontier of AI. It is organised as a descent through five depth zones (Sunlit, Twilight, Midnight, Abyssal and Hadal). Each course has modules with deep briefings, required readings from university courses and textbooks, problem sets, Python labs that run in your browser, a final exam and a capstone project.

**Live site:** https://yash23-cpu.github.io/deep-end-AI-learning-website/

## How progress works

Your progress is stored in your own browser (localStorage), never on a server. It survives updates to the site. To move it to another device, or to keep it safe, go to Settings and download a backup file, then restore it on the other device.

The labs run real Python (Pyodide) inside the browser. The first lab downloads the Python runtime once (about 10 MB); after that, labs work offline.

The optional AI tutor uses a Gemini API key that you paste in Settings. The key is stored only in your browser.

## Portfolio: proof on GitHub

Every capstone must be pushed to its own public GitHub repository before it can be marked complete. The capstone page suggests a repository name, opens GitHub's new-repository form, and provides a README template with the rubric filled in. Every passed lab can be downloaded on its own, and the Portfolio page bundles all of them into a ready-to-push `deep-end-labs` folder (your code, the tests it passes, a README index and a requirements file). The tests run locally with `python test_<lab>.py`. The Portfolio page also generates a Markdown summary for a GitHub profile README. Nothing signs in to GitHub; you paste the links.

## Career atlas, Drift and the quieter features

- **Career atlas** charts eight paths at the crossings of AI with quantitative finance, investment management, crypto and DeFi, economics research and company building, plus the core AI roles. Each path lists rough pay ranges with sources, a typical week, the lifestyle, the courses on its route (its star brightens as you clear them), reading beyond the curriculum and portfolio projects. Each also has a vision scene, the cities it tends to live in, four meters (freedom, upside, stability, intensity), an illustrative Year 1, 5 and 10 arc, and what the life gives you. The founder path adds startup theses, each with its cheapest killing experiment. Module pages show which paths they count toward.
- **Drift** is a corner with no tracking: beautiful proofs, odd papers and a short history of the field.
- **Lore**: each zone on the dive map opens with a short true story from the history behind it.
- **Re-entry**: after five or more days away, the dive map offers a short warm-up on what you last worked on, or lets you skip straight in.
- **Dive mode** (experimental, in Settings or on any module page) hides everything except the work. Press Esc to surface.

## Why each module matters, right now (DE 101)

DE 101's course page shows the capstone as a sum of parts: what each module contributes to the character-level language model, and how strongly. Each module opens with what you can do right after it, how it combines with the next module, and where it shows up in the capstone's requirements. Short "Capstone link" notes sit under the briefing sections that feed the capstone directly. The data lives in `extras.js` (`DEX.why`), so other courses can get the same treatment later.

## The Dunning–Kruger curve

The Logbook plots an honest version of the curve. Your measured skill is a Bayesian estimate from your own answers: each module has a Beta posterior, and retries count as misses. Two modelled lines show how a typical learner would *feel* at each point on the path, following the rational model of Jansen, Rafferty and Griffiths (2021): once marking your own work, and once with graded answers. The popular "Mount Stupid" shape is drawn faintly for contrast, because it isn't in the data. You can place optional guesses and see the probability that each one overestimates you.

## Optional Gist sync

Settings can take a GitHub token with only the gist scope. Deep End then writes a read-only summary of progress (depth, current and deepest zone, dives cleared, capstones and labs, the re-entry warm-up, the daily activity log) to one secret Gist, about 90 seconds after progress changes and when the page is hidden. A failed sync only records an error and retries later; studying never waits on it. The token lives in its own browser storage key, so it never appears in the Gist or in backup files. A secret Gist is unlisted, not private: anyone with its link can read it.

## Make it yours, and how it stays fast

- **Settings, Make it yours**: seven themes (Deep End, Bioluminescence, Kelp forest, Batcave, Hydrothermal vent, Ice shelf, Neon abyss), your own glow and lure colours, fonts for headings, reading and code, reading size, line length and calmer motion. Choices live in this browser and apply before the first paint, so there is no flash of the old look.
- **Speed**: the page is a small shell; the app, course content, maths renderer and fonts are separate cached files that load in parallel, and fonts load only when used. A service worker keeps everything offline after the first visit and tells you when an update is ready. Python for labs starts warming up as soon as you open a lab tab.

## Clearing rules

- **Module:** read the briefing, finish the required readings, score at least 80% on the problem set, and pass the lab.
- **Course:** clear every module, score at least 80% on the final exam, and complete the capstone project with its public GitHub repository linked.

## Repository layout

- `index.html`, `sw.js`, `manifest.webmanifest` and the icons are the built site, which GitHub Pages serves from the repository root.
- `source/` holds the source: `src/` (app code, styles, and `extras.js` with the atlas, lore and Drift content), `content/` (one file per course), `briefs/` (module briefings in Markdown), `tools/` (build, validation and test scripts) and `SCHEMA.md` (the content format).

To rebuild, run `npm install` inside `source/vendor` for `katex`, `acorn`, `@fontsource-variable/*` and `puppeteer-core`, then run `node tools/validate.js` and `node tools/build.js` inside `source/`, and copy `build/*` to the repository root.
