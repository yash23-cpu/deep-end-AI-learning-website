// Data checks for saved progress, backup/restore and Gist sync.
// Usage: serve build/ on a local port, then  node tools/datacheck.js [http://localhost:8765/index.html]
// Uses invented progress only. GitHub is mocked: no request leaves the machine, and no token is printed.
const path = require("path"), fs = require("fs"), os = require("os");
let puppeteer;
try { puppeteer = require(path.join(__dirname, "../vendor/node_modules/puppeteer-core")); } catch (e) { puppeteer = require("puppeteer-core"); }
const URL0 = process.argv[2] || process.env.SHOT_URL || "http://localhost:8765/index.html";
const CHROME = process.env.CHROME || ["/usr/bin/google-chrome", "/opt/pw-browsers/chromium", "/usr/bin/chromium"].find(p => fs.existsSync(p));
const KEY = "deepend.v2", GKEY = "deepend.gist", FAKE = "ghp_FAKE_TOKEN_FOR_TESTS";
const wait = ms => new Promise(r => setTimeout(r, ms));
const sortKeys = v => Array.isArray(v) ? v.map(sortKeys) : v && typeof v === "object" ? Object.fromEntries(Object.keys(v).sort().map(k => [k, sortKeys(v[k])])) : v;
const same = (a, b) => JSON.stringify(sortKeys(a)) === JSON.stringify(sortKeys(b));

function invented() {
  const now = Date.now(), day = 864e5, ex = {}, mod = {}, days = {};
  const ids = ["py1.0", "py1.1", "py1.2", "py1.3", "py2.0", "py2.1", "la1.0", "la1.1"];
  ids.forEach((id, i) => ex[id] = { ok: i % 4 !== 3, ts: now - (10 - i) * day, n: 1 + (i % 2), draft: "my working " + i });
  mod.py1 = { read: { 0: true, 1: true }, brief: true, lab: now - 9 * day };
  mod.py2 = { read: { 0: true }, brief: true };
  for (let i = 0; i < 12; i++) { const d = new Date(now - i * day); days[d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0")] = (i * 3) % 7; }
  return { v: 2, ex, mod, exam: { py: { best: 0.5 } }, proj: { py: { rubric: { 0: true }, link: "https://github.com/example/ngram" } }, code: { "py1": "def f():\n  return 1" }, days,
    settings: { strict: true, look: { theme: "kelp" } }, seen: 3, rampOff: "", dkg: [[now - 2 * day, 0.4, 0.05, 0.27]], futureField: { kept: true } };
}

(async () => {
  const results = [], rec = (n, ok, why) => { results.push([n, ok, why]); console.log((ok === null ? "NOT RUN" : ok ? "PASS" : "FAIL").padEnd(8), n, why ? "- " + why : ""); };
  const b = await puppeteer.launch({ executablePath: CHROME, args: ["--no-sandbox"], headless: "new" });
  const p = await b.newPage(), errs = [];
  p.on("pageerror", e => errs.push(e.message));
  let gh = { mode: "ok", calls: [] };
  await p.setRequestInterception(true);
  p.on("request", r => {
    const u = r.url();
    if (u.startsWith("https://api.github.com/")) {
      gh.calls.push(r.method());
      const cors = { "access-control-allow-origin": "*", "access-control-allow-headers": "*", "access-control-allow-methods": "*" };
      if (r.method() === "OPTIONS") return r.respond({ status: 204, headers: cors });
      if (gh.mode === "off") return r.abort("internetdisconnected");
      return r.respond({ status: r.method() === "POST" ? 201 : 200, headers: { ...cors, "content-type": "application/json" }, body: JSON.stringify({ id: "mockgist", html_url: "https://gist.github.com/mockgist" }) });
    }
    if (!u.startsWith(new URL(URL0).origin)) return r.abort();
    r.continue();
  });
  const ls = k => p.evaluate(k => localStorage.getItem(k), k);
  const st = async () => JSON.parse(await ls(KEY));
  const go = async h => { await p.evaluate(h => { location.hash = h }, h); await wait(250); };

  // 1. Old data: progress written by an earlier version (with an unknown field) loads and re-saves unchanged.
  const old = invented();
  await p.goto(URL0 + "#/");
  await p.evaluate((k, s) => { localStorage.clear(); localStorage.setItem(k, s) }, KEY, JSON.stringify(old));
  await p.reload(); await wait(600);
  await go("#/settings");
  await p.evaluate(() => document.querySelector('[data-act="divemode"]').click()); await wait(300);
  await p.evaluate(() => document.querySelector('[data-act="divemode"]').click()); await wait(400);
  let s1 = await st(); const { dive, ...rest } = s1.settings; const s1n = { ...s1, settings: rest };
  rec("1 Old data", same(s1n, old), same(s1n, old) ? "" : "saved state differs from the old version's state");

  // 2. Round trip: reload, then back up and restore through the real buttons.
  await p.reload(); await wait(600);
  const s2 = await st();
  const dl = fs.mkdtempSync(path.join(os.tmpdir(), "de-dl-"));
  const cdp = await p.createCDPSession(); await cdp.send("Page.setDownloadBehavior", { behavior: "allow", downloadPath: dl });
  await go("#/log"); await p.click('[data-act="export"]'); await wait(1200);
  const f = fs.readdirSync(dl).find(x => x.endsWith(".json")), backup = f && JSON.parse(fs.readFileSync(path.join(dl, f), "utf8"));
  await p.evaluate(k => localStorage.setItem(k, JSON.stringify({ v: 2, ex: {}, mod: {}, exam: {}, proj: {}, code: {}, days: {}, settings: { strict: true }, seen: 0 })), KEY);
  await p.reload(); await wait(600); await go("#/log");
  const inp = await p.$("#imp"); await inp.uploadFile(path.join(dl, f)); await wait(800);
  const s3 = await st();
  const rt = same(s2, s1) && backup && same(backup, s2) && same(s3, s2) && !JSON.stringify(backup).includes("ghp_");
  rec("2 Round trip", !!rt, rt ? "" : "reload, backup or restore changed the data");

  // 3. Conflict: sync only writes outward; it never reads the Gist back or touches saved progress.
  await go("#/settings"); await p.type("#gtok", FAKE); const before = await st();
  await p.click('[data-act="gistsave"]'); await wait(1200);
  const g = JSON.parse(await ls(GKEY)), after = await st();
  const okc = g.id === "mockgist" && !gh.calls.includes("GET") && same(before, after) && !(await ls(KEY)).includes("ghp_");
  rec("3 Conflict", okc, okc ? "Gist created; no reads from GitHub; local progress unchanged; token kept out of progress" : "sync read from GitHub or changed local progress");

  // 4. Offline: with GitHub unreachable, progress saves normally and sync waits.
  gh.mode = "off"; await go("#/m/py3/brief");
  await p.evaluate(() => { const b = document.querySelector('[data-act="brief"]'); if (b) b.click() }); await wait(500);
  const s4 = await st();
  await p.evaluate(() => { Object.defineProperty(document, "visibilityState", { value: "hidden", configurable: true }); document.dispatchEvent(new Event("visibilitychange")); Object.defineProperty(document, "visibilityState", { value: "visible", configurable: true }) });
  await wait(900);
  const g4 = JSON.parse(await ls(GKEY)), s4b = await st();
  await go("#/m/py1/probs"); const renders = await p.evaluate(() => document.body.innerText.length > 500);
  const off = s4.mod.py3 && !!s4.mod.py3.brief && same(s4, s4b) && g4.pending === true && !!g4.err && renders;
  rec("4 Offline", !!off, off ? "progress saved, sync marked pending with a message, app still usable" : "progress or study flow affected while offline");

  if (errs.length) rec("Page errors", false, errs.join(" | "));
  await b.close(); fs.rmSync(dl, { recursive: true, force: true });
  process.exit(results.every(r => r[1] !== false) ? 0 : 1);
})().catch(e => { console.error("FAIL     setup -", e.message); process.exit(1); });
