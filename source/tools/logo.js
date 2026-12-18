// The Deep End mark: a porthole looking down through the five depth zones, with the lure glowing in the deep.
// mark(id) returns the SVG markup (viewBox 0 0 32 32); id keeps clip and gradient ids unique on a page.
function mark(id = "lg", attrs = "") {
  return `<svg viewBox="0 0 32 32" ${attrs}><defs><clipPath id="${id}c"><circle cx="16" cy="16" r="13"/></clipPath><radialGradient id="${id}g"><stop offset="0" stop-color="#FFB547" stop-opacity=".55"/><stop offset="1" stop-color="#FFB547" stop-opacity="0"/></radialGradient></defs><g clip-path="url(#${id}c)"><path d="M0 11c3.2 0 3.2-2.1 6.4-2.1s3.2 2.1 6.4 2.1 3.2-2.1 6.4-2.1 3.2 2.1 6.4 2.1 3.2-2.1 6.4-2.1V32H0z" fill="#6FF3DE"/><rect y="14" width="32" height="4" fill="#1A6A80"/><rect y="18" width="32" height="4" fill="#164A6E"/><rect y="22" width="32" height="4" fill="#0F2C4F"/><rect y="26" width="32" height="6" fill="#0A1B37"/><circle cx="20" cy="24.4" r="6" fill="url(#${id}g)"/></g><circle cx="16" cy="16" r="13.6" fill="none" stroke="#6FF3DE" stroke-width="2"/><circle cx="20" cy="24.4" r="2.1" fill="#FFB547"/></svg>`;
}
module.exports = { mark };
// node tools/logo.js <outdir>: render the PNG app icons
if (require.main === module) {
  const path = require("path");
  const puppeteer = require(path.join(__dirname, "../vendor/node_modules/puppeteer-core"));
  const out = process.argv[2];
  const icons = [
    // file, size, corner radius (fraction), mark size (fraction)
    ["icon-512.png", 512, 0.22, 0.74],
    ["icon-192.png", 192, 0.22, 0.74],
    ["favicon.png", 64, 0.22, 0.86],
    ["apple-touch-icon.png", 180, 0, 0.70],
    ["icon-maskable-512.png", 512, 0, 0.56],
  ];
  (async () => {
    const b = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", args: ["--no-sandbox"], headless: "new" });
    const p = await b.newPage();
    for (const [f, s, r, m] of icons) {
      await p.setViewport({ width: s, height: s, deviceScaleFactor: 1 });
      const bg = `background:radial-gradient(120% 90% at 50% 0%,#164A6E 0%,#0A1B37 55%,#05091A 100%);border-radius:${r * 100}%`;
      await p.setContent(`<html><body style="margin:0;background:transparent"><div style="width:${s}px;height:${s}px;display:grid;place-items:center;${bg}">${mark("i", `width="${Math.round(s * m)}" height="${Math.round(s * m)}"`)}</div></body></html>`);
      await p.screenshot({ path: path.join(out, f), omitBackground: true });
    }
    await b.close();
  })();
}
