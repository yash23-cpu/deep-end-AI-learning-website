const C = "deepend-8649ae0562";
const CORE = ["./", "./index.html", "./manifest.webmanifest", "./favicon.png", "./icon-192.png", "./icon-512.png", "./icon-maskable-512.png", "./apple-touch-icon.png"];
self.addEventListener("install", e => {
  e.waitUntil(caches.open(C).then(c => c.addAll(CORE)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== C && k !== "deepend-python").map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
const keep = (name, req, res) => { if (res && (res.ok || res.type === "opaque")) { const cp = res.clone(); caches.open(name).then(c => c.put(req, cp)); } return res; };
self.addEventListener("fetch", e => {
  const r = e.request;
  if (r.method !== "GET") return;
  const u = new URL(r.url);
  if (u.origin === location.origin) {
    if (r.mode === "navigate") {
      // Network first so updates arrive; cached copy when offline.
      e.respondWith(fetch(r).then(res => keep(C, "./index.html", res)).catch(() => caches.match("./index.html")));
    } else {
      e.respondWith(caches.match(r).then(m => m || fetch(r).then(res => keep(C, r, res))));
    }
  } else if (u.hostname === "cdn.jsdelivr.net" && u.pathname.startsWith("/pyodide/")) {
    // Python runtime for the labs: cache after the first download so labs work offline.
    e.respondWith(caches.open("deepend-python").then(c => c.match(r).then(m => m || fetch(r).then(res => keep("deepend-python", r, res)))));
  }
});
