const C = "deepend-v2";
const ASSETS = [];
const CORE = ["./", "./index.html", "./manifest.webmanifest", "./favicon.png", "./icon-192.png", "./icon-512.png", "./icon-maskable-512.png", "./apple-touch-icon.png"].concat(ASSETS);
self.addEventListener("install", e => {
  e.waitUntil(caches.open(C).then(c => c.addAll(CORE.map(u => new Request(u, { cache: "reload" })))).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => {
    const old = ks.filter(k => k !== C && k !== "deepend-python");
    return Promise.all(old.map(k => caches.delete(k))).then(() => self.clients.claim()).then(() => {
      // Tell open pages that a newer version is ready (only when replacing an older one).
      if (old.some(k => k.startsWith("deepend-") ))
        return self.clients.matchAll({ type: "window" }).then(cs => cs.forEach(c => c.postMessage({ k: "updated" })));
    });
  }));
});
const keep = (name, req, res) => { if (res && (res.ok || res.type === "opaque")) { const cp = res.clone(); caches.open(name).then(c => c.put(req, cp)); } return res; };
self.addEventListener("fetch", e => {
  const r = e.request;
  if (r.method !== "GET") return;
  const u = new URL(r.url);
  if (u.origin === location.origin) {
    if (r.mode === "navigate") {
      // Instant start from the cache; a newer version arrives through a new service worker.
      e.respondWith(caches.open(C).then(c => c.match("./index.html")).then(m => m || fetch(r).then(res => keep(C, "./index.html", res))).catch(() => fetch(r)));
    } else {
      // Assets are content-hashed or fixed: cache first.
      e.respondWith(caches.match(r).then(m => m || fetch(r).then(res => keep(C, r, res))));
    }
  } else if (u.hostname === "cdn.jsdelivr.net" && u.pathname.startsWith("/pyodide/")) {
    // Python runtime for the labs: cache after the first download so labs work offline.
    e.respondWith(caches.open("deepend-python").then(c => c.match(r).then(m => m || fetch(r).then(res => keep("deepend-python", r, res)))));
  }
});
