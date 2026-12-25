// After `astro build`: folds the play page into one self-contained file,
// dist/broadside.html, that runs offline from disk. Stylesheets, fonts, images,
// the script and the engine (WebAssembly, as base64) all go inline; links back
// to the site become absolute. The site serves it for "Save it for offline play",
// and the release attaches it.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { gzipSync } from "node:zlib";

const DIST = join(import.meta.dirname, "..", "dist");
const SITE = "https://broadside.admingod.ch";
const TYPES = { woff2: "font/woff2", svg: "image/svg+xml", png: "image/png", wasm: "application/wasm" };

const file = (url) => readFileSync(join(DIST, url));
const dataUri = (url) => `data:${TYPES[url.split(".").pop()] ?? "application/octet-stream"};base64,${file(url).toString("base64")}`;
// Every /_astro/ asset a stylesheet or the markup points at, as a data URI.
const inlineAssets = (text) => text.replace(/\/_astro\/[\w./-]+\.(?:woff2|svg|png)/g, dataUri);
// Text goes in through functions throughout: a replacement given as a string has its
// $& and $$ rewritten, which would change a script that holds them.
const fail = (why) => {
  console.error(`offline.mjs: ${why}`);
  process.exit(1);
};

const play = join(DIST, "play", "index.html");
let html = readFileSync(play, "utf8").replace(/<link rel="modulepreload"[^>]*>/g, "");

// The script: one module, with no imports of its own (a split chunk would need bundling here).
const scripts = [...html.matchAll(/<script type="module" src="(\/_astro\/[^"]+\.js)"><\/script>/g)];
if (scripts.length !== 1) fail(`expected one module script on /play, found ${scripts.length}`);
// The game module appears near the end of /play. Let the parser start it
// from the head, and the home page warm it alongside the engine on intent.
const moduleUrl = scripts[0][1];
const home = join(DIST, "index.html");
const index = readFileSync(home, "utf8");
if (!index.includes("data-play-module")) fail("missing play module hint on home page");
writeFileSync(home, index.replace(/data-play-module(?:="[^"]*")?/, () => `data-play-module="${moduleUrl}"`));
writeFileSync(play, html.replace("</head>", () => `<link rel="modulepreload" href="${moduleUrl}"></head>`));

const js = file(moduleUrl).toString("utf8");
if (/(^|[;\s])import[\s{(*"']/.test(js.replace(/import\.meta/g, ""))) fail("the play script imports another chunk");
const wasm = js.match(/\/_astro\/[\w.-]+\.wasm/)?.[0] ?? fail("no engine (.wasm) referenced by the play script");
html = html.replace(
  scripts[0][0],
  () => `<script>window.BROADSIDE_WASM = "${gzipSync(file(wasm), { level: 9 }).toString("base64")}";</script>\n<script type="module">${js.replace(/<\/script/gi, "<\\/script")}</script>`,
);

// Stylesheets inline; font and engine preloads dropped (both are inline now).
html = html.replace(/<link rel="stylesheet" href="(\/_astro\/[^"]+\.css)"\s*\/?>/g, (_, url) => `<style>${inlineAssets(file(url).toString("utf8"))}</style>`);
html = html.replace(/<link rel="preload"[^>]*as="(?:font|fetch)"[^>]*>/g, "");
// Neither the engine nor a navigation needs a fetch in the offline file.
for (const open of ['<script type="speculationrules">', "<script data-engine="]) {
  const from = html.indexOf(open), to = html.indexOf("</script>", from);
  if (from < 0 || to < 0) fail(`no ${open} on /play to take out`);
  html = html.slice(0, from) + html.slice(to + "</script>".length);
  if (html.includes(open)) fail(`more than one ${open} on /play`);
}
html = inlineAssets(html);

// Links back to the site, absolute; a canonical link is meaningless in a local file.
html = html.replace(/<link rel="canonical"[^>]*>/, "");
html = html.replace(/(href)="\/([^"/][^"]*)?"/g, (_, attr, path = "") => `${attr}="${SITE}/${path}"`);

if (/(?:src|href|data-engine)="\/_astro\//.test(html)) fail("an /_astro/ reference was left behind");
writeFileSync(join(DIST, "broadside.html"), html);
console.log(`offline.mjs: dist/broadside.html, ${(html.length / 1e6).toFixed(2)} MB`);
