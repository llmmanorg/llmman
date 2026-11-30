#!/usr/bin/env node
// Builds the web app for llmman serve: `npm run export-web [-- <out dir>]` (default dist/).
// The output replaces llmman's webui/, which build.rs gzips into the binary.
//
// llmman serve answers `/` and the app's routes (`/c/<id>`, `/models`) with
// index.html, and `/ui/*` with the files next to it. A gateway may put all
// of it under a prefix (`/team/llmman/`), so nothing in the export names an
// absolute path, as in llmman's own web UI:
//
// - index.html refers to `ui/…`, resolved against a <base> its first
//   script sets from the page's address: the address less the app route
//   it ends with (`/team/llmman/c/x` → `/team/llmman/`, `/shell/` → `/`).
//   A prefix may be named like a route (`/servers/x/`): only a whole route
//   at the end is taken off.
// - Scripts load chunks and images from `ui/` relative to their own URL
//   (`globalThis.__llmmanUi`), and the router takes its base path from the
//   same place. Expo bakes one base path into the build
//   (`experiments.baseUrl`), so the export uses a placeholder and swaps it
//   for those runtime values here.
//
// The export holds no binary files: the manatee mark is llmman's own
// `ui/manatee.png` (build.rs fetches it by SHA-256), and the few small
// images the router's own screens carry are inlined as data: URIs. Files
// the daemon never serves (metadata.json, the favicon.ico Expo makes) are
// left out.
//
// The bundle carries third-party code without its license comments, so the
// export adds their notices: THIRD-PARTY-NOTICES.txt, every npm package the
// scripts include (read from the export's source maps, which are then
// dropped) with its license text.

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { Buffer } from "node:buffer";
import { readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { runInNewContext } from "node:vm";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const out = resolve(process.argv[2] ?? "dist");

/** What Expo is told the base path is; replaced in every file below. */
const PLACEHOLDER = "/__llmman_base__";
/** The mark, byte for byte the one llmman's build.rs fetches as `manatee.png` (FETCHED_ASSETS). */
const MARK = {
  sha256: "c6036711a349dc8f8b2b4405be90b342b477dbcf4a7d95eb7d05b42702a241d5",
  served: "manatee.png",
};
/** Images up to this size are inlined; a larger one fails the export. */
const MAX_INLINE = 16 * 1024;
/** The JavaScript `ui/` URL: the export's root, from the running script's own URL (`ui/_expo/static/js/web/`). */
const UI = "globalThis.__llmmanUi";
const UI_PRELUDE = `${UI}||(${UI}=new URL("../../../../",document.currentScript.src).href);`;

/** Where the notices of the bundled packages go, next to index.html. */
const NOTICES = "THIRD-PARTY-NOTICES.txt";
/**
 * Packages published without a license file, by their repository: one of
 * the same repository whose LICENSE covers them.
 */
const SAME_REPO = [
  [/github\.com\/(react|facebook)\/react-native/, "react-native"],
  [/github\.com\/expo\/expo\b/, "expo"],
];
const MIT = (holder) => `MIT License

Copyright (c) ${holder}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.`;

execFileSync("npx", ["expo", "export", "-p", "web", "--clear", "--source-maps", "--output-dir", out], {
  stdio: "inherit",
  cwd: root,
  env: { ...process.env, LLMMAN_EXPORT_BASE: PLACEHOLDER },
});

async function files(dir) {
  const all = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) all.push(...(await files(path)));
    else all.push(path);
  }
  return all.sort();
}

/**
 * The app's routes under app/, each as its path's segments, `*` for a
 * dynamic one: `c/[id].tsx` → ["c", "*"], `servers/index.tsx` → ["servers"].
 * Groups like `(drawer)` add no segment; layouts and `+` files are no route.
 */
async function routes(dir = join(root, "app"), at = []) {
  const all = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    if (/^[_+]/.test(entry.name)) continue;
    if (/^\[\.\.\./.test(entry.name))
      throw new Error(`app/: a catch-all route (${entry.name}) has no base to find`);
    if (entry.isDirectory()) {
      const group = /^\(.*\)$/.test(entry.name);
      all.push(...(await routes(join(dir, entry.name), group ? at : [...at, entry.name])));
    } else if (/\.tsx?$/.test(entry.name)) {
      const name = entry.name.replace(/\.tsx?$/, "");
      const path = name === "index" ? at : [...at, name];
      if (path.length) all.push(path.map((s) => (/^\[.*\]$/.test(s) ? "*" : s)));
    }
  }
  return [...new Map(all.map((r) => [r.join("/"), r])).values()].sort();
}

/** A PNG's signature and the chunks that draw it, each kept byte for byte. */
function pixelsOnly(png) {
  const kept = [png.subarray(0, 8)];
  for (let at = 8; at < png.length;) {
    const end = at + 12 + png.readUInt32BE(at);
    const type = png.toString("latin1", at + 4, at + 8);
    if (["IHDR", "PLTE", "tRNS", "IDAT", "IEND"].includes(type)) kept.push(png.subarray(at, end));
    at = end;
  }
  return Buffer.concat(kept);
}

// What each exported image becomes: llmman's mark, a data: URI, or a 404 for
// an unused one (Expo writes every scale of an image; the web asks for 1x).
const images = new Map();
for (const path of await files(join(out, "assets"))) {
  const rel = relative(out, path);
  const bytes = await readFile(path);
  const url = `${PLACEHOLDER}/${rel}`;
  if (createHash("sha256").update(bytes).digest("hex") === MARK.sha256) {
    images.set(url, `${UI}+${JSON.stringify(MARK.served)}`);
  } else if (/\.png$/.test(rel) && bytes.length <= MAX_INLINE) {
    // Without the metadata some carry (expo-router's 48 px arrow is 9 KB
    // of it). Not re-encoded: an encoder's bytes differ between machines,
    // and CI checks the export is the same everywhere.
    const png = pixelsOnly(bytes);
    images.set(url, JSON.stringify(`data:image/png;base64,${png.toString("base64")}`));
  } else {
    images.set(url, null);
  }
}
await rm(join(out, "assets"), { recursive: true, force: true });
await rm(join(out, "metadata.json"), { force: true });
await rm(join(out, "favicon.ico"), { force: true });

/** A package's license file text, or null when it ships none. */
async function licenseFile(dir) {
  const names = (await readdir(dir)).filter((f) => /^licen[cs]e(\.(md|txt))?$/i.test(f)).sort();
  return names.length ? (await readFile(join(dir, names[0]), "utf8")).replace(/\r\n?/g, "\n").trim() : null;
}

/** The license text for a bundled package, from its own file or where SAME_REPO and MIT() say. */
async function licenseText(dir, pkg) {
  const own = await licenseFile(dir);
  if (own) return own;
  const repo = typeof pkg.repository === "string" ? pkg.repository : (pkg.repository?.url ?? "");
  const same = SAME_REPO.find(([re]) => re.test(repo));
  if (same) {
    const text = await licenseFile(join(root, "node_modules", same[1]));
    if (text) return text;
  }
  const author = typeof pkg.author === "string" ? pkg.author : pkg.author?.name;
  if (pkg.license === "MIT" && author) return MIT(author.replace(/\s*[<(].*$/, ""));
  throw new Error(`${pkg.name} ships no license text, and none is known for it`);
}

// The bundled packages, from the source maps, which go: the daemon never
// serves them, and each script's comment naming one goes too.
const packages = new Map();
for (const path of (await files(out)).filter((f) => f.endsWith(".map"))) {
  const map = JSON.parse(await readFile(path, "utf8"));
  // Expo 58 writes indexed maps: one section per module group.
  for (const source of map.sources ?? map.sections.flatMap((s) => s.map.sources)) {
    const at = source.lastIndexOf("node_modules/");
    if (at < 0) continue;
    const parts = source.slice(at + "node_modules/".length).split("/");
    const name = parts[0].startsWith("@") ? `${parts[0]}/${parts[1]}` : parts[0];
    packages.set(join(root, source.slice(0, at), "node_modules", name), name);
  }
  await rm(path);
}
if (!packages.size) throw new Error("no source maps: the export's packages are unknown");
const notices = [];
for (const dir of packages.keys()) {
  if (!(await stat(join(dir, "package.json")).catch(() => null))) throw new Error(`${dir}: no package.json`);
  const pkg = JSON.parse(await readFile(join(dir, "package.json"), "utf8"));
  const license = typeof pkg.license === "string" ? pkg.license : "see below";
  notices.push({
    key: `${pkg.name}@${pkg.version}`,
    text: `${pkg.name} ${pkg.version} (${license})\n\n${await licenseText(dir, pkg)}`,
  });
}
const unique = [...new Map(notices.map((n) => [n.key, n.text])).entries()].sort(([a], [b]) =>
  a < b ? -1 : a > b ? 1 : 0,
);
await writeFile(
  join(out, NOTICES),
  `llmman's web UI includes the following third-party software.\n\n${unique
    .map(([, text]) => `${"=".repeat(72)}\n${text}\n`)
    .join("\n")}`,
);

const escape = (s) => s.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&");
const quoted = new RegExp(`"${escape(PLACEHOLDER)}(/[^"]*)?"`, "g");

for (const path of await files(out)) {
  const rel = relative(out, path);
  if (rel.endsWith(".js")) {
    let text = await readFile(path, "utf8");
    // The source map (dropped above) and its id.
    text = text.replace(/\n\/\/# (sourceMappingURL|debugId)=[^\n]*/g, "");
    if (/\/\/# sourceMappingURL/.test(text)) throw new Error(`${rel} still names a source map`);
    // The app config Expo embeds, as JSON in a string: no base path there.
    text = text.replaceAll(`\\"baseUrl\\":\\"${PLACEHOLDER}\\"`, `\\"baseUrl\\":\\"\\"`);
    text = text.replace(quoted, (whole, rest) => {
      // The router's base path: the directory `ui/` is in, "" at the root.
      if (!rest) return `new URL("..",${UI}).pathname.replace(/\\/$/,"")`;
      if (rest.startsWith("/assets/")) {
        const image = images.get(whole.slice(1, -1));
        if (!image) throw new Error(`${rel} refers to ${rest}, which the web cannot do without`);
        return image;
      }
      if (rest.startsWith("/_expo/")) return `${UI}+${JSON.stringify(rest.slice(1))}`;
      throw new Error(`${rel}: unexpected ${whole}`);
    });
    if (text.includes(PLACEHOLDER)) throw new Error(`${rel} still names ${PLACEHOLDER}`);
    await writeFile(path, UI_PRELUDE + text);
  } else if (rel.endsWith(".css")) {
    const text = await readFile(path, "utf8");
    if (text.includes(PLACEHOLDER)) throw new Error(`${rel} names ${PLACEHOLDER}`);
  } else if (rel !== "index.html" && rel !== NOTICES) {
    throw new Error(`unexpected file in the export: ${rel}`);
  }
}

const ROUTES = await routes();
let html = await readFile(join(out, "index.html"), "utf8");
// The page's stylesheets and scripts, taken out of the markup: a browser's
// preload scanner fetches tags it sees before any script has set the base,
// so at `/c/<id>` it would ask for `/c/ui/…` first. They are added by script
// once the base is in place instead.
const styles = [];
const scripts = [];
html = html
  .replace(/<link rel="preload" href="[^"]*" as="style">\s*/g, "")
  .replace(/<link rel="stylesheet" href="([^"]*)">\s*/g, (_, href) => (styles.push(href), ""))
  .replace(/<script src="([^"]*)" defer><\/script>\s*/g, (_, src) => (scripts.push(src), ""));
const ui = (url) => {
  if (!url.startsWith(`${PLACEHOLDER}/`)) throw new Error(`index.html: unexpected URL ${url}`);
  return `ui/${url.slice(PLACEHOLDER.length + 1)}`;
};
if (!scripts.length) throw new Error("index.html: no scripts found");
// First thing in <head>: the page's base, as described above, then its
// stylesheets. The longest route the address ends with is taken off; with
// none, the page's directory, as a relative URL would have it. Empty
// segments are dropped: `//evil.example/c/x` must not make the base
// `//evil.example/`, another site the page's scripts would then load from.
// Nor may anything else lead off the page's origin. Last, a shell link's
// fragment (`#shell-token=…`) comes off the address before the router
// reads it, which would put it back; lib/page.web.ts takes it from
// `globalThis.__llmmanShellLink`.
const headScript = `<script>(function(){var q=location.pathname,s=q.split("/").filter(function(x){return x}),r=${JSON.stringify(ROUTES)},n=/\\/$/.test(q)?0:1;r.forEach(function(t){if(t.length>=n&&t.length<=s.length&&t.every(function(x,j){return x==="*"||x===s[s.length-t.length+j]}))n=t.length});var h=document.head,b=document.createElement("base"),p="/"+s.slice(0,s.length-n).map(function(x){return x+"/"}).join("");if(new URL(p,location.href).origin!==location.origin)p="/";b.href=p;h.appendChild(b);${JSON.stringify(styles.map(ui))}.forEach(function(s){var l=document.createElement("link");l.rel="stylesheet";l.href=s;h.appendChild(l)});if(/^#shell-token=/.test(location.hash)){globalThis.__llmmanShellLink=location.hash;history.replaceState(history.state,"",location.pathname+location.search)}})()</script>`;
// Where the scripts were, in order, as the deferred scripts they were.
const bodyScript = `<script>${JSON.stringify(scripts.map(ui))}.forEach(function(s){var e=document.createElement("script");e.src=s;e.async=false;document.body.appendChild(e)})</script>`;
html = html
  .replace(/^<!DOCTYPE html>/i, "<!doctype html>")
  .replace(/<meta charset="utf-8" \/>/, (m) => `${m}\n    ${headScript}`)
  .replace(/<\/body>/, `${bodyScript}\n</body>`)
  .replace(
    new RegExp(`<link rel="icon" href="${escape(PLACEHOLDER)}/favicon\\.ico"\\s*/?>`),
    `<link rel="icon" href="ui/${MARK.served}" type="image/png">`,
  );
if (!html.includes(headScript) || !html.includes(bodyScript))
  throw new Error("index.html: no place for the loader");
if (html.includes(PLACEHOLDER) || /(href|src)="\//.test(html))
  throw new Error(`index.html keeps an absolute path:\n${html}`);
// The base the loader sets, run as a browser would at a few addresses: at
// the root, under a gateway's prefix, deep in one of the app's routes, and
// under a prefix named like a route.
for (const [path, base] of [
  ["/", "/"],
  ["/index.html", "/"],
  ["/models", "/"],
  ["/models/hf.co%2Fo%2Fr", "/"],
  ["/c/abc123", "/"],
  ["/c/abc123/", "/"],
  ["/settings/", "/"],
  ["/shell", "/"],
  ["/shell/", "/"],
  ["/team/llmman/", "/team/llmman/"],
  ["/team/llmman/c/abc123", "/team/llmman/"],
  ["/team/llmman/shell/", "/team/llmman/"],
  ["/servers/x/", "/servers/x/"],
  ["/servers/x/models", "/servers/x/"],
  ["/servers/x/c/abc123", "/servers/x/"],
  // Never another origin.
  ["//evil.example/c/abc", "/evil.example/"],
  ["//evil.example/", "/evil.example/"],
  ["///evil.example/models", "/evil.example/"],
  ["/a//b/", "/a/b/"],
]) {
  const head = { appendChild: (el) => el.tagName === "base" && (got = el.href) };
  let got;
  runInNewContext(headScript.replace(/^<script>|<\/script>$/g, ""), {
    location: { pathname: path, href: `http://127.0.0.1:17434${path}`, origin: "http://127.0.0.1:17434" },
    URL,
    document: { head, createElement: (tagName) => ({ tagName }) },
  });
  if (got !== base) throw new Error(`index.html at ${path}: base ${got}, not ${base}`);
}
// A shell link's fragment leaves the address for the app; any other stays.
for (const [hash, link, address] of [
  ["#shell-token=abc", "#shell-token=abc", "/shell?x=1"],
  ["#section", undefined, undefined],
]) {
  const context = {
    location: {
      pathname: "/shell",
      search: "?x=1",
      hash,
      href: "http://127.0.0.1:17434/shell",
      origin: "http://127.0.0.1:17434",
    },
    URL,
    document: { head: { appendChild() {} }, createElement: (tagName) => ({ tagName }) },
    history: { state: null, replaceState: (_s, _t, url) => (replaced = url) },
  };
  let replaced;
  runInNewContext(headScript.replace(/^<script>|<\/script>$/g, ""), context);
  if (context.__llmmanShellLink !== link || replaced !== address)
    throw new Error(`index.html with ${hash}: took ${context.__llmmanShellLink}, address ${replaced}`);
}
await writeFile(join(out, "index.html"), html);

const listing = await files(out);
console.log(`web app in ${out}: ${listing.length} files, relative to the page's base`);
