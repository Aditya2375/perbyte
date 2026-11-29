import * as E from "../docs/eval.js";
// browser end-to-end: serve docs/, drive the real page, assert the engine runs in-browser
// and the interactive flows work. needs @playwright/test.
import { createServer } from "node:http";
import { readFileSync } from "node:fs";
import { join, extname } from "node:path";
import { chromium } from "@playwright/test";

const root = new URL("..", import.meta.url).pathname;
const docs = join(root, "docs");
const MIME = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml" };
const server = createServer((req, res) => {
  const path = join(docs, req.url === "/" ? "index.html" : decodeURIComponent(req.url.split("?")[0]));
  let body;
  try { body = readFileSync(path); } catch { res.writeHead(404); res.end("nope"); return; }
  res.writeHead(200, { "content-type": MIME[extname(path)] || "application/octet-stream" });
  res.end(body);
});
await new Promise((r) => server.listen(0, r));
const base = `http://127.0.0.1:${server.address().port}/`;

let failed = 0;
function ok(cond, name) { if (cond) console.log("ok - " + name); else { failed++; console.error("FAIL " + name); } }

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(base);
  await page.waitForSelector("#trace");
  const TR = () => page.textContent("#trace"), ST = () => page.textContent("#status");
  ok(errors.length === 0, "page loads with no JS errors" + (errors.length ? ": " + errors[0] : ""));
  ok(!/null|undefined|NaN/.test((await TR()) + (await ST())), "no stray null or undefined on the playground");
  const bpb = async () => +(/bits per byte ([\d.]+)/.exec(await ST())[1]), npt = async () => +(/nats per token ([\d.]+)/.exec(await ST())[1]);
  await page.selectOption("#m-select", "0"); await page.selectOption("#o-select", "3");
  ok((await ST()).includes("tokens per byte 1.000"), "bytes only is one token per byte: " + (await ST()));
  const e0 = E.evaluate("dev", 0, 3);
  ok(Math.abs((await bpb()) - e0.bpb) < 0.0006 && Math.abs((await npt()) - e0.perToken) < 0.0006, "status equals Node at 0 merges");
  const n0 = await npt(), b0 = await bpb();
  await page.selectOption("#m-select", "256");
  const e256 = E.evaluate("dev", 256, 3);
  ok(Math.abs((await bpb()) - e256.bpb) < 0.0006, "status equals Node at 256 merges");
  ok((await npt()) > n0 && (await bpb()) < b0, "more merges: loss per token up, bits per byte down");
  ok((await TR()).includes("bits per token") && /\[[^\]]*\][\d.]+/.test(await TR()), "tokens are shown with their cost");
  await page.selectOption("#t-select", "held0"); ok((await TR()).includes("Carol text"), "held-out snippet scored against the Carol text");
  ok(Math.abs((await bpb()) - E.evaluate("held", 256, 3).bpb) < 0.0006, "held-out status equals Node");
  await page.selectOption("#o-select", "2");
  ok(Math.abs((await bpb()) - E.evaluate("held", 256, 2).bpb) < 0.0006, "bigram status equals Node");
  ok((await page.$$eval("#trace *", (e) => e.length)) === 0, "the view has no child elements (all text)");

  // results are built on demand
  await page.click('[data-tab="results"]');
  await page.waitForSelector("#results-grid table", { timeout: 60000 });
  ok((await page.$$eval("#results-grid table", (t) => t.length)) === 5, "results lists five tables");
  ok(!/null|undefined|NaN/.test(await page.textContent("#results-grid")), "results contain no null, undefined or NaN");
  const rows = await page.$$eval("#results-grid table", (t) => t.map((x) => [...x.querySelectorAll("tbody tr")].map((r) => [...r.children].map((c) => c.textContent))));
  const want1 = []; for (const [l, on] of [["Dev", "dev"], ["Held-out", "held"]]) for (const o of E.ORDERS) for (const r of E.table(on, o)) want1.push([l, o === 2 ? "bigram" : "trigram", r.m, r.vocab, r.tokPerByte, r.perToken, r.bpb].map(String));
  ok(JSON.stringify(rows[0]) === JSON.stringify(want1), "table 1 equals Node (all " + want1.length + " rows)");
  const want2 = []; for (const [l, on] of [["Dev", "dev"], ["Held-out", "held"]]) for (const o of E.ORDERS) { const b = E.best(on, o); want2.push([l, o === 2 ? "bigram" : "trigram", b.byToken, b.byByte, b.worstByte].map(String)); }
  ok(JSON.stringify(rows[1]) === JSON.stringify(want2), "table 2 equals Node");
  const want3 = []; for (const o of E.ORDERS) for (const d of E.dataSize(o)) want3.push([o === 2 ? "bigram" : "trigram", Math.round(E.trainBytes(d.frac) / 1000) + " KB", d.best, ...d.rows.map((r) => r.bpb)].map(String));
  ok(JSON.stringify(rows[2]) === JSON.stringify(want3), "table 3 equals Node");
  ok(JSON.stringify(rows[3].map((r) => r.slice(0, 3))) === JSON.stringify(E.charsMutant("dev", 3).map((r) => [r.m, r.bpb, r.bpbChars].map(String))), "table 4 equals Node");
  ok(JSON.stringify(rows[4]) === JSON.stringify(E.leak(3).map((r) => [r.m, r.val, r.train].map(String))), "table 5 equals Node");

  // deep link and fallbacks
  const d = await browser.newPage();
  await d.goto(base + "#play/dev2/512/2"); await d.waitForSelector("#trace");
  ok((await d.$eval("#t-select", (e) => e.value)) === "dev2" && (await d.$eval("#m-select", (e) => e.value)) === "512" && (await d.$eval("#o-select", (e) => e.value)) === "2", "deep link selects snippet, merges and model");
  await d.close();
  const f = await browser.newPage();
  await f.goto(base + "#play/zzz/999/9"); await f.waitForSelector("#trace");
  ok((await f.$eval("#m-select", (e) => e.value)) === "256" && (await f.$eval("#o-select", (e) => e.value)) === "3" && !/zzz/.test(await f.textContent("#trace")), "unknown deep-link values fall back to defaults");
  await f.close();

  // narrow screens, including after a state change
  const m = await browser.newPage({ viewport: { width: 390, height: 800 } });
  for (const hash of ["#play/dev1/1024/3", "#results", "#method"]) {
    await m.goto(base + hash); await m.waitForSelector(hash === "#results" ? "#results-grid table" : "#trace", { state: "attached", timeout: 60000 });
    if (hash.startsWith("#play")) { await m.selectOption("#m-select", "64"); ok((await m.$eval("#o-select", (e) => e.getBoundingClientRect().width)) > 150, "controls stay usable after a change"); }
    const o = await m.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    ok(o <= 0, `no horizontal overflow at 390px on ${hash}: ${o}`);
  }
  await m.setViewportSize({ width: 320, height: 800 });
  for (const hash of ["#play/dev1/1024/3", "#results"]) {
    await m.goto(base + hash); await m.waitForSelector(hash === "#results" ? "#results-grid table" : "#trace", { state: "attached", timeout: 60000 });
    const o = await m.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    ok(o <= 0, `no horizontal overflow at 320px on ${hash}: ${o}`);
  }
  await m.close();
  await page.click('[data-tab="method"]');
  ok((await page.textContent("#tab-method")).includes("No model weights, no network"), "method tab states there are no model weights and no network");
} finally {
  // cold deep links must land at the top, with the first panel element below the sticky header, at phone widths too
  for (const width of [1100, 390, 320]) for (const hash of ["#results", "#method"]) {
    const cc = await browser.newPage({ viewport: { width, height: 800 } });
    await cc.goto(base + hash);
    await cc.waitForSelector(hash === "#results" ? "#tab-results:not(.hidden) table" : ".panel:not(.hidden)", { timeout: 60000 }); await cc.waitForTimeout(250);
    const rr = await cc.evaluate(() => { const hd = document.querySelector("header").getBoundingClientRect().bottom, el = document.querySelector(".panel:not(.hidden)").firstElementChild.getBoundingClientRect(); return { y: Math.round(scrollY), hd: Math.round(hd), top: Math.round(el.top) }; });
    ok(rr.y === 0 && rr.top >= rr.hd - 1, `cold ${hash} at ${width}px starts at the top, first panel element below the header: ${JSON.stringify(rr)}`);
    await cc.close();
  }

  await browser.close();
  server.close();
}
console.log(failed ? `browser: ${failed} FAILURES` : "browser: all flows pass");
process.exit(failed ? 1 : 0);
