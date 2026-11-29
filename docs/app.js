import * as E from "./eval.js";
import { byteLength } from "./tok.js";

const $ = (sel) => document.querySelector(sel);
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === "text") el.textContent = v; else el.setAttribute(k, v); }
  for (const kid of kids.flat(9)) if (kid !== null && kid !== undefined) el.append(kid);
  return el;
}
function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); }
function into(sel, ...kids) { const el = $(sel); clear(el); el.append(...kids.flat(9).filter((k) => k !== null && k !== undefined)); return el; }

// ---------- playground ----------
const snippets = (text, name, set) => { const ls = text.split("\n").filter((l) => l.trim().length > 40); return [0.1, 0.4, 0.7, 0.9].map((f, i) => { const k = Math.floor(ls.length * f); return { id: `${set}${i}`, set, label: `${name}, snippet ${i + 1}`, text: ls[k] + "\n" + ls[k + 1] }; }); };
const SNIPS = [...snippets(E.TEXTS.dev, "Alice (dev)", "dev"), ...snippets(E.TEXTS.held, "A Christmas Carol (held-out)", "held")].slice(0, 6);
const SN = Object.fromEntries(SNIPS.map((s) => [s.id, s]));
const S = { snip: SNIPS[0].id, m: 256, order: 3 };
const fmt = (s) => s.replace(/\n/g, "⏎").replace(/ /g, "·");

function initPlay() {
  const t = $("#t-select"); for (const s of SNIPS) t.append(h("option", { value: s.id, text: s.label }));
  const m = $("#m-select"); for (const v of E.MS) m.append(h("option", { value: String(v), text: v === 0 ? "bytes only (vocabulary 256)" : `${v} merges (vocabulary ${256 + v})` }));
  const o = $("#o-select"); for (const v of E.ORDERS) o.append(h("option", { value: String(v), text: v === 2 ? "bigram model" : "trigram model" }));
  for (const [el, key] of [[t, "snip"], [m, "m"], [o, "order"]]) el.addEventListener("change", () => { S[key] = key === "snip" ? el.value : +el.value; draw(); setHash(); });
}
function draw() {
  const sn = SN[S.snip];
  $("#t-select").value = S.snip; $("#m-select").value = String(S.m); $("#o-select").value = String(S.order);
  const tk = E.tokenizer(), ids = tk.encode(sn.text, S.m), nats = E.model(S.m, S.order).each(ids), bytes = byteLength(sn.text);
  const bits = nats.reduce((a, b) => a + b, 0) / Math.LN2;
  const full = E.evaluate(sn.set, S.m, S.order);
  const out = [`snippet (${bytes} bytes)`, sn.text, "", `tokens at ${S.m} merges: ${ids.length}   (each token shown as text, then its cost in bits; · is a space, ⏎ a newline)`, ids.map((t, i) => `[${fmt(tk.piece(t))}]${(nats[i] / Math.LN2).toFixed(1)}`).join(" "), "",
    `this snippet:  ${ids.length} tokens, ${bits.toFixed(1)} bits, ${(bits / ids.length).toFixed(2)} bits per token, ${(bits / bytes).toFixed(2)} bits per byte`,
    `whole ${sn.set === "dev" ? "Alice validation text" : "Carol text"}:  ${full.tokPerByte.toFixed(3)} tokens per byte, ${full.perToken.toFixed(3)} nats per token, ${full.bpb.toFixed(3)} bits per byte`,
    "(the snippet is scored on its own, with no earlier text as context)"];
  into("#trace", document.createTextNode(out.join("\n")));
  into("#status", ...[["tokens", ids.length], ["tokens per byte", full.tokPerByte.toFixed(3)], ["nats per token", full.perToken.toFixed(3)], ["bits per byte", full.bpb.toFixed(3)]].map(([k, x]) => h("span", { class: "chip", text: `${k} ${x}` })));
}

// ---------- results ----------
function results() {
  const table = (title, head, rows, note) => [h("h2", { text: title }), h("div", { class: "table-scroll" }, h("table", {}, h("thead", {}, h("tr", {}, head.map((t) => h("th", { text: t })))), h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c) => h("td", { text: String(c) }))))))), note ? h("p", { class: "fine", text: note }) : null];
  const out = [];
  const r1 = []; for (const [l, on] of [["Dev", "dev"], ["Held-out", "held"]]) for (const o of E.ORDERS) for (const r of E.table(on, o)) r1.push([l, o === 2 ? "bigram" : "trigram", r.m, r.vocab, r.tokPerByte, r.perToken, r.bpb]);
  out.push(...table("1. The same models, scored two ways", ["Set", "Model", "Merges", "Vocabulary", "Tokens per byte", "Nats per token", "Bits per byte"], r1,
    "Nats per token rises with every extra merge, on both sets and both models. Bits per byte falls first and, for the trigram, turns back up."));
  const r2 = []; for (const [l, on] of [["Dev", "dev"], ["Held-out", "held"]]) for (const o of E.ORDERS) { const b = E.best(on, o); r2.push([l, o === 2 ? "bigram" : "trigram", b.byToken, b.byByte, b.worstByte]); }
  out.push(...table("2. Which number of merges each metric picks", ["Set", "Model", "Best by nats per token", "Best by bits per byte", "Worst by bits per byte"], r2,
    "Loss per token always picks bytes only (0 merges). By bits per byte that is the worst choice on three of the four rows. On the held-out trigram the largest vocabulary is the worst."));
  const r3 = []; for (const o of E.ORDERS) for (const d of E.dataSize(o)) r3.push([o === 2 ? "bigram" : "trigram", Math.round(E.trainBytes(d.frac) / 1000) + " KB", d.best, ...d.rows.map((r) => r.bpb)]);
  out.push(...table("3. Training data size moves the best vocabulary (dev bits per byte)", ["Model", "Training text", "Best merges", ...E.MS.map((m) => m + " merges")], r3,
    "With more training text the best vocabulary gets larger, because large vocabularies need more data per token to estimate. The tokenizer is retrained on each slice."));
  const r4 = E.charsMutant("dev", 3).map((r) => [r.m, r.bpb, r.bpbChars, round2(r.bpbChars / r.bpb)]);
  out.push(...table("4. Wrong way 1: divide by characters instead of bytes (dev, trigram)", ["Merges", "Bits per byte", "Bits per character", "Ratio"], r4,
    "The dev text has curly quotes that take three bytes each, so the two denominators differ by about 4.6%. The ratio is the same at every vocabulary size, so this mistake does not change a ranking within a text but it does change the value, and the held-out text is plain ASCII where it changes nothing."));
  const r5 = E.leak(3).map((r) => [r.m, r.val, r.train]);
  out.push(...table("5. Wrong way 2: score on the training text (trigram, bits per byte)", ["Merges", "Validation text", "Training text"], r5,
    "A model with a bigger vocabulary memorises more of its training text, so scored on that text it looks better and better. On unseen text the same models turn back up."));
  into("#results-grid", out);
}
const round2 = (x) => Math.round(x * 100) / 100;

// ---------- routing: #play/<snippet>/<merges>/<order> ----------
function setHash() { if (!location.hash || location.hash.startsWith("#play")) history.replaceState(null, "", `#play/${S.snip}/${S.m}/${S.order}`); }
function parse(hash) {
  const [tab, sn, m, o] = hash.slice(1).split("/");
  if (tab !== "play" || !sn) return;
  if (SN[sn]) S.snip = sn; if (E.MS.includes(+m) && /^\d+$/.test(m || "")) S.m = +m; if (E.ORDERS.includes(+o) && /^\d$/.test(o || "")) S.order = +o;
}
let built = false;
function route() {
  const name = ["play", "results", "method"].includes(location.hash.slice(1).split("/")[0]) ? location.hash.slice(1).split("/")[0] : "play";
  if (name === "play") { parse(location.hash); draw(); }
  if (name === "results" && !built) { built = true; results(); }
  for (const a of document.querySelectorAll("nav .tab")) a.classList.toggle("on", a.dataset.tab === name);
  for (const s of document.querySelectorAll(".panel")) s.classList.toggle("hidden", s.id !== `tab-${name}`);
}
initPlay(); parse(location.hash); draw();
addEventListener("hashchange", route);
route();
