// Studies: the same models scored per token and per byte.
import { ALICE, CAROL } from "./corpus.js";
import { train, byteLength } from "./tok.js";
import { NGram } from "./lm.js";

export const round = (x, d = 3) => Math.round(x * 10 ** d) / 10 ** d;
export const MS = [0, 64, 128, 256, 512, 1024], ORDERS = [2, 3], FRACS = [0.25, 0.5, 1];
const cut = ALICE.indexOf("\n", Math.floor(ALICE.length * 0.9));
export const TRAIN = ALICE.slice(0, cut), VAL = ALICE.slice(cut + 1);
export const TEXTS = { dev: VAL, held: CAROL };
const trainText = (frac) => { if (frac >= 1) return TRAIN; const c = TRAIN.indexOf("\n", Math.floor(TRAIN.length * frac)); return TRAIN.slice(0, c); };

const toks = new Map(), models = new Map(), enc = new Map();
export function tokenizer(frac = 1) { if (!toks.has(frac)) toks.set(frac, train(trainText(frac), 1024)); return toks.get(frac); }
function encoded(frac, m, which, text) { const k = `${frac}:${m}:${which}`; if (!enc.has(k)) enc.set(k, tokenizer(frac).encode(text, m)); return enc.get(k); }
export function model(m, order, frac = 1) {
  const k = `${frac}:${m}:${order}`;
  if (!models.has(k)) models.set(k, new NGram(order, 256 + m, encoded(frac, m, "train", trainText(frac))));
  return models.get(k);
}
// score a text with the model for (m, order). `on` picks the text: "dev" (Alice validation), "held" (Carol), "leak" (the training text itself).
export function evaluate(on, m, order, frac = 1) {
  const text = on === "leak" ? trainText(frac) : TEXTS[on];
  const t = encoded(frac, m, on, text), nll = model(m, order, frac).nll(t), bytes = byteLength(text), chars = [...text].length;
  return { tokens: t.length, bytes, chars, nll, perToken: nll / t.length, tokPerByte: t.length / bytes, bpb: nll / Math.LN2 / bytes, bpbChars: nll / Math.LN2 / chars };
}
export function table(on, order) { return MS.map((m) => { const e = evaluate(on, m, order); return { m, vocab: 256 + m, tokPerByte: round(e.tokPerByte), perToken: round(e.perToken), bpb: round(e.bpb) }; }); }
export const argmin = (rows, f) => rows.reduce((b, r) => (r[f] < b[f] ? r : b)).m;
export function best(on, order) { const t = table(on, order); return { byToken: argmin(t, "perToken"), byByte: argmin(t, "bpb"), worstByte: t.reduce((b, r) => (r.bpb > b.bpb ? r : b)).m }; }
export function charsMutant(on, order) { return MS.map((m) => { const e = evaluate(on, m, order); return { m, bpb: round(e.bpb), bpbChars: round(e.bpbChars) }; }); }
export function leak(order) { return MS.map((m) => ({ m, val: round(evaluate("dev", m, order).bpb), train: round(evaluate("leak", m, order).bpb) })); }
export function dataSize(order) { return FRACS.map((f) => { const r = MS.map((m) => ({ m, bpb: round(evaluate("dev", m, order, f).bpb) })); return { frac: f, rows: r, best: argmin(r, "bpb") }; }); }
export const trainBytes = (frac = 1) => byteLength(trainText(frac));
