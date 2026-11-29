// unit tests: tokenizer, n-gram model, scoring.
import { pretokenize, train, makeTokenizer, byteLength } from "../docs/tok.js";
import { NGram, WEIGHTS } from "../docs/lm.js";
import * as E from "../docs/eval.js";
import { ALICE, CAROL } from "../docs/corpus.js";

let failed = 0;
function ok(c, name) { if (!c) { failed++; console.error("FAIL " + name); } }
const eq = (a, b, name) => ok(JSON.stringify(a) === JSON.stringify(b), `${name}: got ${JSON.stringify(a)}, want ${JSON.stringify(b)}`);
const close = (a, b, name, tol = 1e-9) => ok(Math.abs(a - b) <= tol, `${name}: got ${a}, want ${b}`);

// pre-tokenisation covers the text exactly
for (const [n, t] of [["alice", ALICE], ["carol", CAROL]]) ok(pretokenize(t).join("") === t, `pretokenize covers ${n} exactly`);
eq(pretokenize("Hi  there, 42!"), ["Hi", " ", " there", ",", " 42", "!"], "pretokenize keeps the leading space with the word and splits runs of spaces");

// tokenizer on a tiny text
const tiny = train("ab ab ab", 10);
eq(tiny.list[0], [97, 98], "first merge is the most frequent pair (a,b)");
ok(tiny.merges <= 2, "training stops when no pair repeats: " + tiny.merges);
eq(tiny.decode(tiny.encode("ab ab ab")), "ab ab ab", "tiny round trip");
const tk = E.tokenizer();
eq(tk.merges, 1024, "1024 merges learned from the training text");
eq(tk.encode("hi", 0), [104, 105], "zero merges is raw bytes");
eq(tk.encode("\u201c", 0).length, 3, "a curly quote is three bytes");
for (const m of E.MS) for (const [n, t] of [["val", E.TEXTS.dev], ["carol", E.TEXTS.held], ["curly", "\u201cWhat?\u201d \u2014 na\u00efve caf\u00e9"]]) ok(tk.decode(tk.encode(t, m)) === t, `round trip at ${m} merges on ${n}`);
const sample = E.TEXTS.dev.slice(0, 2000); for (const m of [64, 512]) eq(tk.encode(sample, m).reduce((n, t) => n + tk.bytesOf(t), 0), byteLength(sample), `token byte lengths add up at ${m} merges`);
ok(tk.encode(E.TEXTS.dev, 512).length < tk.encode(E.TEXTS.dev, 64).length, "more merges, fewer tokens");
eq(train(E.TRAIN.slice(0, 20000), 50).list, train(E.TRAIN.slice(0, 20000), 50).list, "training is deterministic");
eq(makeTokenizer(tk.list.slice(0, 5)).encode("the cat", 5), tk.encode("the cat", 5), "a tokenizer made from the first merges encodes like the full one limited to them");

// n-gram model is a distribution
const seq = tk.encode(E.TRAIN.slice(0, 30000), 64);
for (const order of [1, 2, 3]) {
  const lm = new NGram(order, 320, seq);
  for (const ctx of [[undefined, undefined], [seq[10], undefined], [seq[10], seq[9]], [300, 301]]) {
    let s = 0; for (let t = 0; t < 320; t++) s += lm.prob(t, ctx[0], ctx[1]);
    close(s, 1, `order ${order} probabilities sum to 1 for context ${ctx}`, 1e-9);
  }
}
for (const o of [1, 2, 3]) close(WEIGHTS[o].reduce((a, b) => a + b, 0), 1, `weights for order ${o} sum to 1`);
// unigram on raw bytes against an independent calculation
{
  const train0 = [...new TextEncoder().encode(E.TRAIN.slice(0, 20000))], test0 = [...new TextEncoder().encode(E.TEXTS.dev.slice(0, 3000))];
  const cnt = new Array(256).fill(0); for (const b of train0) cnt[b]++;
  let want = 0; for (const b of test0) want -= Math.log(0.02 / 256 + 0.98 * (cnt[b] / train0.length));
  close(new NGram(1, 256, train0).nll(test0), want, "unigram nll matches an independent calculation", 1e-6);
}
{
  const lm = new NGram(3, 320, seq), part = seq.slice(0, 50);
  close(lm.each(part).reduce((a, b) => a + b, 0), lm.nll(part), "per-token costs add up to the total", 1e-9);
}

// scoring
{
  const e = E.evaluate("dev", 0, 2);
  eq(e.tokPerByte, 1, "bytes-only vocabulary has one token per byte");
  close(e.bpb * Math.LN2 * e.bytes, e.nll, "bits per byte times bytes is the total loss");
  close(e.perToken * e.tokens, e.nll, "loss per token times tokens is the total loss");
  ok(e.bytes > e.chars, "the dev text has multi-byte characters");
  eq(E.evaluate("held", 0, 2).bytes, E.evaluate("held", 0, 2).chars, "the held-out text is ASCII");
  ok(e.bpbChars > e.bpb, "dividing by characters gives a larger number when bytes exceed characters");
  ok(E.evaluate("leak", 1024, 3).bpb < E.evaluate("dev", 1024, 3).bpb, "the training text scores better than unseen text");
}
ok(E.trainBytes(0.25) < E.trainBytes(0.5) && E.trainBytes(0.5) < E.trainBytes(1), "training slices grow");
eq(E.table("dev", 3).length, 6, "six vocabulary sizes");

console.log(failed ? `unit: ${failed} FAILURES` : "unit: all tests pass");
process.exit(failed ? 1 : 0);
