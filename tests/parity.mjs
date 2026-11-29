// behaviour locks: every number the README and the Results tab quote.
import * as E from "../docs/eval.js";

let failed = 0;
function ok(c, name) { if (!c) { failed++; console.error("FAIL " + name); } }
const eq = (a, b, name) => ok(JSON.stringify(a) === JSON.stringify(b), `${name}: got ${JSON.stringify(a)}, want ${JSON.stringify(b)}`);

eq(E.table("dev", 2), [{"m":0,"vocab":256,"tokPerByte":1,"perToken":2.367,"bpb":3.415},{"m":64,"vocab":320,"tokPerByte":0.621,"perToken":3.111,"bpb":2.785},{"m":128,"vocab":384,"tokPerByte":0.527,"perToken":3.388,"bpb":2.577},{"m":256,"vocab":512,"tokPerByte":0.456,"perToken":3.645,"bpb":2.397},{"m":512,"vocab":768,"tokPerByte":0.39,"perToken":4.053,"bpb":2.28},{"m":1024,"vocab":1280,"tokPerByte":0.342,"perToken":4.489,"bpb":2.216}], "table dev order 2");
eq(E.best("dev", 2), {"byToken":0,"byByte":1024,"worstByte":0}, "best vocabulary dev order 2");
eq(E.table("dev", 3), [{"m":0,"vocab":256,"tokPerByte":1,"perToken":1.899,"bpb":2.74},{"m":64,"vocab":320,"tokPerByte":0.621,"perToken":2.495,"bpb":2.234},{"m":128,"vocab":384,"tokPerByte":0.527,"perToken":2.844,"bpb":2.163},{"m":256,"vocab":512,"tokPerByte":0.456,"perToken":3.24,"bpb":2.131},{"m":512,"vocab":768,"tokPerByte":0.39,"perToken":3.814,"bpb":2.145},{"m":1024,"vocab":1280,"tokPerByte":0.342,"perToken":4.397,"bpb":2.17}], "table dev order 3");
eq(E.best("dev", 3), {"byToken":0,"byByte":256,"worstByte":0}, "best vocabulary dev order 3");
eq(E.table("held", 2), [{"m":0,"vocab":256,"tokPerByte":1,"perToken":2.663,"bpb":3.843},{"m":64,"vocab":320,"tokPerByte":0.68,"perToken":3.497,"bpb":3.43},{"m":128,"vocab":384,"tokPerByte":0.585,"perToken":3.921,"bpb":3.309},{"m":256,"vocab":512,"tokPerByte":0.511,"perToken":4.398,"bpb":3.244},{"m":512,"vocab":768,"tokPerByte":0.451,"perToken":4.991,"bpb":3.25},{"m":1024,"vocab":1280,"tokPerByte":0.405,"perToken":5.712,"bpb":3.334}], "table held order 2");
eq(E.best("held", 2), {"byToken":0,"byByte":256,"worstByte":0}, "best vocabulary held order 2");
eq(E.table("held", 3), [{"m":0,"vocab":256,"tokPerByte":1,"perToken":2.314,"bpb":3.338},{"m":64,"vocab":320,"tokPerByte":0.68,"perToken":3.173,"bpb":3.112},{"m":128,"vocab":384,"tokPerByte":0.585,"perToken":3.732,"bpb":3.149},{"m":256,"vocab":512,"tokPerByte":0.511,"perToken":4.342,"bpb":3.202},{"m":512,"vocab":768,"tokPerByte":0.451,"perToken":5.043,"bpb":3.285},{"m":1024,"vocab":1280,"tokPerByte":0.405,"perToken":5.804,"bpb":3.387}], "table held order 3");
eq(E.best("held", 3), {"byToken":0,"byByte":64,"worstByte":1024}, "best vocabulary held order 3");
eq(E.charsMutant("dev", 3), [{"m":0,"bpb":2.74,"bpbChars":2.864},{"m":64,"bpb":2.234,"bpbChars":2.335},{"m":128,"bpb":2.163,"bpbChars":2.261},{"m":256,"bpb":2.131,"bpbChars":2.227},{"m":512,"bpb":2.145,"bpbChars":2.243},{"m":1024,"bpb":2.17,"bpbChars":2.269}], "bytes vs characters, dev");
eq(E.charsMutant("held", 3).map((r) => r.bpb === r.bpbChars), [true,true,true,true,true,true], "bytes equal characters on the ASCII held-out text");
eq(E.leak(3), [{"m":0,"val":2.74,"train":2.645},{"m":64,"val":2.234,"train":1.793},{"m":128,"val":2.163,"train":1.401},{"m":256,"val":2.131,"train":1.074},{"m":512,"val":2.145,"train":0.817},{"m":1024,"val":2.17,"train":0.636}], "scoring on the training text");
eq(E.dataSize(2), [{"frac":0.25,"rows":[{"m":0,"bpb":3.508},{"m":64,"bpb":2.975},{"m":128,"bpb":2.874},{"m":256,"bpb":2.833},{"m":512,"bpb":2.867},{"m":1024,"bpb":3.004}],"best":256},{"frac":0.5,"rows":[{"m":0,"bpb":3.474},{"m":64,"bpb":2.893},{"m":128,"bpb":2.72},{"m":256,"bpb":2.621},{"m":512,"bpb":2.591},{"m":1024,"bpb":2.615}],"best":512},{"frac":1,"rows":[{"m":0,"bpb":3.415},{"m":64,"bpb":2.785},{"m":128,"bpb":2.577},{"m":256,"bpb":2.397},{"m":512,"bpb":2.28},{"m":1024,"bpb":2.216}],"best":1024}], "data size sweep order 2");
eq(E.dataSize(3), [{"frac":0.25,"rows":[{"m":0,"bpb":2.942},{"m":64,"bpb":2.718},{"m":128,"bpb":2.745},{"m":256,"bpb":2.798},{"m":512,"bpb":2.875},{"m":1024,"bpb":2.998}],"best":64},{"frac":0.5,"rows":[{"m":0,"bpb":2.861},{"m":64,"bpb":2.496},{"m":128,"bpb":2.484},{"m":256,"bpb":2.498},{"m":512,"bpb":2.549},{"m":1024,"bpb":2.612}],"best":128},{"frac":1,"rows":[{"m":0,"bpb":2.74},{"m":64,"bpb":2.234},{"m":128,"bpb":2.163},{"m":256,"bpb":2.131},{"m":512,"bpb":2.145},{"m":1024,"bpb":2.17}],"best":256}], "data size sweep order 3");
eq([E.trainBytes(0.25), E.trainBytes(0.5), E.trainBytes(1)], [33465,67222,135473], "training slice sizes in bytes");

// headline properties
for (const on of ["dev", "held"]) for (const o of E.ORDERS) {
  const t = E.table(on, o);
  ok(t.every((r, i) => i === 0 || r.perToken > t[i - 1].perToken), on + " order " + o + ": loss per token rises with every extra merge");
  ok(t.every((r, i) => i === 0 || r.tokPerByte < t[i - 1].tokPerByte), on + " order " + o + ": tokens per byte falls with every extra merge");
  ok(E.best(on, o).byToken === 0 && E.best(on, o).byByte !== 0, on + " order " + o + ": per-token loss picks bytes, bits per byte does not");
}
ok(E.best("dev", 3).worstByte === 0 && E.best("held", 3).worstByte === 1024, "worst vocabulary by bits per byte differs between the sets for the trigram");
for (const o of E.ORDERS) { const d = E.dataSize(o); ok(d[0].best < d[1].best && d[1].best < d[2].best, "order " + o + ": the best vocabulary grows with the training data"); }
ok(E.leak(3).every((r, i, a) => r.train < r.val && (i === 0 || r.train < a[i - 1].train)), "on the training text more merges always look better");
ok(E.charsMutant("dev", 3).every((r) => r.bpbChars > r.bpb), "characters give a larger number than bytes on the dev text");
console.log(failed ? `parity: ${failed} FAILURES` : "parity: all locks hold");
process.exit(failed ? 1 : 0);
