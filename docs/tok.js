// Byte-level BPE, trained from scratch. Pre-tokenisation keeps a word's leading space with the word.
const SPLIT = / ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const enc = new TextEncoder(), dec = new TextDecoder("utf-8", { fatal: false });
export const pretokenize = (text) => text.match(SPLIT) || [];
const key = (a, b) => a * 4096 + b;

// Train up to `merges` merges. Counts come from unique words weighted by frequency, so it is fast.
export function train(text, merges) {
  const freq = new Map();
  for (const w of pretokenize(text)) freq.set(w, (freq.get(w) || 0) + 1);
  const words = [...freq.entries()].map(([w, c]) => ({ s: [...enc.encode(w)], c }));
  const list = [];
  for (let m = 0; m < merges; m++) {
    const counts = new Map();
    for (const { s, c } of words) for (let i = 0; i + 1 < s.length; i++) { const k = key(s[i], s[i + 1]); counts.set(k, (counts.get(k) || 0) + c); }
    let best = -1, bc = 0;
    for (const [k, c] of counts) if (c > bc || (c === bc && k < best)) { best = k; bc = c; }
    if (bc < 2) break;
    const a = Math.floor(best / 4096), b = best % 4096, id = 256 + m;
    list.push([a, b]);
    for (const w of words) {
      const s = w.s; let j = 0; const out = [];
      for (let i = 0; i < s.length; i++) { if (i + 1 < s.length && s[i] === a && s[i + 1] === b) { out.push(id); i++; } else out.push(s[i]); }
      w.s = out;
    }
  }
  return makeTokenizer(list);
}

export function makeTokenizer(list) {
  const rank = new Map(list.map(([a, b], i) => [key(a, b), i]));
  const bytes = []; for (let i = 0; i < 256; i++) bytes.push([i]);
  list.forEach(([a, b]) => bytes.push([...bytes[a], ...bytes[b]]));
  const cache = new Map();
  function encodeWord(w, limit) {
    const ck = limit + ":" + w; if (cache.has(ck)) return cache.get(ck);
    let s = [...enc.encode(w)];
    for (;;) {
      let br = Infinity, bi = -1;
      for (let i = 0; i + 1 < s.length; i++) { const r = rank.get(key(s[i], s[i + 1])); if (r !== undefined && r < limit && r < br) { br = r; bi = i; } }
      if (bi < 0) break;
      s = [...s.slice(0, bi), 256 + br, ...s.slice(bi + 2)];
    }
    cache.set(ck, s); return s;
  }
  return {
    size: 256 + list.length, merges: list.length, list,
    // encode using only the first `limit` merges (merge lists are nested, so one training gives every smaller vocabulary)
    encode(text, limit = list.length) { const out = []; for (const w of pretokenize(text)) for (const t of encodeWord(w, limit)) out.push(t); return out; },
    decode(ids) { return dec.decode(Uint8Array.from(ids.flatMap((t) => bytes[t]))); },
    bytesOf(id) { return bytes[id].length; },
    piece(id) { return dec.decode(Uint8Array.from(bytes[id])); },
  };
}
export const byteLength = (s) => enc.encode(s).length;
