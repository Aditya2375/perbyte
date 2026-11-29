// Interpolated n-gram model over token ids, with weights fixed in advance (not tuned).
// order 1: unigram. order 2: bigram. order 3: trigram. A uniform floor keeps every token possible.
export const WEIGHTS = { 1: [0.02, 0.98], 2: [0.01, 0.09, 0.9], 3: [0.01, 0.04, 0.25, 0.7] }; // [uniform, unigram, bigram, trigram]

export class NGram {
  constructor(order, vocab, tokens) {
    this.order = order; this.V = vocab; this.w = WEIGHTS[order];
    this.uni = new Float64Array(vocab); this.total = tokens.length;
    this.bi = new Map(); this.biCtx = new Map(); this.tri = new Map(); this.triCtx = new Map();
    const inc = (m, k) => m.set(k, (m.get(k) || 0) + 1);
    for (let i = 0; i < tokens.length; i++) {
      this.uni[tokens[i]]++;
      if (i >= 1) { inc(this.bi, tokens[i - 1] * 4096 + tokens[i]); inc(this.biCtx, tokens[i - 1]); }
      if (i >= 2) { inc(this.tri, (tokens[i - 2] * 4096 + tokens[i - 1]) * 4096 + tokens[i]); inc(this.triCtx, tokens[i - 2] * 4096 + tokens[i - 1]); }
    }
  }
  // probability of token t given up to two previous tokens (undefined when there is none)
  prob(t, p1, p2) {
    const parts = [[this.w[0], 1 / this.V]];
    if (this.order >= 1) parts.push([this.w[1], this.uni[t] / this.total]);
    if (this.order >= 2 && p1 !== undefined) { const c = this.biCtx.get(p1); if (c) parts.push([this.w[2], (this.bi.get(p1 * 4096 + t) || 0) / c]); }
    if (this.order >= 3 && p1 !== undefined && p2 !== undefined) { const c = this.triCtx.get(p2 * 4096 + p1); if (c) parts.push([this.w[3], (this.tri.get((p2 * 4096 + p1) * 4096 + t) || 0) / c]); }
    // weights of orders whose context was never seen are renormalised away, so the result stays a distribution
    let ws = 0, p = 0; for (const [w, q] of parts) { ws += w; p += w * q; }
    return p / ws;
  }
  // total negative log likelihood in nats of a token sequence, each token given the tokens before it
  nll(tokens) { let s = 0; for (let i = 0; i < tokens.length; i++) s -= Math.log(this.prob(tokens[i], i >= 1 ? tokens[i - 1] : undefined, i >= 2 ? tokens[i - 2] : undefined)); return s; }
  // for the playground: nats for each token
  each(tokens) { return tokens.map((t, i) => -Math.log(this.prob(t, i >= 1 ? tokens[i - 1] : undefined, i >= 2 ? tokens[i - 2] : undefined))); }
}
