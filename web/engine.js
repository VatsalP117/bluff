// The game rules and the transformer, in plain JavaScript. Mirrors bluff/game.py and bluff/model.py.
(function (root) {
  const FACES = 6, MAX_DICE = 3, MAX_BIDS = 36, LIAR = 36, PREFIX = 4;
  const DIE = 9, MINE = 23, THEIRS = 23 + MAX_BIDS;

  const quantity = b => Math.floor(b / 6) + 1;
  const face = b => (b % 6) + 1;
  const count = (hand, f) => hand.filter(d => d === f).length;
  const isLegal = (a, last, total) => (a === LIAR ? last >= 0 : a > last && a < total * FACES);

  function hands(n) {
    const out = [];
    const rec = (from, h) => {
      if (h.length === n) {
        const c = Array(7).fill(0);
        h.forEach(d => c[d]++);
        const fact = [1, 1, 2, 6];
        out.push({ dice: h.slice(), p: fact[n] / c.reduce((a, x) => a * fact[x], 1) / 6 ** n });
        return;
      }
      for (let f = from; f <= 6; f++) rec(f, [...h, f]);
    };
    rec(1, []);
    return out;
  }

  function decode(b64) {
    const s = atob(b64), bytes = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
    return bytes;
  }
  function half(h) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    return e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * 2 ** -14 * (m / 1024);
  }

  class Net {
    // meta: {d, layers, heads, tensors: [[name, shape], ...]}, b64: float16 weights in that order.
    constructor(meta, b64) {
      Object.assign(this, meta);
      const raw = new Uint16Array(decode(b64).buffer);
      this.w = {};
      let o = 0;
      for (const [name, shape] of meta.tensors) {
        const n = shape.reduce((a, x) => a * x, 1), t = new Float32Array(n);
        for (let i = 0; i < n; i++) t[i] = half(raw[o++]);
        this.w[name] = t;
      }
    }
    start() { return { len: 0, k: Array.from({ length: this.layers }, () => []), v: Array.from({ length: this.layers }, () => []) }; }

    // y = W x + b, W stored [out, in].
    lin(name, x, out) {
      const W = this.w[name + ".weight"], b = this.w[name + ".bias"], n = x.length, y = new Float32Array(out);
      for (let i = 0; i < out; i++) {
        let s = b ? b[i] : 0;
        for (let j = 0, r = i * n; j < n; j++) s += W[r + j] * x[j];
        y[i] = s;
      }
      return y;
    }
    rms(name, x) {
      const g = this.w[name + ".weight"], y = new Float32Array(x.length);
      let s = 0;
      for (const v of x) s += v * v;
      s = 1 / Math.sqrt(s / x.length + 1e-5);
      for (let i = 0; i < x.length; i++) y[i] = x[i] * s * g[i];
      return y;
    }
    // Feeds one token. steer: {layer, vec} added to the residual stream after that many blocks.
    // Returns the residual stream after the embedding and after every block.
    step(st, token, steer) {
      const { d, heads, w } = this, hd = d / heads, pos = st.len++;
      let x = new Float32Array(d);
      for (let i = 0; i < d; i++) x[i] = w["tok.weight"][token * d + i] + w["pos.weight"][pos * d + i];
      const resid = [];
      const mark = l => {
        resid.push(x); // read before steering, so probes at this layer see the network's own state
        if (steer && steer.layer === l) { x = x.slice(); for (let i = 0; i < d; i++) x[i] += steer.vec[i]; }
      };
      mark(0);
      for (let l = 0; l < this.layers; l++) {
        const p = `blocks.${l}.`, qkv = this.lin(p + "qkv", this.rms(p + "n1", x), 3 * d);
        const q = qkv.subarray(0, d), K = st.k[l], V = st.v[l];
        K.push(qkv.slice(d, 2 * d)); V.push(qkv.slice(2 * d));
        const mix = new Float32Array(d);
        for (let h = 0; h < heads; h++) {
          const a = K.map(k => { let s = 0; for (let i = h * hd; i < (h + 1) * hd; i++) s += q[i] * k[i]; return s / Math.sqrt(hd); });
          const m = Math.max(...a), e = a.map(z => Math.exp(z - m)), S = e.reduce((p, z) => p + z, 0);
          V.forEach((v, t) => { const g = e[t] / S; for (let i = h * hd; i < (h + 1) * hd; i++) mix[i] += g * v[i]; });
        }
        const att = this.lin(p + "out", mix, d), y = new Float32Array(d);
        for (let i = 0; i < d; i++) y[i] = x[i] + att[i];
        const up = this.lin(p + "up", this.rms(p + "n2", y), 4 * d);
        for (let i = 0; i < up.length; i++) { const u = up[i]; up[i] = 0.5 * u * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (u + 0.044715 * u * u * u))); }
        const dn = this.lin(p + "down", up, d);
        x = new Float32Array(d);
        for (let i = 0; i < d; i++) x[i] = y[i] + dn[i];
        mark(l + 1);
      }
      return resid;
    }
    policy(x, last, total) {
      const z = this.lin("head", this.rms("norm", x), 37), p = new Float32Array(37);
      let m = -Infinity, s = 0;
      for (let a = 0; a < 37; a++) if (isLegal(a, last, total)) m = Math.max(m, z[a]);
      for (let a = 0; a < 37; a++) if (isLegal(a, last, total)) s += p[a] = Math.exp(z[a] - m);
      return p.map(v => v / s);
    }
  }

  // One player's view of a round, fed token by token.
  class Seat {
    constructor(net, dice, nOpp, seat, steer) {
      Object.assign(this, { net, dice, seat, steer, total: dice.length + nOpp, last: -1, t: 0, st: net.start() });
      const own = [...dice.slice().sort((a, b) => a - b), ...Array(MAX_DICE - dice.length).fill(0)];
      this.feed((dice.length - 1) * 3 + nOpp - 1);
      own.forEach(f => this.feed(DIE + f));
    }
    feed(tok) { this.resid = this.net.step(this.st, tok, this.steer); }
    see(b) { this.feed((this.t++ % 2 === this.seat ? MINE : THEIRS) + b); this.last = b; }
    policy() { return this.net.policy(this.resid[this.resid.length - 1], this.last, this.total); }
  }

  const api = { FACES, MAX_DICE, LIAR, quantity, face, count, isLegal, hands, Net, Seat };
  if (typeof module !== "undefined") module.exports = api; else root.Bluff = api;
})(typeof self !== "undefined" ? self : this);
