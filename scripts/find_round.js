// Finds real rounds with a clear story: a human-like bid, then a bluff the nose catches.
const fs = require("fs"), B = require("../web/engine.js");
const html = fs.readFileSync(__dirname + "/../web/dist/index.html", "utf8");
const D = JSON.parse(html.match(/const DATA=(\{.*?\})<\/script>/s)[1]), net = new B.Net(D.model.meta, D.model.weights), M = D.mind;
const dot = (w, x) => { let s = w[x.length]; x.forEach((v, i) => (s += v * w[i])); return 1 / (1 + Math.exp(-s)); };
const H = B.hands(3), out = [];
for (const h of H) for (const you of [[2, 4, 4], [1, 3, 3], [2, 2, 5], [1, 4, 4]]) for (const open of [9, 8, 7, 3, 2, 0]) {
  if (B.count(you, B.face(open)) < 1) continue;
  const s = new B.Seat(net, h.dice, 3, 1, null); s.see(open);
  const trust = dot(M.trust.w, s.resid[M.trust.layer]), p = s.policy();
  for (let a = 6; a < 24; a++) {
    if (p[a] < 0.08 || B.count(h.dice, B.face(a))) continue;
    const z = new B.Seat(net, h.dice, 3, 1, null); z.see(open); z.see(a);
    const nose = dot(M.nose.w, z.resid[M.nose.layer]), n = B.count([...you, ...h.dice], B.face(a));
    if (nose > 0.95 && n < B.quantity(a)) out.push({ you: you.join(""), it: h.dice.join(""), open: `${B.quantity(open)}x${B.face(open)}`, trust: +trust.toFixed(2), bid: `${B.quantity(a)}x${B.face(a)}`, prob: +p[a].toFixed(2), nose: +nose.toFixed(3), onTable: n });
  }
}
out.sort((a, b) => b.prob - a.prob); console.table(out.slice(0, 16));
