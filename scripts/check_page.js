// Plays rounds with the exact brain and readouts bundled in the page: node scripts/check_page.js [ROUNDS]
const fs = require("fs"), B = require("../web/engine.js");
const html = fs.readFileSync(__dirname + "/../web/dist/index.html", "utf8");
const D = JSON.parse(html.match(/const DATA=(\{.*?\})<\/script>/s)[1]), net = new B.Net(D.model.meta, D.model.weights), M = D.mind;
const dot = (w, x) => { let s = w[x.length]; x.forEach((v, i) => (s += v * w[i])); return 1 / (1 + Math.exp(-s)); };
const roll = n => Array.from({ length: n }, () => 1 + Math.floor(Math.random() * 6));
for (const a of [-1, 0, 1.5]) {
  let bids = 0, bluffs = 0, nose = 0, facing = 0, trust = 0, wins = 0;
  const N = +process.argv[2] || 1500;
  for (let g = 0; g < N; g++) {
    const n = [1 + (g % 3), 1 + (Math.floor(g / 3) % 3)], dice = n.map(roll), me = g % 2;
    const st = a ? { layer: M.steer.layer, vec: M.steer.dir.map(v => v * a) } : null;
    const S = [0, 1].map(s => new B.Seat(net, dice[s], n[1 - s], s, s === me ? st : null));
    const truth = b => B.count([...dice[0], ...dice[1]], B.face(b)) >= B.quantity(b);
    for (let t = 0, last = -1; ; t++) {
      const s = t % 2;
      if (s === me && last >= 0) { facing++; trust += dot(M.trust.w, S[s].resid[M.trust.layer]) > 0.5 === truth(last); }
      const p = S[s].policy(); let r = Math.random(), x = 0;
      while (x < 36 && (r -= p[x]) >= 0) x++;
      if (x === B.LIAR) { wins += (truth(last) ? 1 - s : s) === me; break; }
      S.forEach(z => z.see(x)); last = x;
      if (s === me) { const lie = B.count(dice[s], B.face(x)) === 0; bids++; bluffs += lie; nose += dot(M.nose.w, S[s].resid[M.nose.layer]) > 0.5 === lie; }
    }
  }
  const f = (x, y) => (100 * x / y).toFixed(1) + "%";
  console.log(`slider ${a}: bluffs ${f(bluffs, bids)}, nose right ${f(nose, bids)}, trust right ${f(trust, facing)}, wins ${f(wins, N)}`);
}
