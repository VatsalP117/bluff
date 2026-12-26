// The browser engine must reproduce the Python model. Run: node --test tests/*.test.js
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), path = require("path");
const B = require("../web/engine.js"), web = f => JSON.parse(fs.readFileSync(path.join(__dirname, "../web", f)));

test("policy and residuals match PyTorch", () => {
  const m = web("model.json"), net = new B.Net(m.meta, m.weights);
  let worst = 0;
  for (const c of web("parity.json")) {
    const s = new B.Seat(net, c.dice, c.nOpp, c.seat);
    c.bids.forEach(b => s.see(b));
    s.policy().forEach((p, a) => (worst = Math.max(worst, Math.abs(p - c.p[a]))));
    s.resid.at(-1).forEach((x, i) => (worst = Math.max(worst, Math.abs(x - c.resid[i]) / 10)));
  }
  console.log("largest difference", worst);
  assert.ok(worst < 1e-3);
});
test("hand probabilities", () => {
  for (const [n, k] of [[1, 6], [2, 21], [3, 56]]) {
    const h = B.hands(n);
    assert.equal(h.length, k);
    assert.ok(Math.abs(h.reduce((a, x) => a + x.p, 0) - 1) < 1e-9);
  }
});
