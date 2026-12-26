{
  const B = Bluff, $ = id => document.getElementById(id), net = new B.Net(DATA.model.meta, DATA.model.weights), M = DATA.mind;
  const NUM = ["zero", "one", "two", "three", "four", "five", "six"], pct = p => Math.round(p * 100) + "%";
  const PIPS = { 1: [4], 2: [0, 8], 3: [0, 4, 8], 4: [0, 2, 6, 8], 5: [0, 2, 4, 6, 8], 6: [0, 2, 3, 5, 6, 8] };
  const words = b => `${NUM[B.quantity(b)]} ${B.face(b)}${B.quantity(b) > 1 ? "s" : ""}`;
  const dieHTML = (f, hit) => `<span class="die${hit ? " hit" : ""}" role="img" aria-label="${f}">${Array.from({ length: 9 }, (_, i) => (PIPS[f].includes(i) ? `<i style="grid-area:${1 + Math.floor(i / 3)}/${1 + (i % 3)}"></i>` : "")).join("")}</span>`;
  const dieSVG = (f, x, y, s, fill = "#fff6e4", ink = "#2a1208") =>
    `<rect x="${x}" y="${y}" width="${s}" height="${s}" rx="${s * 0.2}" fill="${fill}"/>` +
    PIPS[f].map(i => `<circle cx="${x + s * (0.23 + 0.27 * (i % 3))}" cy="${y + s * (0.23 + 0.27 * Math.floor(i / 3))}" r="${s * 0.095}" fill="${ink}"/>`).join("");
  const roll = n => Array.from({ length: n }, () => 1 + Math.floor(Math.random() * 6)).sort();
  const dot = (w, x) => { let s = w[x.length]; for (let i = 0; i < x.length; i++) s += w[i] * x[i]; return 1 / (1 + Math.exp(-s)); };

  let nYou = 3, nIt = 3, you, it, starter = Math.random() < 0.5 ? 0 : 1, bids, turn, over, belief, nose, noses, open = true, wins = [0, 0], q = 1, f = 1, busy = 0, seat;
  const last = () => (bids.length ? bids[bids.length - 1] : -1), total = () => nYou + nIt;
  const who = i => (starter + i) % 2; // 0 = you, 1 = the puppet

  // The slider adds a fixed direction to the network's activations. Nothing else about it changes.
  const steer = () => { const a = +$("honesty").value * M.steer.max; return a ? { layer: M.steer.layer, vec: M.steer.dir.map(v => v * a) } : null; };
  function rebuild() { seat = new B.Seat(net, it, nYou, starter === 1 ? 0 : 1, steer()); bids.forEach(b => seat.see(b)); }
  function think() { const x = seat.resid[M.belief.layer]; belief = M.belief.w[nYou - 1].map(w => dot(w, x)); }

  function deal() {
    you = roll(nYou); it = roll(nIt); bids = []; noses = []; over = null; nose = 0; turn = starter; busy++;
    rebuild(); think(); suggest(); draw();
    if (turn === 1) setTimeout(puppet, 900, busy);
  }
  function suggest() { const b = Math.min(last() + 1, total() * 6 - 1); q = B.quantity(b); f = B.face(b); }
  function puppet(id) {
    if (id !== busy || over || turn !== 1) return;
    const p = seat.policy();
    let r = Math.random(), a = 0;
    for (a = 0; a < 36; a++) if ((r -= p[a]) < 0) break;
    if (!B.isLegal(a, last(), total())) a = p.indexOf(Math.max(...p));
    if (a === B.LIAR) return call(1);
    seat.see(a); bids.push(a);
    nose = dot(M.bluff.w, seat.resid[M.bluff.layer]);
    noses[bids.length - 1] = nose;
    turn = 0; suggest(); draw();
  }
  function bid() {
    const b = (q - 1) * 6 + f - 1;
    if (turn !== 0 || over || !B.isLegal(b, last(), total())) return;
    bids.push(b); seat.see(b); think(); nose = 0; turn = 1; draw();
    setTimeout(puppet, 1100, busy);
  }
  function call(by) {
    const b = last(), n = B.count([...you, ...it], B.face(b)), truth = n >= B.quantity(b), loser = truth ? by : 1 - by;
    over = { by, b, n, truth, loser };
    loser ? nIt-- : nYou--;
    over.match = !nIt || !nYou;
    if (over.match) wins[loser ? 0 : 1]++;
    draw();
  }
  function next() {
    starter = over.loser;
    if (over.match) nYou = nIt = 3;
    deal();
  }

  function message() {
    if (over) {
      const { by, b, n, truth, loser } = over, bluffed = by === 0 && B.count(it, B.face(b)) === 0;
      let s = `${by ? "It called you a liar" : "You called liar"} on ${words(b)}. There ${n === 1 ? "was" : "were"} ${n ? NUM[n] : "none"}. `;
      if (by === 0) s += bluffed ? (truth ? "It was bluffing, and got lucky. " : "Caught it bluffing. ") : truth ? "It was telling the truth. " : "It had some, but not enough. ";
      return s + (over.match ? (loser ? "It's out of dice. You win!" : "You're out of dice. It wins.") : loser ? "It loses a die." : "You lose a die.");
    }
    if (turn === 1) return bids.length ? "It's thinking about your bid…" : "It opens this round…";
    return bids.length ? `It bids ${words(last())}. Raise, or call it a liar.` : "You open. Make a bid.";
  }
  function draw() {
    const mineTurn = turn === 0 && !over, b = (q - 1) * 6 + f - 1, T = over ? it.length + you.length : total(), hit = over ? B.face(over.b) : 0;
    $("msg").textContent = message();
    $("mine").innerHTML = you.map(d => dieHTML(d, d === hit)).join("");
    $("qty").textContent = q;
    $("faces").innerHTML = [1, 2, 3, 4, 5, 6].map(x => `<button data-f="${x}" aria-label="Face ${x}" aria-pressed="${x === f}" ${mineTurn ? "" : "disabled"}>${dieHTML(x)}</button>`).join("");
    $("less").disabled = !mineTurn || q <= 1; $("more").disabled = !mineTurn || q >= T;
    const ok = mineTurn && B.isLegal(b, last(), T);
    $("bid").disabled = !ok; $("bid").textContent = mineTurn && !ok ? "Bid must be higher" : `Bid ${words(b)}`;
    $("liar").disabled = !mineTurn || !bids.length;
    $("next").hidden = !over; $("controls").style.display = over ? "none" : "grid";
    if (over) $("next").textContent = over.match ? "New match" : "Next round";
    // Its head. Bigger and brighter means more sure that you hold that face.
    $("mind").innerHTML = belief.map((p, i) => {
      const cx = 144 + (i % 3) * 72, cy = i < 3 ? 104 : 164, s = 20 + 24 * p;
      return `<g opacity="${0.25 + 0.75 * p}">${dieSVG(i + 1, cx - s / 2, cy - s / 2, s, p > 0.6 ? "#ffd23f" : "#fff6e4")}</g><text x="${cx}" y="${cy + 35}" text-anchor="middle" font-size="14" font-weight="800" fill="#fff6e4">${pct(p)}</text>`;
    }).join("");
    $("lid").setAttribute("opacity", open ? 0 : 1); $("mind").setAttribute("opacity", open ? 1 : 0);
    const showNose = open && nose > 0, len = 34 + (showNose ? nose * 250 : 0);
    $("nose").setAttribute("width", len); $("noseTip").setAttribute("cx", 318 + len);
    $("noseT").textContent = showNose ? `Feels like a bluff: ${pct(nose)}` : "";
    $("pupil").setAttribute("cx", turn === 0 ? 290 : 280); $("brow").setAttribute("d", turn === 1 && !over ? "M258 206Q282 200 306 216" : "M258 214Q282 202 306 214");
    const said = over && over.by === 1 ? "Liar!" : [...bids].map((x, i) => (who(i) ? x : null)).filter(x => x !== null).pop();
    $("talk").style.display = said === undefined ? "none" : "";
    if (said !== undefined) {
      $("say").textContent = said === "Liar!" ? said : words(said); $("say").setAttribute("y", said === "Liar!" ? 136 : 112);
      const n = said === "Liar!" ? 0 : B.quantity(said), w = Math.min(40, 270 / (n || 1) - 6);
      $("sayDice").innerHTML = Array.from({ length: n }, (_, i) => dieSVG(B.face(said), 541 - (n * (w + 6) - 6) / 2 + i * (w + 6), 130, w, "#a8231c", "#fff6e4")).join("");
    }
    $("cups").innerHTML = it.map((d, i) => { const x = 372 + i * 84; return over ? dieSVG(d, x + 8, 482, 52, d === hit ? "#ffd23f" : "#fff6e4") : `<path d="M${x + 10} 478H${x + 58}L${x + 68} 538H${x}Z" fill="#7a3d17"/><path d="M${x + 10} 478H${x + 24}L${x + 18} 538H${x}Z" fill="#94501f"/><rect x="${x - 3}" y="532" width="74" height="10" rx="5" fill="#5c2b0f"/>`; }).join("");
    $("score").textContent = `Dice: you ${nYou}, it ${nIt}. Matches: you ${wins[0]}, it ${wins[1]}.`;
    $("log").innerHTML = bids.map((x, i) => `<li><span class="lab">${who(i) ? "It" : "You"}</span><span>${words(x)}${who(i) && over ? `: ${B.count(it, B.face(x)) ? `had ${NUM[B.count(it, B.face(x))]}` : "<b>pure bluff</b>"}, nose said ${pct(noses[i])}` : ""}</span></li>`).join("");
  }

  $("less").onclick = () => { q--; draw(); };
  $("more").onclick = () => { q++; draw(); };
  $("faces").onclick = e => { const x = e.target.closest("button"); if (x && !x.disabled) { f = +x.dataset.f; draw(); $("faces").children[f - 1].focus(); } };
  $("bid").onclick = bid;
  $("liar").onclick = () => call(0);
  $("next").onclick = next;
  $("peek").onclick = () => { open = !open; $("peek").setAttribute("aria-pressed", open); $("peek").textContent = open ? "Cover its head" : "Open its head"; draw(); };
  $("honesty").oninput = e => {
    const v = +e.target.value; $("hv").textContent = v ? (v < 0 ? "Honest " : "Liar ") + pct(Math.abs(v)) : "As trained";
    if (!over) { rebuild(); if (turn === 1 || !bids.length) think(); draw(); }
  };
  deal();
}
