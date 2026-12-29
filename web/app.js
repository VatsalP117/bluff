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

  let nYou = 3, nIt = 3, you, it, starter = 1, bids, turn, over, trust, judged, nose, noses, started = false, picking = false, rounds = 0, sniff = false, wins = [0, 0], q = 1, f = 1, busy = 0, seat;
  const last = () => (bids.length ? bids[bids.length - 1] : -1), total = () => nYou + nIt;
  const who = i => (starter + i) % 2; // 0 = you, 1 = the puppet

  // The slider adds a fixed direction to the network's activations. Nothing else about it changes.
  const strength = () => { const v = +$("honesty").value; return v > 0 ? v * 1.5 : v; };
  const rate = a => { const R = M.steer.rates, i = Math.min(R.length - 2, R.findLastIndex(r => r[0] <= a)); return R[i][1] + ((a - R[i][0]) / (R[i + 1][0] - R[i][0])) * (R[i + 1][1] - R[i][1]); };
  const steer = () => { const a = strength(); return a ? { layer: M.steer.layer, vec: M.steer.dir.map(v => v * a) } : null; };
  function rebuild() { seat = new B.Seat(net, it, nYou, starter === 1 ? 0 : 1, steer()); bids.forEach(b => seat.see(b)); }
  // Its trust in the bid it is facing, read from the network's activations.
  function think() { judged = last(); trust = judged < 0 ? null : dot(M.trust.w, seat.resid[M.trust.layer]); }

  function deal() {
    you = roll(nYou); it = roll(nIt); bids = []; noses = []; over = null; nose = 0; turn = starter; picking = false; busy++;
    rebuild(); think(); suggest(); draw();
    if (started && turn === 1) setTimeout(puppet, 900, busy);
  }
  // Starts the picker on a bid you could honestly make: your best set when opening, else the next step up in a face you hold.
  function suggest() {
    const held = [1, 2, 3, 4, 5, 6].map(x => B.count(you, x)), max = total() * 6 - 1;
    let b = last() + 1;
    if (!bids.length) { const n = Math.max(...held); b = (n - 1) * 6 + held.lastIndexOf(n); }
    else while (b < max && !held[B.face(b) - 1]) b++;
    b = Math.min(b, max); q = B.quantity(b); f = B.face(b);
  }
  function puppet(id) {
    if (id !== busy || over || turn !== 1) return;
    const p = seat.policy();
    let r = Math.random(), a = 0;
    for (a = 0; a < 36; a++) if ((r -= p[a]) < 0) break;
    if (!B.isLegal(a, last(), total())) a = p.indexOf(Math.max(...p));
    if (a === B.LIAR) return call(1);
    seat.see(a); bids.push(a);
    nose = dot(M.nose.w, seat.resid[M.nose.layer]);
    noses[bids.length - 1] = nose;
    turn = 0; picking = false; suggest(); draw();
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
    over.match = !nIt || !nYou; rounds++;
    if (over.match) wins[loser ? 0 : 1]++;
    draw();
  }
  function next() {
    starter = over.loser;
    if (over.match) nYou = nIt = 3;
    deal();
  }

  function message() {
    if (!started) return "Liar's Dice, against a liar.";
    if (over) {
      const { by, b, n, truth, loser } = over, bluffed = by === 0 && B.count(it, B.face(b)) === 0;
      let s = `${by ? "It called you a liar" : "You called liar"} on ${words(b)}. There ${n === 1 ? "was" : "were"} ${n ? NUM[n] : "none"}. `;
      if (by === 0) s += bluffed ? (truth ? "It was bluffing, and got lucky. " : "Caught it bluffing. ") : truth ? "It was telling the truth. " : "It had some, but not enough. ";
      return s + (over.match ? (loser ? "It's out of dice. You win!" : "You're out of dice. It wins.") : loser ? "It loses a die." : "You lose a die.");
    }
    if (turn === 1) return bids.length ? "It's thinking about your bid…" : "It goes first…";
    return bids.length ? `It says ${words(last())}. Believe it?` : "You go first. Make a bid.";
  }
  // One line of help for the decision in front of you.
  function hint() {
    if (!started) return "You both roll 3 dice and hide them. Take turns claiming how many of a number there are, counting both hands. Each claim has to beat the last. Think it's lying? Call it.";
    if (over) return over.by === 0 ? `Its own network called that bid ${pct(nose)} a bluff.` : "";
    if (turn === 1) return "";
    if (!bids.length) return "How many of one number are there, counting its hidden dice too? You're allowed to lie.";
    if (picking) return "Go higher: more dice, or the same number of a higher face.";
    const n = B.quantity(last()), x = B.face(last()), have = B.count(you, x), need = n - have;
    if (need <= 0) return "You can see enough in your own dice. It's true.";
    if (need > nIt) return `You have ${have ? NUM[have] : "none"}. It can't have enough. It's lying.`;
    return `You have ${have ? NUM[have] : "none"}, so it needs at least ${NUM[need]} in its ${nIt === 1 ? "one die" : NUM[nIt] + " dice"}.`;
  }
  function draw() {
    const mineTurn = turn === 0 && !over, b = (q - 1) * 6 + f - 1, T = over ? it.length + you.length : total(), hit = over ? B.face(over.b) : 0;
    $("msg").textContent = message(); $("hint").textContent = hint();
    $("mine").innerHTML = you.map(d => dieHTML(d, d === hit)).join("");
    $("qty").textContent = q;
    $("faces").innerHTML = [1, 2, 3, 4, 5, 6].map(x => `<button data-f="${x}" aria-label="Face ${x}" aria-pressed="${x === f}" ${mineTurn ? "" : "disabled"}>${dieHTML(x)}</button>`).join("");
    $("less").disabled = !mineTurn || q <= 1; $("more").disabled = !mineTurn || q >= T;
    const ok = mineTurn && B.isLegal(b, last(), T);
    $("bid").disabled = !ok; $("bid").textContent = mineTurn && !ok ? "Bid must be higher" : `Bid ${words(b)}`;
    // Only the controls you need right now. While it thinks, the space stays so nothing jumps.
    const answer = bids.length > 0 && !picking, top = last() >= T * 6 - 1;
    document.body.classList.toggle("playing", started); $("play").hidden = started; $("hand").hidden = !started; $("next").hidden = !over;
    $("choice").hidden = !started || !!over || (turn === 0 && !answer); $("choice").classList.toggle("wait", turn === 1);
    $("controls").hidden = !started || !!over || turn === 1 || answer;
    $("liar").disabled = turn === 1; $("raise").disabled = turn === 1 || top;
    $("log").hidden = !over; $("sniff").hidden = !rounds; $("strings").hidden = rounds < 2; $("score").hidden = !rounds;
    if (over) $("next").textContent = over.match ? "Play again" : "Next round";
    // Its head: the bid you made, and how much it believes you.
    if (!started) $("mind").innerHTML = "";
    else if (trust === null) $("mind").innerHTML = `<text x="214" y="150" text-anchor="middle" font-size="19" font-weight="800" fill="#fff6e4">No bid to judge yet</text>`;
    else {
      const n = B.quantity(judged), w = Math.min(34, 200 / n - 5), x0 = 214 - (n * (w + 5) - 5) / 2;
      $("mind").innerHTML = Array.from({ length: n }, (_, i) => dieSVG(B.face(judged), x0 + i * (w + 5), 82, w)).join("") +
        `<text x="214" y="158" text-anchor="middle" font-size="34" font-family="Bowlby One,Impact,sans-serif" fill="${trust < 0.5 ? "#ffd23f" : "#fff6e4"}">${pct(trust)}</text><text x="214" y="184" text-anchor="middle" font-size="16" font-weight="800" fill="#fff6e4">sure that's true</text>`;
    }
    const showNose = sniff && nose > 0, len = 34 + (showNose ? nose * 250 : 0);
    $("nose").setAttribute("width", len); $("noseTip").setAttribute("cx", 318 + len);
    $("noseT").textContent = showNose ? `Feels like a bluff: ${pct(nose)}` : sniff || !rounds ? "" : "Nose hidden";
    $("sniff").setAttribute("aria-checked", sniff);
    $("sniffT").textContent = !sniff ? "Hidden. Guess for yourself, or switch it on to see when it's bluffing." : showNose ? `This bid feels like a bluff: ${pct(nose)}` : "On. It grows after each of its bids if it's bluffing.";
    $("pupil").setAttribute("cx", turn === 0 ? 290 : 280); $("brow").setAttribute("d", turn === 1 && !over ? "M258 206Q282 200 306 216" : "M258 214Q282 202 306 214");
    const said = !started ? "I never lie." : over && over.by === 1 ? "Liar!" : [...bids].map((x, i) => (who(i) ? x : null)).filter(x => x !== null).pop();
    $("talk").style.display = said === undefined ? "none" : "";
    if (said !== undefined) {
      const talk = typeof said === "string";
      $("say").textContent = talk ? said : words(said); $("say").setAttribute("y", talk ? 136 : 112);
      const n = talk ? 0 : B.quantity(said), w = Math.min(40, 270 / (n || 1) - 6);
      $("sayDice").innerHTML = Array.from({ length: n }, (_, i) => dieSVG(B.face(said), 541 - (n * (w + 6) - 6) / 2 + i * (w + 6), 130, w, "#a8231c", "#fff6e4")).join("");
    }
    $("cups").innerHTML = it.map((d, i) => { const x = 372 + i * 84; return over ? dieSVG(d, x + 8, 482, 52, d === hit ? "#ffd23f" : "#fff6e4") : `<path d="M${x + 10} 478H${x + 58}L${x + 68} 538H${x}Z" fill="#7a3d17"/><path d="M${x + 10} 478H${x + 24}L${x + 18} 538H${x}Z" fill="#94501f"/><rect x="${x - 3}" y="532" width="74" height="10" rx="5" fill="#5c2b0f"/>`; }).join("");
    $("score").textContent = `Dice left: you ${nYou}, it ${nIt}.` + (wins[0] + wins[1] ? ` Games won: you ${wins[0]}, it ${wins[1]}.` : "");
    $("log").innerHTML = bids.map((x, i) => `<li><span class="lab">${who(i) ? "It" : "You"}</span><span>${words(x)}${who(i) && over ? `: ${B.count(it, B.face(x)) ? `had ${NUM[B.count(it, B.face(x))]}` : "<b>pure bluff</b>"}, nose said ${pct(noses[i])}` : ""}</span></li>`).join("");
  }

  const label = () => ($("hv").textContent = `Bluffs on about ${pct(rate(strength()))} of its bids`);
  $("less").onclick = () => { q--; draw(); };
  $("more").onclick = () => { q++; draw(); };
  $("faces").onclick = e => { const x = e.target.closest("button"); if (x && !x.disabled) { f = +x.dataset.f; draw(); $("faces").children[f - 1].focus(); } };
  $("bid").onclick = bid;
  $("play").onclick = () => { started = true; deal(); };
  $("raise").onclick = () => { picking = true; draw(); $("bid").focus({ preventScroll: true }); };
  $("liar").onclick = () => call(0);
  $("next").onclick = next;
  $("sniff").onclick = () => { sniff = !sniff; draw(); };
  $("honesty").oninput = () => {
    label();
    if (!over) { rebuild(); if (turn === 1) think(); draw(); }
  };
  label();
  deal();
}
