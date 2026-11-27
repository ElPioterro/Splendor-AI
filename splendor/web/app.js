// Splendor · Prometheus — browser front-end. Talks to splendor/server.py.
"use strict";

const COLOR_NAMES = ["white", "blue", "green", "red", "black", "gold"];
const AI_STEP_DELAY = 550; // ms between visible AI actions

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, html) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html !== undefined) e.innerHTML = html;
  return e;
};

const app = {
  meta: null,
  level: "expert",
  seat: "0",
  game: null, // last view from the server
  gameId: null,
  selection: [], // token colours chosen in the bank
  busy: false,
  lastLogLen: 0,
  statsTimer: null,
};

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (!res.ok) {
    const msg = await res.json().catch(() => ({}));
    throw new Error(msg.detail || res.statusText);
  }
  return res.json();
}

// ---------------------------------------------------------------- navigation
function show(view) {
  for (const v of ["menu", "game", "stats"]) $(`#view-${v}`).hidden = v !== view;
  const inGame = view === "game";
  $("#btn-hint").hidden = !inGame;
  $("#btn-undo").hidden = !inGame;
  if (!inGame) $("#status").innerHTML = "";
  clearInterval(app.statsTimer);
  if (view === "stats") {
    loadStats();
    app.statsTimer = setInterval(loadStats, 15000);
  }
  if (location.hash !== `#${view}`) history.replaceState(null, "", `#${view}`);
}

document.addEventListener("click", (e) => {
  const nav = e.target.closest("[data-nav]");
  if (nav) {
    e.preventDefault();
    show(nav.dataset.nav);
  }
});

// ---------------------------------------------------------------- menu
function renderMenu() {
  const box = $("#levels");
  box.innerHTML = "";
  for (const lv of app.meta.levels) {
    const b = el("button", "level" + (lv.id === app.level ? " on" : ""),
      `<span class="name">${lv.name}</span><span class="blurb">${lv.blurb}</span>`);
    b.onclick = () => { app.level = lv.id; renderMenu(); };
    box.appendChild(b);
  }
}

$("#seat").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  app.seat = b.dataset.seat;
  for (const x of $("#seat").children) x.classList.toggle("on", x === b);
});

$("#btn-start").onclick = startGame;

async function startGame() {
  closeModal();
  const g = await api("/api/games", {
    method: "POST",
    body: { level: app.level, human_seat: app.seat === "random" ? null : Number(app.seat) },
  });
  app.gameId = g.id;
  app.selection = [];
  app.lastLogLen = 0;
  setView(g);
  show("game");
  runAI();
}

// ---------------------------------------------------------------- game rendering
function setView(v) {
  app.game = v;
  render();
}

function card(id) { return app.meta.cards[id]; }
function noble(id) { return app.meta.nobles[id]; }
function legal() { return app.game ? app.game.legal : []; }
function findLegal(pred) { return legal().find(pred); }

function gemSvg(color) {
  const fill = `var(--c-${COLOR_NAMES[color]})`;
  return `<svg class="bonus" viewBox="0 0 20 20"><polygon points="10,1 19,7 15.5,19 4.5,19 1,7" fill="${fill}"
    stroke="rgba(0,0,0,.55)" stroke-width="1.2"/><polygon points="10,1 13,7 10,19 7,7" fill="rgba(255,255,255,.28)"/></svg>`;
}

function shortfall(c, p) {
  // tokens still missing to buy card c for player view p
  let short = 0;
  for (let i = 0; i < 5; i++) short += Math.max(0, c.cost[i] - p.bonuses[i] - p.tokens[i]);
  return Math.max(0, short - p.tokens[5]);
}

function cardEl(id, opts = {}) {
  const c = card(id);
  const e = el("div", `card c${c.color}` + (opts.mini ? " mini-card" : ""));
  const me = opts.player;
  let costHtml = "";
  for (let i = 0; i < 5; i++) {
    if (!c.cost[i]) continue;
    const covered = me && me.bonuses[i] >= c.cost[i];
    costHtml += `<div class="pip t${i}${covered ? " covered" : ""}">${c.cost[i]}</div>`;
  }
  e.innerHTML = `${c.points ? `<div class="pts">${c.points}</div>` : ""}${gemSvg(c.color)}
    <div class="cost">${costHtml}</div><div class="tierpips">${"●".repeat(c.tier)}</div>`;
  if (me && !opts.mini) {
    const s = shortfall(c, me);
    if (s === 0) e.classList.add("affordable");
    else if (s <= 4) e.appendChild(el("div", "short", `−${s}`));
  }
  if (opts.actions && opts.actions.length) {
    e.classList.add("interactive");
    e.tabIndex = 0;
    const ov = el("div", "overlay");
    for (const [label, act, cls] of opts.actions) {
      const b = el("button", cls || "", label);
      b.disabled = !act;
      if (act) b.onclick = (ev) => { ev.stopPropagation(); play(act.id); };
      ov.appendChild(b);
    }
    e.appendChild(ov);
    e.addEventListener("click", () => toggleOpen(e));
  }
  return e;
}

function toggleOpen(e) {
  const was = e.classList.contains("open");
  document.querySelectorAll(".interactive.open").forEach((x) => x.classList.remove("open"));
  if (!was) e.classList.add("open");
}

function nobleEl(id, opts = {}) {
  const n = noble(id);
  const e = el("div", "noble" + (opts.small ? " small" : ""));
  let req = "";
  n.requirement.forEach((r, i) => { if (r) req += `<div class="sq t${i}">${r}</div>`; });
  e.innerHTML = `<div class="pts">${n.points}</div><div class="crest">♛</div><div class="req">${req}</div>`;
  if (opts.player) {
    const missing = n.requirement.reduce((a, r, i) => a + Math.max(0, r - opts.player.bonuses[i]), 0);
    if (missing <= 2) e.classList.add("near");
    e.title = missing ? `${missing} bonus${missing > 1 ? "es" : ""} away` : "Qualified";
  }
  return e;
}

function render() {
  const g = app.game;
  const s = g.state;
  const me = s.players[g.human];
  const oppIdx = 1 - g.human;
  const opp = s.players[oppIdx];
  const myTurn = g.your_turn && s.phase === 0;

  // status line
  const levelName = (app.meta.levels.find((l) => l.id === g.level) || {}).name || g.level;
  let status = `Round <b>${Math.floor(s.turn / 2) + 1}</b> · vs <b>${levelName}</b> · `;
  if (s.done) status += "<b>Game over</b>";
  else if (g.your_turn) status += "<b>Your turn</b>";
  else status += `<span class="thinking">AI is thinking</span>`;
  $("#status").innerHTML = status;
  $("#btn-undo").disabled = !g.can_undo || app.busy || !g.your_turn && !s.done;
  $("#btn-hint").disabled = !g.your_turn || app.busy;

  // players
  renderPlayer($("#opp"), opp, oppIdx, false, s);
  renderPlayer($("#me"), me, g.human, true, s);

  // nobles
  const nb = $("#nobles");
  nb.innerHTML = "";
  s.nobles.forEach((id) => nb.appendChild(nobleEl(id, { player: me })));

  // tiers (3 at the top)
  const tiers = $("#tiers");
  tiers.innerHTML = "";
  for (let t = 2; t >= 0; t--) {
    const row = el("div", "tier-row");
    const deckSize = s.deck_sizes[t];
    const deck = el("div", `deck tier${t + 1}` + (deckSize ? "" : " empty"),
      `<div><div class="tier-label">${"I".repeat(t + 1)}</div><div class="count">${deckSize} left</div></div>`);
    const resDeck = myTurn && findLegal((a) => a.kind === "reserve_deck" && a.tier === t + 1);
    if (resDeck) {
      deck.classList.add("interactive");
      deck.tabIndex = 0;
      const ov = el("div", "overlay");
      const b = el("button", "", "Reserve blind");
      b.onclick = (ev) => { ev.stopPropagation(); play(resDeck.id); };
      ov.appendChild(b);
      deck.appendChild(ov);
      deck.addEventListener("click", () => toggleOpen(deck));
    }
    row.appendChild(deck);
    s.board[t].forEach((id, slot) => {
      if (id < 0) { row.appendChild(el("div", "card empty")); return; }
      const buy = myTurn && findLegal((a) => a.kind === "buy" && a.tier === t + 1 && a.slot === slot);
      const res = myTurn && findLegal((a) => a.kind === "reserve" && a.tier === t + 1 && a.slot === slot);
      const ce = cardEl(id, { player: me, actions: myTurn ? [["Buy", buy, "buy"], ["Reserve", res]] : null });
      ce.dataset.slot = `${t}-${slot}`;
      row.appendChild(ce);
    });
    tiers.appendChild(row);
  }

  renderBank(s, me, myTurn);
  renderInsight();
  renderLog();
  flashLastAIMove();

  // pass
  $("#btn-pass").hidden = !(myTurn && legal().some((a) => a.kind === "pass"));

  // phase modals
  if (g.your_turn && s.phase === 1) returnModal(me);
  else if (g.your_turn && s.phase === 2) nobleModal(s, me);
  else if (s.done) gameOverModal(s, g.human);
  else if ($("#modal").dataset.kind !== "hint") closeModal();
}

function renderPlayer(box, p, idx, isMe, s) {
  box.innerHTML = "";
  box.classList.toggle("active", !s.done && s.current === idx);
  const total = p.tokens.reduce((a, b) => a + b, 0);
  const who = el("div", "who", `
    <div class="name">${isMe ? "You" : "AI"}</div>
    <div class="score">${p.points}<small> / 15</small></div>
    <div class="sub">${p.bought.length} cards · <span class="tok-total${total > 10 ? " full" : ""}">${total}/10 tokens</span></div>`);
  box.appendChild(who);

  const hold = el("div", "holdings");
  for (let i = 0; i < 6; i++) {
    const h = el("div", "hold");
    if (i < 5) {
      h.appendChild(el("div", `bonus-chip t${i}` + (p.bonuses[i] ? "" : " zero"), p.bonuses[i]));
    } else {
      h.appendChild(el("div", "bonus-chip", "&nbsp;")).style.visibility = "hidden";
    }
    h.appendChild(el("div", `tok t${i}` + (p.tokens[i] ? "" : " zero"), p.tokens[i]));
    if (i < 5) h.appendChild(el("div", "power", `=${p.bonuses[i] + p.tokens[i]}`));
    hold.appendChild(h);
  }
  box.appendChild(hold);

  const extras = el("div", "extras");
  const res = el("div", "reserved");
  const myTurn = isMe && app.game.your_turn && s.phase === 0;
  p.reserved.forEach((r, i) => {
    if (typeof r === "object") {
      res.appendChild(el("div", "card mini-card card-back deck tier" + r.tier, "I".repeat(r.tier)));
    } else {
      const buy = myTurn && findLegal((a) => a.kind === "buy_reserved" && a.index === i);
      res.appendChild(cardEl(r, { mini: true, player: isMe ? p : null, actions: myTurn ? [["Buy", buy, "buy"]] : null }));
    }
  });
  for (let i = p.reserved.length; i < 3; i++) res.appendChild(el("div", "slot"));
  extras.appendChild(res);
  if (p.nobles.length) {
    const nb = el("div", "reserved");
    p.nobles.forEach((id) => nb.appendChild(nobleEl(id, { small: true })));
    extras.appendChild(nb);
  }
  box.appendChild(extras);
}

// ---------------------------------------------------------------- bank & gem selection
function takeActions() { return legal().filter((a) => a.kind === "take"); }
const sortNum = (arr) => [...arr].sort((a, b) => a - b);
function sameMultiset(a, b) { return a.length === b.length && sortNum(a).every((x, i) => x === sortNum(b)[i]); }
function isSubMultiset(sub, sup) {
  const s = sortNum(sup);
  for (const x of sub) {
    const i = s.indexOf(x);
    if (i < 0) return false;
    s.splice(i, 1);
  }
  return true;
}
function selectionAction() { return takeActions().find((a) => sameMultiset(a.tokens, app.selection)); }

function renderBank(s, me, myTurn) {
  const bank = $("#bank");
  bank.innerHTML = "";
  const takes = myTurn ? takeActions() : [];
  for (let i = 0; i < 6; i++) {
    const tk = el("div", `token t${i}` + (i === 5 ? " gold" : ""), `${s.bank[i]}<span class="lbl">${COLOR_NAMES[i]}</span>`);
    tk.dataset.token = i;
    if (i < 5) {
      const next = [...app.selection, i];
      const ok = takes.some((a) => isSubMultiset(next, a.tokens));
      if (!ok) tk.classList.add("disabled");
      else tk.onclick = () => { app.selection.push(i); render(); };
    } else {
      tk.title = "Gold is only gained by reserving a card";
    }
    bank.appendChild(tk);
  }
  const sel = $("#selection");
  sel.innerHTML = "";
  if (app.selection.length) {
    app.selection.forEach((c, k) => {
      const pip = el("div", `pip t${c}`, "");
      pip.title = "Remove";
      pip.onclick = () => { app.selection.splice(k, 1); render(); };
      sel.appendChild(pip);
    });
    const total = me.tokens.reduce((a, b) => a + b, 0) + app.selection.length;
    if (total > 10) sel.appendChild(el("span", "hint", `you'll return ${total - 10}`));
  } else if (myTurn) {
    sel.appendChild(el("span", "hint", "Click gems to take them"));
  }
  const act = myTurn && selectionAction();
  $("#btn-take").disabled = !act;
  $("#btn-take").onclick = () => { if (act) { app.selection = []; play(act.id); } };
  $("#btn-clear").disabled = !app.selection.length;
  $("#btn-clear").onclick = () => { app.selection = []; render(); };
  const pass = findLegal((a) => a.kind === "pass");
  $("#btn-pass").onclick = () => pass && play(pass.id);
}

// ---------------------------------------------------------------- insight & log
function renderInsight() {
  const box = $("#insight");
  const last = [...app.game.log].reverse().find((e) => e.by === "ai" && e.think && e.think.win_estimate !== undefined);
  if (!last) {
    box.innerHTML = `<div class="panel-title">AI insight</div><div class="empty-note">The AI's evaluation appears here after it moves.</div>`;
    return;
  }
  const t = last.think;
  const pct = Math.round(t.win_estimate * 100);
  let html = `<div class="panel-title">AI insight</div>
    <div class="row"><span>AI's win estimate</span><span><b>${pct}%</b></span></div>
    <div class="meter"><i style="width:${pct}%"></i></div>
    <div class="row"><span>Simulations last move</span><span>${t.simulations.toLocaleString()}</span></div>`;
  if (t.top && t.top.length > 1) {
    html += `<ul class="top">` + t.top.slice(0, 4).map((m) =>
      `<li><span>${m.text}</span><span>${m.visits} · ${Math.round(m.value * 100)}%</span></li>`).join("") + `</ul>`;
  }
  box.innerHTML = html;
}

function renderLog() {
  const ol = $("#log");
  ol.innerHTML = "";
  for (const e of [...app.game.log].reverse()) {
    const li = el("li", e.by === "ai" ? "ai" : "you",
      `<span class="who">${e.by === "ai" ? "AI" : "You"}</span><span>${e.action.text}</span><span class="r">R${e.round}</span>`);
    ol.appendChild(li);
  }
}

function flashLastAIMove() {
  const log = app.game.log;
  if (log.length <= app.lastLogLen) { app.lastLogLen = log.length; return; }
  const fresh = log.slice(app.lastLogLen);
  app.lastLogLen = log.length;
  for (const e of fresh) {
    if (e.by !== "ai") continue;
    const a = e.action;
    if ((a.kind === "buy" || a.kind === "reserve") && a.tier) {
      const c = document.querySelector(`[data-slot="${a.tier - 1}-${a.slot}"]`);
      if (c) c.classList.add("flash");
    }
    if (a.kind === "take") {
      for (const t of new Set(a.tokens)) {
        const tk = document.querySelector(`#bank [data-token="${t}"]`);
        if (tk) tk.classList.add("pop");
      }
    }
    toast(`AI: ${a.text}`);
  }
}

let toastTimer = null;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 2600);
}

// ---------------------------------------------------------------- playing
async function play(actionId) {
  if (app.busy) return;
  app.busy = true;
  try {
    const v = await api(`/api/games/${app.gameId}/action`, { method: "POST", body: { action: actionId } });
    app.lastLogLen = v.log.length; // don't flash our own move
    setView(v);
  } catch (err) {
    toast(err.message);
  } finally {
    app.busy = false;
  }
  runAI();
}

async function runAI() {
  if (app.busy) return;
  app.busy = true;
  try {
    while (app.game && !app.game.state.done && !app.game.your_turn) {
      const t0 = performance.now();
      const v = await api(`/api/games/${app.gameId}/ai`, { method: "POST" });
      const wait = AI_STEP_DELAY - (performance.now() - t0);
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      setView(v);
    }
  } catch (err) {
    toast(err.message);
  } finally {
    app.busy = false;
    if (app.game) render();
  }
}

$("#btn-undo").onclick = async () => {
  if (app.busy) return;
  try {
    const v = await api(`/api/games/${app.gameId}/undo`, { method: "POST" });
    app.lastLogLen = v.log.length;
    app.selection = [];
    closeModal();
    setView(v);
  } catch (err) { toast(err.message); }
};

$("#btn-hint").onclick = async () => {
  if (app.busy) return;
  app.busy = true;
  $("#btn-hint").textContent = "Thinking…";
  try {
    const h = await api(`/api/games/${app.gameId}/hint`);
    openModal("hint", `<h2>Suggestion</h2><p>After ${h.simulations.toLocaleString()} simulations:</p>
      <p style="color:var(--text);font-size:17px"><b>${h.action.text}</b></p>
      <p>Estimated win chance: ${Math.round(h.win_estimate * 100)}%</p>
      <div class="btns"><button class="btn primary" id="hint-play">Play it</button><button class="btn ghost" id="hint-close">Close</button></div>`);
    $("#hint-play").onclick = () => { closeModal(); app.selection = []; play(h.action.id); };
    $("#hint-close").onclick = closeModal;
  } catch (err) { toast(err.message); }
  finally { app.busy = false; $("#btn-hint").textContent = "Hint"; }
};

// ---------------------------------------------------------------- modals
function openModal(kind, html) {
  $("#modal").dataset.kind = kind;
  $("#modal-card").innerHTML = html;
  $("#modal").hidden = false;
}
function closeModal() {
  $("#modal").hidden = true;
  $("#modal").dataset.kind = "";
}

function returnModal(me) {
  const total = me.tokens.reduce((a, b) => a + b, 0);
  openModal("return", `<h2>Too many tokens</h2><p>You hold ${total}. Return ${total - 10} more
    (click a token to return one).</p><div class="choices" id="ret"></div>`);
  const box = $("#ret");
  for (const a of legal().filter((x) => x.kind === "return")) {
    const t = el("div", `token t${a.token}`, me.tokens[a.token]);
    t.title = `Return 1 ${COLOR_NAMES[a.token]}`;
    t.onclick = () => play(a.id);
    box.appendChild(t);
  }
}

function nobleModal(s, me) {
  openModal("noble", `<h2>Nobles visit</h2><p>You qualify for more than one noble — choose who visits you.</p>
    <div class="choices" id="nob"></div>`);
  for (const a of legal().filter((x) => x.kind === "noble")) {
    const n = nobleEl(a.noble);
    n.onclick = () => play(a.id);
    $("#nob").appendChild(n);
  }
}

function gameOverModal(s, human) {
  if ($("#modal").dataset.kind === "over") return;
  const won = s.winners.includes(human);
  const shared = s.winners.length > 1;
  const title = shared ? "Shared victory" : won ? "Victory!" : "Defeat";
  const rows = s.players.map((p, i) =>
    `<div>${i === human ? "You" : "AI"}${s.winners.includes(i) ? " ♛" : ""}</div><div>${p.points} pts</div><div>${p.bought.length} cards</div>`).join("");
  openModal("over", `<h2>${title}</h2><p>${won && !shared ? "You out-traded the machine." : shared ? "Equal points and cards." : "The AI reached the top first."}</p>
    <div class="scores"><div class="head">Player</div><div class="head">Prestige</div><div class="head">Cards</div>${rows}</div>
    <div class="btns"><button class="btn primary" id="again">Rematch</button><button class="btn ghost" id="view-board">View board</button><button class="btn ghost" data-nav="menu" id="to-menu">Menu</button></div>`);
  $("#again").onclick = startGame;
  $("#view-board").onclick = closeModal;
  $("#to-menu").addEventListener("click", closeModal);
}

// ---------------------------------------------------------------- stats dashboard
async function loadStats() {
  let st;
  try { st = await api("/api/stats"); } catch { return; }
  // ladder
  const lad = $("#ladder");
  if (st.ladder && st.ladder.ratings) {
    const entries = Object.entries(st.ladder.ratings).sort((a, b) => b[1] - a[1]);
    const max = Math.max(...entries.map((e) => e[1]), 1);
    lad.innerHTML = entries.map(([name, elo]) => `<div class="ladder-row"><div class="lbl"><span>${name}</span></div>
      <div class="bar" style="width:${Math.max(0, elo) / max * 100}%"></div><div>${Math.round(elo)}</div></div>`).join("")
      + `<div class="empty-note" style="margin-top:8px">Updated ${st.ladder.time} · random = 0</div>`;
  } else {
    lad.innerHTML = `<div class="empty-note">No ladder yet — run <code>python -m splendor ladder random greedy mcts</code>.</div>`;
  }
  // tuning
  $("#tune-chart").innerHTML = st.tune.length
    ? lineChart([
        { name: "best vs champion", color: "var(--s-gold)", pts: st.tune.map((r, i) => [i + 1, +r.best]) },
        { name: "population mean", color: "var(--s-blue)", pts: st.tune.map((r, i) => [i + 1, +r.mean]) },
      ], { y0: 0.3, y1: 0.8, xLabel: "generation" })
    : `<div class="empty-note">No tuning run yet — <code>python -m splendor tune</code>.</div>`;
  // alphazero
  const az = st.az || [];
  $("#az-chart").innerHTML = az.some((r) => r.score_vs_baseline)
    ? lineChart([{ name: "score vs MCTS baseline", color: "var(--s-green)",
        pts: az.filter((r) => r.score_vs_baseline !== "").map((r) => [+r.iteration, +r.score_vs_baseline]) }],
        { y0: 0, y1: 1, xLabel: "iteration" })
    : `<div class="empty-note">No AlphaZero training yet — <code>python -m splendor train</code>.</div>`;
  $("#az-loss").innerHTML = az.length
    ? lineChart([
        { name: "policy loss", color: "var(--s-gold)", pts: az.map((r) => [+r.iteration, +r.policy_loss]) },
        { name: "value loss", color: "var(--s-red)", pts: az.map((r) => [+r.iteration, +r.value_loss]) },
        { name: "value loss on fresh games", color: "var(--s-blue)",
          pts: az.filter((r) => r.fresh_value_loss).map((r) => [+r.iteration, +r.fresh_value_loss]) },
      ], { xLabel: "iteration" })
    : `<div class="empty-note">—</div>`;
}

function lineChart(series, opt = {}) {
  const W = 520, H = 220, L = 40, R = 12, T = 12, B = 28;
  const all = series.flatMap((s) => s.pts);
  if (!all.length) return `<div class="empty-note">—</div>`;
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1);
  const y0 = Math.min(opt.y0 ?? Infinity, ...ys), y1 = Math.max(opt.y1 ?? -Infinity, ...ys);
  const sx = (x) => L + (x - x0) / (x1 - x0) * (W - L - R);
  const sy = (y) => T + (1 - (y - y0) / (y1 - y0 || 1)) * (H - T - B);
  let g = "";
  for (let k = 0; k <= 4; k++) {
    const y = y0 + (y1 - y0) * k / 4;
    g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${sy(y)}" y2="${sy(y)}"/><text x="${L - 6}" y="${sy(y) + 4}" text-anchor="end">${+y.toFixed(2)}</text>`;
  }
  g += `<text x="${W - R}" y="${H - 6}" text-anchor="end">${opt.xLabel || ""} ${x1}</text><text x="${L}" y="${H - 6}">${x0}</text>`;
  for (const s of series) {
    const d = s.pts.map((p, i) => `${i ? "L" : "M"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join("");
    g += `<path d="${d}" fill="none" style="stroke:${s.color}" stroke-width="2"/>`;
  }
  const legend = series.map((s) => `<span><i style="background:${s.color}"></i>${s.name}</span>`).join("");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}">${g}</svg><div class="legend">${legend}</div>`;
}

// ---------------------------------------------------------------- boot
(async function boot() {
  app.meta = await api("/api/meta");
  if (!app.meta.levels.some((l) => l.id === app.level)) app.level = app.meta.levels[0].id;
  renderMenu();
  const start = location.hash.replace("#", "");
  show(start === "stats" ? "stats" : "menu");
})();

// ---------------------------------------------------------------- theme
// Light / dark: the choice is remembered per browser; without one the system setting decides.
(function themeToggle() {
  const btn = document.getElementById("btn-theme");
  const apply = (t) => {
    document.documentElement.dataset.theme = t;
    btn.textContent = t === "light" ? "☾" : "☀";
    btn.title = t === "light" ? "Switch to dark theme" : "Switch to light theme";
  };
  apply(document.documentElement.dataset.theme || "dark");
  btn.addEventListener("click", () => {
    const t = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    apply(t);
    try { localStorage.setItem("theme", t); } catch (e) { /* storage unavailable: theme lasts this visit */ }
  });
})();
