// The browser game's logic and drawing. The engine (engine.ts) runs in a worker,
// so every call to it is answered asynchronously. Cells are row * 10 + col;
// placement slots are top-left cell * 2 + vertical; outcomes 0 miss, 1 hit,
// 2 + ship for a sinking.
import { type Engine, loadEngine } from "./engine";
import type { Command } from "./runtime";
import { SHIPS, TEXT, cellName as name } from "./shared";

type Phase = "loading" | "placing" | "battle" | "over";
interface Side { shots: Map<number, number>; sunk: number[]; count: number; last: number | null }
interface Chart { cells: HTMLButtonElement[]; layer: HTMLDivElement }

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const KEYS = matchMedia("(hover: hover)").matches; // keyboard hints only where there is likely a keyboard
const OUT = (o: number) => (o === 0 ? "miss" : o === 1 ? "hit" : "sunk");

/** Ship cells of a placement slot, or null off the board. */
function cellsOf(len: number, slot: number): number[] | null {
  const start = slot >> 1, vertical = slot & 1, r = Math.floor(start / 10), c = start % 10;
  if (vertical ? r + len > 10 : c + len > 10) return null;
  return Array.from({ length: len }, (_, k) => start + (vertical ? 10 * k : k));
}
const placed = (len: number, slot: number) => cellsOf(len, slot) as number[]; // slots in the fleet are valid
/** Whether this is a fleet: five ships on the chart, none over another. Game.astro checks the same before the first paint. */
function legal(fleet: unknown): fleet is number[] {
  if (!Array.isArray(fleet) || fleet.length !== SHIPS.length) return false;
  const cells = SHIPS.map(([, len], s) => {
    const slot: unknown = fleet[s];
    return typeof slot === "number" && Number.isInteger(slot) && slot >= 0 && slot < 200 ? cellsOf(len, slot) : null;
  });
  return cells.every((c) => c !== null) && new Set(cells.flat()).size === 17;
}
/** A random legal fleet, drawn as the engine's Layout::random does (uniform over all fleets), so it needs no engine. */
function randomSlots(): number[] {
  for (;;) {
    const taken = new Set<number>();
    let clear = true;
    const slots = SHIPS.map(([, len]) => {
      let slot: number, cells: number[] | null;
      do {
        slot = Math.floor(Math.random() * 200);
        cells = cellsOf(len, slot);
      } while (!cells);
      for (const c of cells) {
        if (taken.has(c)) clear = false;
        taken.add(c);
      }
      return slot;
    });
    if (clear) return slots;
  }
}
const newSide = (): Side => ({ shots: new Map(), sunk: [], count: 0, last: null });

let engine: Promise<Engine>;
let inWorker = false;
const S = {
  phase: "loading" as Phase,
  fleet: [null, null, null, null, null] as (number | null)[],
  selected: null as number | null, // the ship in hand while placing
  vertical: false,
  hover: null as number | null,
  you: newSide(), // your shots at the engine
  it: newSide(), // the engine's at you
  yourTurn: true,
  record: { w: 0, l: 0, winShots: [] as number[] },
};

function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}) {
  return Object.assign(document.createElement(tag), props);
}

/** A chart from the page's markup (Chart.astro), with its cells wired up. */
function chart(root: HTMLElement, click: (i: number) => void, hover?: (i: number | null) => void): Chart {
  const sea = root.querySelector<HTMLDivElement>(".sea")!;
  const cells = [...sea.querySelectorAll<HTMLButtonElement>(".cell")];
  const delegate = (action: (i: number) => void) => (e: Event) => {
    const cell = (e.target as Element).closest<HTMLButtonElement>(".cell");
    if (cell) action(cells.indexOf(cell));
  };
  sea.addEventListener("click", delegate(click));
  if (hover) {
    sea.addEventListener("pointerover", delegate(hover));
    sea.addEventListener("focusin", delegate(hover));
    sea.addEventListener("pointerleave", () => hover(null));
  }
  return { cells, layer: sea.querySelector<HTMLDivElement>(".layer")! };
}

let target: Chart, home: Chart;
let hulls: HTMLElement[], rows: HTMLButtonElement[];
let occupied = new Map<number, number>();
let ghost: HTMLElement, ring: HTMLElement;
let hovered: HTMLElement | undefined;

// ---------- placement ----------
function fleetCells() {
  const occ = new Map<number, number>();
  S.fleet.forEach((slot, s) => {
    if (slot !== null) placed(SHIPS[s][1], slot).forEach((c) => occ.set(c, s));
  });
  return occ;
}
const nextUnplaced = () => {
  const n = S.fleet.findIndex((x) => x === null);
  return n >= 0 ? n : null;
};
function pick(s: number) {
  // Picking the ship already in hand puts it back where it was; the next unplaced ship, if any, comes to hand.
  S.selected = S.selected === s && S.fleet[s] !== null ? nextUnplaced() : s;
  renderPlacement();
}
const overlaps = (cells: number[], ship: number) => cells.some((c) => occupied.has(c) && occupied.get(c) !== ship);
function placeAt(cell: number) {
  const s = S.selected;
  const ship = occupied.get(cell);
  if (s === null) {
    if (ship !== undefined) pick(ship);
    return;
  }
  const slot = cell * 2 + (S.vertical ? 1 : 0);
  const cells = cellsOf(SHIPS[s][1], slot);
  if (cells && !overlaps(cells, s)) {
    S.fleet[s] = slot;
    S.selected = nextUnplaced();
    note(`${SHIPS[s][0]} placed at ${span(cells)}.`);
    renderPlacement(s);
  } else if (ship !== undefined && ship !== s) {
    pick(ship); // a click on another ship swaps to it; the one in hand stays where it was
  } else {
    flash(cells ? "It would overlap another ship." : `The ${SHIPS[s][0]} runs off the chart there.`);
  }
}
function randomFleet() {
  S.fleet = randomSlots();
  S.selected = null;
  note(TEXT.random);
  renderPlacement("all");
}
function clearFleet() {
  S.fleet = [null, null, null, null, null];
  S.selected = 0;
  note(null);
  renderPlacement();
}
function setVertical(v: boolean) {
  S.vertical = v;
  renderPlacement();
}

// ---------- battle ----------
let game = 0;
let starting = false;
const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));
const call = (command: Command) => engine.then((run) => run(command)).catch((err: Error) => {
  stopped(`The engine stopped: ${err.message}.`);
  return new Promise<never>(() => {});
});

// Only the latest request can change the overlay. A toggle, a shot, a
// resignation or a new game can all supersede an outstanding reply.
let heatRequest = 0;
const heatOn = () => $<HTMLInputElement>("heat").checked;
async function refreshHeat() {
  const request = ++heatRequest;
  if (!heatOn()) return renderHeat(null);
  const values = await call(["bs_update_heat"]);
  if (request === heatRequest && values instanceof Float32Array) renderHeat(values);
}

async function startBattle() {
  if (S.phase !== "placing" || starting) return;
  starting = true;
  clearTimeout(flashTimer);
  $<HTMLButtonElement>("start").disabled = true;
  $("dock").inert = true;
  say(TEXT.starting, "Getting the engine ready.");
  const [ok] = await call(["bs_set_fleet", ...(S.fleet as number[])]);
  $("dock").inert = false;
  starting = false;
  if (!ok) {
    renderDock();
    return flash("Every ship needs a place on the chart.");
  }
  try {
    localStorage.setItem("broadside.fleet", JSON.stringify(S.fleet));
  } catch {}
  S.phase = "battle";
  S.selected = S.hover = null;
  S.yourTurn = Math.random() < 0.5;
  log(S.yourTurn ? "Coin toss: you fire first" : "Coin toss: the engine fires first", "");
  setBattle(true);
  if (S.yourTurn) playerTurn();
  else engineMove(true);
}

function playerTurn() {
  S.yourTurn = true;
  $("target").classList.add("ready");
  say("Your shot", "Pick a cell in enemy waters.");
  if (heatOn()) refreshHeat();
  if (inWorker) call(["bs_ponder"]);
}

async function playerFire(cell: number) {
  if (S.phase !== "battle" || !S.yourTurn || S.you.shots.has(cell)) return;
  S.yourTurn = false;
  $("target").classList.remove("ready");
  const g = game;
  const b = target.cells[cell];
  b.classList.add("pending");
  const [o, won] = await call(["bs_player_fire", cell]);
  if (g !== game || S.phase !== "battle") return;
  b.classList.remove("pending");
  if (o < 0) return playerTurn();
  record(S.you, target, cell, o);
  if (won) return finish(true);
  engineMove(false);
}

async function engineMove(first: boolean) {
  say("The engine is aiming…", "It weighs every fleet that could be hiding.");
  const g = game;
  // Leave a beat to see the splash. The worker has already started choosing
  // during the player's turn. Without it, use this time for the search.
  // Resigning before the shot lands discards the choice.
  if (!first) {
    const pause = wait(120);
    if (!inWorker) await call(["bs_ponder"]);
    await pause;
  }
  if (g !== game || S.phase !== "battle") return;
  const [r, won] = await call(["bs_engine_fire"]);
  if (g !== game || S.phase !== "battle") return;
  record(S.it, home, r >> 4, r & 15);
  if (won) return finish(false);
  playerTurn();
}

function record(side: Side, chart: Chart, cell: number, o: number) {
  const mine = side === S.you;
  const b = chart.cells[cell];
  side.shots.set(cell, o);
  side.count++;
  if (side.last !== null) chart.cells[side.last].classList.remove("fresh");
  side.last = cell;
  const outcome = o >= 2 ? SHIPS[o - 2][0] + " sunk" : OUT(o);
  if (o >= 2) {
    side.sunk.push(o - 2);
    $(mine ? "enemy-fleet" : "my-fleet").children[o - 2].classList.add("down");
    if (!mine) hulls[o - 2].classList.add("sunk");
  }
  b.className = "cell fresh " + (o === 0 ? "miss" : "hit") + (mine && o >= 2 ? " sinker" : "");
  if (mine) b.setAttribute("aria-label", name(cell) + ", " + outcome);
  else {
    ++heatRequest;
    b.replaceChildren(ring);
    labelHome(cell);
  }
  $(mine ? "you-shots" : "it-shots").textContent = (mine ? "" : "engine: ") + side.count + (side.count === 1 ? " shot" : " shots");
  log(`${name(cell)} ${outcome}`, (mine ? "you " : "it ") + (o === 1 ? "h" : o >= 2 ? "s" : ""));
}

async function finish(youWon: boolean) {
  if (S.phase !== "battle") return;
  S.phase = "over";
  S.yourTurn = false;
  $("target").classList.remove("ready");
  for (const cell of target.cells) {
    cell.disabled = true;
    cell.classList.remove("pending", "open");
  }
  $("resign").hidden = true;
  $("new-game").hidden = false;
  say("Game over", "Your fleet stays where it was for the next game.");
  if (youWon) {
    S.record.w++;
    S.record.winShots.push(S.you.count);
  } else S.record.l++;
  const hits = (side: Side) => [...side.shots.values()].filter((o) => o > 0).length;
  const b = $("banner");
  b.className = b.className.replace(/\b(win|lose)\b/g, "").trim() + (youWon ? " win" : " lose");
  const left = 17 - hits(S.you);
  const [heading, line] = youWon
    ? [`Victory in ${S.you.count} shots`, `You sank the engine's fleet first. It had ${17 - hits(S.it)} of your ship cells still to find.`]
    : [`The engine wins in ${S.it.count} shots`, `You had ${left} ship cell${left === 1 ? "" : "s"} left to find. Its fleet is outlined in enemy waters.`];
  b.replaceChildren(el("h3", { textContent: heading }), el("p", { textContent: line }));
  b.hidden = false;
  $("rec-w").textContent = String(S.record.w);
  $("rec-l").textContent = String(S.record.l);
  const ws = S.record.winShots;
  $("rec-avg").textContent = ws.length ? (ws.reduce((a, b) => a + b, 0) / ws.length).toFixed(1) : "–";

  // Queue learning before another game can start, without holding up the
  // reveal for the learner or for the final heat map.
  const g = game;
  const reveal = call(["bs_reveal"]);
  call(["bs_finish"]);
  if (heatOn()) refreshHeat();
  // The next fleet can take a while: look for it before it is asked for, but
  // never on the page's own thread.
  if (inWorker) call(["bs_prepare"]);
  const slots = await reveal;
  if (g !== game) return;
  for (const b of $("target").querySelectorAll(".sinker")) b.classList.remove("sinker");
  slots.forEach((slot, s) => {
    const hull = el("div", { className: S.you.sunk.includes(s) ? "hull sunk" : "hull reveal" });
    position(hull, SHIPS[s][1], slot);
    target.layer.append(hull);
  });
}
/** The fleet the player last went into battle with, if any. */
function savedFleet(): number[] | null {
  let saved: unknown = null;
  try {
    saved = JSON.parse(localStorage.getItem("broadside.fleet") ?? "null");
  } catch {}
  return legal(saved) ? saved : null;
}
function newGame() {
  game++;
  ++heatRequest;
  call(["bs_new_game", Math.random() * 2 ** 52]);
  Object.assign(S, { phase: "placing", selected: null, hover: null, you: newSide(), it: newSide() });
  setBattle(false);
  $("log").replaceChildren();
  $("banner").hidden = true;
  const saved = savedFleet();
  if (!saved) return randomFleet();
  S.fleet = saved;
  note(TEXT.saved);
  renderPlacement();
}

// ---------- view ----------
let flashTimer: ReturnType<typeof setTimeout> | undefined;
let notice: string | null = null;
const note = (text: string | null) => (notice = text);
/** The status line: a heading and a line under it. Left as it is when they haven't changed,
 * so the line Game.astro wrote before the first paint stays (redrawn, it would count as a late paint). */
function say(head: string, line: string) {
  const msg = $("msg");
  if (!msg) return; // the engine stopped, and says so in its place
  if (msg.childNodes.length === 2 && msg.textContent === head + line) return;
  msg.replaceChildren(head, el("span", { className: "msg-sub", textContent: line }));
}
function flash(text: string) {
  say(text, KEYS ? "Try another cell, or turn it with R." : "Try another cell, or turn it.");
  clearTimeout(flashTimer);
  flashTimer = setTimeout(renderStatus, 1800);
}
function log(text: string, cls: string) {
  $("log").prepend(el("li", { textContent: text, className: cls }));
}
function position(d: HTMLElement, len: number, slot: number) {
  const start = slot >> 1, v = slot & 1, r = Math.floor(start / 10), c = start % 10;
  d.style.cssText = `left:${c * 10}%;top:${r * 10}%;width:${(v ? 1 : len) * 10}%;height:${(v ? len : 1) * 10}%`;
}
const span = (cells: number[]) => `${name(cells[0])}–${name(cells[cells.length - 1])}`;
const pips = (len: number) => {
  const p = el("span", { className: "pips" });
  for (let k = 0; k < len; k++) p.append(el("i"));
  return p;
};

function renderDock() {
  rows.forEach((b, s) => {
    const slot = S.fleet[s], sel = S.selected === s;
    b.classList.toggle("placed", slot !== null);
    b.classList.toggle("sel", sel);
    b.setAttribute("aria-pressed", String(sel));
    const where = sel ? (slot !== null ? "Moving" : "In hand") : slot !== null ? span(placed(SHIPS[s][1], slot)) : "Not placed";
    const label = b.querySelector(".where")!;
    if (label.textContent !== where) label.textContent = where;
  });
  const ready = S.fleet.every((x) => x !== null);
  $<HTMLButtonElement>("start").disabled = !ready || S.selected !== null;
  $("dir-h").setAttribute("aria-pressed", String(!S.vertical));
  $("dir-v").setAttribute("aria-pressed", String(S.vertical));
  const s = S.selected;
  $("dock-hint").textContent =
    s !== null
      ? `Click a cell for the ${SHIPS[s][0]}'s ${S.vertical ? "top" : "left"} end.` +
        (S.fleet[s] !== null ? (KEYS ? " Esc puts it back." : " Tap it in this list to put it back.") : "")
      : TEXT.pickHint;
}

function renderHover() {
  const { selected, hover, vertical } = S;
  const ship = selected === null && hover !== null ? occupied.get(hover) : undefined;
  const next = ship === undefined ? undefined : hulls[ship];
  if (hovered !== next) {
    hovered?.classList.remove("hover");
    next?.classList.add("hover");
    hovered = next;
  }
  if (hover === null || selected === null) return ghost.remove();
  const len = SHIPS[selected][1], slot = hover * 2 + Number(vertical);
  const cells = cellsOf(len, slot);
  const bad = !cells || overlaps(cells, selected);
  ghost.classList.toggle("bad", bad);
  // Off the chart, show just the part that fits.
  position(ghost, cells ? len : 10 - (vertical ? Math.floor(hover / 10) : hover % 10), slot);
  if (!ghost.parentNode) home.layer.append(ghost);
}

function labelHome(i: number, chance = "") {
  const ship = occupied.get(i), o = S.it.shots.get(i);
  const label = name(i) + (ship !== undefined ? ", " + SHIPS[ship][0] : "") +
    (o === undefined ? "" : ", " + OUT(o)) + (chance ? `, engine's chance ${chance}` : "");
  const b = home.cells[i];
  if (b.getAttribute("aria-label") !== label) b.setAttribute("aria-label", label);
}

function renderPlacement(fresh?: number | "all") {
  clearTimeout(flashTimer);
  const before = occupied;
  occupied = fleetCells();
  for (const i of new Set([...before.keys(), ...occupied.keys()])) labelHome(i);
  S.fleet.forEach((slot, s) => {
    const h = hulls[s];
    if (slot === null) return h.remove();
    const cls = S.selected === s ? "hull lifted" : "hull movable";
    h.className = cls + (fresh === s || fresh === "all" ? " fresh" : "");
    position(h, SHIPS[s][1], slot);
    if (!h.parentNode) home.layer.append(h);
  });
  hovered = undefined;
  renderHover();
  renderDock();
  $("it-shots").textContent = `${S.fleet.filter((x) => x !== null).length} of 5 placed`;
  renderStatus();
}

function renderStatus() {
  const ready = S.fleet.every((x) => x !== null);
  if (S.selected !== null) {
    const [n, len] = SHIPS[S.selected];
    const turn = KEYS ? "Press R to turn it." : "Turn it with Across or Down.";
    say(S.fleet[S.selected] === null ? `Place your ${n}` : `Move your ${n}`, notice ?? `${len} cells, ${S.vertical ? "down" : "across"}. ${turn}`);
  } else say(ready ? TEXT.ready : "Place your fleet", notice ?? TEXT.moveOn);
  notice = null;
}

function setBattle(active: boolean) {
  const root = document.querySelector(".game")!;
  root.classList.toggle("placing", !active);
  root.classList.toggle("battle", active);
  for (const id of ["target-col", "my-fleet", "heat-toggle", "log-box", "resign"]) $(id).hidden = !active;
  $("dock").hidden = active;
  $("new-game").hidden = true;
  $("heat-scale").hidden = !heatOn();
  $("it-shots").textContent = "engine: 0 shots";
  $("you-shots").textContent = "0 shots";
  ghost.remove();
  hovered = undefined;
  for (const h of hulls) h.className = "hull";
  target.layer.replaceChildren();
  target.cells.forEach((b, i) => {
    b.disabled = !active;
    b.className = active ? "cell open" : "cell";
    if (!active) b.setAttribute("aria-label", name(i));
  });
  home.cells.forEach((b, i) => {
    b.tabIndex = active ? -1 : 0;
    if (!active && (b.childElementCount || b.className !== "cell")) {
      b.className = "cell";
      b.replaceChildren();
      labelHome(i);
    }
  });
  if (!active) return;
  for (const list of [$("my-fleet"), $("enemy-fleet")]) {
    list.replaceChildren(...SHIPS.map(([n, len]) => {
      const li = el("li", { className: "tally-ship" });
      li.append(pips(len), n);
      return li;
    }));
  }
}

function renderHeat(values: Float32Array | null) {
  home.cells.forEach((b, i) => {
    if (S.it.shots.has(i)) return;
    if (!values) {
      b.replaceChildren();
      return labelHome(i);
    }
    const h = values[i];
    const chance = h <= 0 ? "0%" : h >= 1 ? "100%" : h < 0.005 ? "under 1%" : h > 0.995 ? "over 99%" : Math.round(h * 100) + "%";
    if (!b.firstChild) b.append(el("span", { className: "heat" }), el("span", { className: "pct" }));
    const shade = b.firstElementChild as HTMLElement, pct = b.lastElementChild!;
    shade.style.opacity = (h * 0.85).toFixed(3);
    const text = `${name(i)}: ${chance}`;
    if (pct.textContent !== text) pct.textContent = text;
    labelHome(i, chance);
  });
}

// ---------- boot ----------
export function start() {
  engine = loadEngine().then(async ({ run, background }) => {
    inWorker = background;
    await run(["bs_new_game", Math.random() * 2 ** 52]);
    return run;
  });
  engine.catch((err: Error) => stopped(`The engine could not start: ${err.message}.`));
  target = chart($("target"), playerFire);
  home = chart($("home"), (i) => {
    if (S.phase === "placing" && !starting) placeAt(i);
  }, (i) => {
    if (S.phase !== "placing" || starting || S.hover === i) return;
    S.hover = i;
    renderHover();
  });
  ghost = el("div", { className: "hull ghost" });
  ring = el("span", { className: "ring" });
  rows = [...document.querySelectorAll<HTMLButtonElement>("#dock-ships .ship-row")];
  rows.forEach((row, s) => row.addEventListener("click", () => pick(s)));
  const drawnHulls = home.layer.querySelectorAll<HTMLElement>(".hull");
  hulls = SHIPS.map((_, s) => drawnHulls[s] ?? el("div"));
  // Keyboard navigation (Tab, arrows) turns focus rings on; a pointer turns them off again.
  document.addEventListener("keydown", (e) => {
    if (e.key === "Tab" || e.key.startsWith("Arrow")) document.documentElement.classList.add("kbd");
  });
  document.addEventListener("pointerdown", () => document.documentElement.classList.remove("kbd"));
  document.addEventListener("keydown", (e) => {
    if (S.phase !== "placing" || starting || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "r" || e.key === "R") setVertical(!S.vertical);
    if (e.key === "Escape" && S.selected !== null && S.fleet[S.selected] !== null) pick(S.selected);
  });
  $("dir-h").addEventListener("click", () => setVertical(false));
  $("dir-v").addEventListener("click", () => setVertical(true));
  $("random").addEventListener("click", randomFleet);
  $("clear").addEventListener("click", clearFleet);
  $("start").addEventListener("click", startBattle);
  $("resign").addEventListener("click", () => finish(false));
  $("new-game").addEventListener("click", newGame);
  $("heat").addEventListener("change", () => {
    $("heat-scale").hidden = !heatOn();
    refreshHeat();
  });

  // Keep the hulls, labels and dock already drawn by Game.astro.
  S.phase = "placing";
  const drawn = JSON.parse($("home").dataset.fleet ?? "null") as number[] | null;
  if (drawn) {
    S.fleet = drawn;
    occupied = fleetCells();
    for (const i of occupied.keys()) labelHome(i);
  } else randomFleet();
  if ($("start").dataset.pressed) startBattle();
}
/** The engine is out: the game stops, with the reason in place of the status line. */
function stopped(why: string) {
  game++;
  S.phase = "loading";
  $("dock").hidden = true;
  $("msg")?.replaceWith(el("div", { className: "error", textContent: why }));
}
