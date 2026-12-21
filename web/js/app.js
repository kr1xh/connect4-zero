// The page: draws the board and what the net thought, and moves between the human, the session and the worker.
import { Session } from "./session.js";
import { WIDTH, HEIGHT, CELLS } from "./game.js";

const $ = (id) => document.getElementById(id);
const MIN_THINK_MS = 350; // so a quick reply is still seen as a reply
const EVEN_BAND = 0.15; // within this of zero the net's score reads as about even
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const pct = (x) => `${Math.round(x * 100)}%`;
const signed = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(2)}`;

let session = new Session(true);
let worker = null; // started when a request needs it, so a worker that died is replaced
let pending = new Map();
let nextId = 0;
let token = 0; // changes with every new game, so an answer to an old game is dropped
let busy = false;
let lastDrop = -1; // ply index of the disc that should animate in

function startWorker() {
  const mine = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker = mine;
  mine.onmessage = ({ data }) => {
    const request = pending.get(data.id);
    if (!request) return;
    pending.delete(data.id);
    if (data.error) request.reject(new Error(data.error)); else request.resolve(data);
  };
  mine.onerror = (event) => {
    if (worker !== mine) return;
    for (const request of pending.values()) request.reject(new Error(event.message || "the net could not start"));
    pending.clear();
    mine.terminate();
    worker = null; // the next request starts a new one
  };
}

function stopWorker() {
  worker?.terminate();
  worker = null;
  for (const request of pending.values()) request.reject(new Error("cancelled"));
  pending.clear();
}

function ask(sims) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    if (!worker) startWorker();
    worker.postMessage({ id, moves: session.moves.map((c) => c + 1).join(""), sims });
  });
}

const playerClass = (cell) => (cell === 1 ? "p1" : "p2");
const netPlayer = () => (session.humanPlayer === 1 ? 2 : 1);

function buildBoard() {
  const board = $("board");
  board.replaceChildren();
  for (let c = 0; c < WIDTH; c++) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "col";
    button.dataset.col = c;
    button.setAttribute("aria-label", `Drop a disc in column ${c + 1}`);
    button.addEventListener("click", () => humanMove(c));
    for (let r = 0; r < HEIGHT; r++) {
      const cell = document.createElement("div");
      cell.className = "cell";
      button.append(cell);
    }
    board.append(button);
  }
  const bars = $("bars");
  bars.replaceChildren();
  for (let c = 0; c < WIDTH; c++) {
    const column = document.createElement("div");
    column.className = "barcol";
    column.innerHTML = '<div class="plot"></div><div class="number"></div>';
    column.querySelector(".number").textContent = c + 1;
    bars.append(column);
  }
}

function renderBoard() {
  const { position } = session;
  const win = new Set(session.result?.line ?? []);
  const myTurn = session.turn === "human" && !busy;
  document.querySelectorAll(".col").forEach((button, c) => {
    button.disabled = !myTurn || !position.canPlay(c);
    [...button.children].forEach((cell, r) => {
      const index = r * WIDTH + c;
      const owner = position.cells[index];
      const disc = cell.firstElementChild;
      if (!owner) { disc?.remove(); return; }
      const ply = lastDrop;
      const isNew = position.last === index && session.moves.length - 1 === ply;
      const wanted = `disc ${playerClass(owner)}${win.has(index) ? " win" : ""}${isNew ? " drop" : ""}`;
      if (disc && disc.className === wanted) return;
      const next = disc ?? document.createElement("div");
      next.className = wanted;
      next.style.setProperty("--fall", HEIGHT - r);
      if (!disc) cell.append(next);
    });
  });
  $("undo").disabled = busy || !session.canUndo;
}

function renderStatus(error, hint = "") {
  const status = $("status");
  const result = session.result;
  if (error) status.textContent = `Something went wrong: ${error.message}.${hint ? ` ${hint}` : ""}`;
  else if (result?.winner === "human") status.textContent = "You win.";
  else if (result?.winner === "net") status.textContent = "The net wins.";
  else if (result) status.textContent = "It is a draw.";
  else if (busy) status.textContent = "The net is thinking…";
  else {
    const move = session.moves.length;
    const played = move === 0 ? "" : `The net played column ${session.moves.at(-1) + 1}. `;
    status.textContent = `${played}Your move (move ${move + 1} of ${CELLS}).`;
  }
}

function renderThought() {
  const thought = session.lastThought;
  $("thought-empty").hidden = Boolean(thought);
  $("thought-body").hidden = !thought;
  document.querySelectorAll(".plot").forEach((plot) => plot.replaceChildren());
  document.querySelectorAll(".number").forEach((n, c) => n.classList.toggle("played", Boolean(thought) && thought.move === c));
  document.querySelectorAll(".barcol").forEach((column) => column.removeAttribute("title"));
  if (!thought) return;
  const total = thought.visits.reduce((a, b) => a + b, 0);
  const shares = thought.visits.map((v) => v / total);
  document.querySelectorAll(".barcol").forEach((column, c) => {
    column.title = `Column ${c + 1}: first guess ${pct(thought.priors[c])}, after searching ${pct(shares[c])} (${thought.visits[c]} of ${total} simulations)`;
  });
  document.querySelectorAll(".plot").forEach((plot, c) => {
    for (const [kind, share] of [["context", thought.priors[c]], ["main", shares[c]]]) {
      const bar = document.createElement("div");
      bar.className = `bar ${kind}`;
      bar.style.height = `${share * 100}%`;
      plot.append(bar);
    }
    if (shares[c] >= 0.1) {
      const label = document.createElement("span");
      label.className = "value";
      label.textContent = pct(shares[c]);
      label.style.bottom = `calc(${Math.max(shares[c], thought.priors[c])} * (100% - 16px) + 3px)`; // above the taller of the two bars
      plot.append(label);
    }
  });
  $("table-caption").textContent = `The net's move was column ${thought.move + 1}, after ${total} simulations.`;
  $("table").tBodies[0].replaceChildren(...thought.priors.map((p, c) => {
    const row = document.createElement("tr");
    row.innerHTML = "<td></td><td></td><td></td><td></td>";
    [c + 1, pct(p), pct(shares[c]), thought.visits[c]].forEach((v, i) => { row.children[i].textContent = v; });
    return row;
  }));
}

// score is the net's view of the position in (-1, 1): positive means the net is ahead
function renderGauge(score) {
  const fill = $("gauge-fill");
  const netAhead = score > 0;
  fill.style.width = `${Math.abs(score) * 50}%`;
  fill.style.left = netAhead ? "50%" : `${50 - Math.abs(score) * 50}%`;
  fill.style.background = `var(--${playerClass(netAhead ? netPlayer() : session.humanPlayer)})`;
  const words = Math.abs(score) < EVEN_BAND ? "It looks about even" : netAhead ? "The net is ahead" : "You are ahead";
  $("gauge-text").textContent = `${words}. The net's score is ${signed(score)}, where −1 means it expects to lose and +1 that it expects to win.`;
}

function renderSamples() {
  $("sample-you").className = `disc-sample ${playerClass(session.humanPlayer)}`;
  $("sample-net").className = `disc-sample ${playerClass(netPlayer())}`;
}

function renderFinalGauge() {
  const winner = session.result.winner;
  renderGauge(winner === "net" ? 1 : winner === "human" ? -1 : 0);
  $("gauge-text").textContent = winner === "draw" ? "The game ended in a draw." : `The game is over: ${winner === "net" ? "the net" : "you"} won.`;
}

function render(error, hint) {
  renderBoard();
  renderStatus(error, hint);
}

async function refreshGauge() {
  const mine = token;
  if (session.result) { renderFinalGauge(); return; }
  // the answer is for the position and the side to move as they are now, so an answer that arrives after a move is dropped
  const length = session.moves.length;
  const sign = session.turn === "net" ? 1 : -1;
  const current = () => mine === token && length === session.moves.length;
  try {
    const { value } = await ask(0);
    if (current()) renderGauge(sign * value);
  } catch (error) { if (current() && error.message !== "cancelled") render(error); }
}

async function netMove() {
  const mine = token;
  busy = true;
  render();
  const started = performance.now();
  try {
    const thought = await ask(Number($("strength").value));
    await sleep(Math.max(0, MIN_THINK_MS - (performance.now() - started)));
    if (mine !== token) return;
    busy = false;
    lastDrop = session.moves.length;
    session.play(thought.move, thought);
    renderThought();
    render();
    refreshGauge();
  } catch (error) {
    if (mine !== token) return;
    busy = false;
    if (session.turn === "net" && session.moves.length > 0) session.retract(); // the human's move gets no reply, so play it again
    render(error, session.turn === "net" ? "Press New game to try again." : "Your move was taken back, so you can play it again.");
  }
}

function humanMove(col) {
  if (busy || session.turn !== "human" || !session.position.canPlay(col)) return;
  lastDrop = session.moves.length;
  session.play(col);
  render();
  if (session.turn === "net") netMove(); else refreshGauge();
}

function newGame() {
  token += 1;
  if (busy) stopWorker();
  busy = false;
  lastDrop = -1;
  session = new Session(document.querySelector('input[name="side"]:checked').value === "first");
  renderSamples();
  renderThought();
  render();
  refreshGauge();
  if (session.turn === "net") netMove();
}

function undo() {
  if (busy || !session.undo()) return;
  lastDrop = -1;
  renderThought();
  render();
  refreshGauge();
}

buildBoard();
startWorker(); // loads the weights before the first request
$("new").addEventListener("click", newGame);
$("undo").addEventListener("click", undo);
document.querySelectorAll('input[name="side"]').forEach((radio) => radio.addEventListener("change", newGame));
document.addEventListener("keydown", (event) => {
  if (event.repeat || event.ctrlKey || event.metaKey || event.altKey || event.target.matches("select, input")) return;
  if (/^[1-7]$/.test(event.key)) humanMove(Number(event.key) - 1);
});
newGame();
