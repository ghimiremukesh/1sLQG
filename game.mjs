import { loadPolicies, newGame } from "./navigation.mjs";

const el = (id) => document.getElementById(id);
const canvas = el("arena"),
  ctx = canvas.getContext("2d");
const policyNames = {
  riccati: "Tree Riccati",
  nonrevealing: "Type-independent Riccati",
  ppo: "Public-belief PPO",
  recurrent: "Recurrent PPO",
};
let manifest,
  policies,
  game,
  frame,
  modelName,
  activeLayout,
  force = [0, 0];
const signed = (n) => (n >= 0 ? "+" : "−") + Math.abs(n).toFixed(2);
const pair = (a) => a.map(signed).join(", ");
const fixed = (n) => (Math.abs(n) < 0.005 ? "0.00" : signed(n));
const pct = (n) =>
  n < 0.001 ? "<0.1%" : n > 0.999 ? ">99.9%" : `${(100 * n).toFixed(1)}%`;

function draw() {
  if (!frame) return;
  const { state: x, history, command, result } = frame;
  const { width: w, height: h } = canvas.getBoundingClientRect();
  if (!w || !h) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (
    canvas.width !== Math.round(w * dpr) ||
    canvas.height !== Math.round(h * dpr)
  ) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const max = (k) =>
    Math.max(
      1.1,
      ...history.map((s) => Math.max(Math.abs(s[k]), Math.abs(s[k + 4]))),
    );
  const size = Math.min(
    (w - 58) / (2 * max(0) + 0.34),
    (h - 38) / (2 * max(1) + 0.26),
  );
  const X = (v) => w / 2 + size * v,
    Y = (v) => h / 2 - size * v;
  function line(ax, ay, bx, by, style, lw = 1, dash = []) {
    ctx.beginPath();
    ctx.strokeStyle = style;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash);
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  const gridStep = size > 50 ? 0.25 : 0.5;
  for (
    let k = Math.ceil(-w / 2 / size / gridStep);
    k <= w / 2 / size / gridStep;
    k++
  ) {
    const at = X(k * gridStep);
    line(at, 0, at, h, k === 0 ? "#365a4d" : "#254235", k === 0 ? 1 : 0.65);
  }
  for (
    let k = Math.ceil(-h / 2 / size / gridStep);
    k <= h / 2 / size / gridStep;
    k++
  ) {
    const at = Y(k * gridStep);
    line(0, at, w, at, k === 0 ? "#365a4d" : "#254235", k === 0 ? 1 : 0.65);
  }
  const palette = ["#9ce9b5", "#ffa879"];
  function label(text, px, py, color, align = "left") {
    ctx.font = "bold 11px ui-monospace, Menlo, monospace";
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    ctx.lineWidth = 3.7;
    ctx.strokeStyle = "#132a24";
    ctx.strokeText(text, px, py);
    ctx.fillStyle = color;
    ctx.fillText(text, px, py);
  }
  function arrow(px, py, dx, dy, color) {
    const norm = Math.hypot(dx, dy);
    if (norm < 0.015) return;
    const len = Math.min(w, h) * 0.115,
      ex = px + dx * len,
      ey = py - dy * len;
    line(px, py, ex, ey, color, 2.2);
    const angle = Math.atan2(ey - py, ex - px),
      a = Math.min(7, (norm * len) / 2);
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(
      ex - a * Math.cos(angle - 0.54),
      ey - a * Math.sin(angle - 0.54),
    );
    ctx.lineTo(
      ex - a * Math.cos(angle + 0.54),
      ey - a * Math.sin(angle + 0.54),
    );
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
  }
  manifest.targets.forEach(([tx, ty], i) => {
    const px = X(tx),
      py = Y(ty),
      hit = result?.goal === i;
    ctx.strokeStyle = hit ? "#ffdb82" : "#a7bb9d";
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 4]);
    ctx.strokeRect(px - 17, py - 17, 34, 34);
    ctx.setLineDash([]);
    ctx.fillStyle = hit ? "#ffdb82" : "#293e30";
    ctx.fillRect(px - 11, py - 11, 22, 22);
    ctx.strokeStyle = hit ? "#ffdb82" : "#dae7c8";
    ctx.strokeRect(px - 11, py - 11, 22, 22);
    ctx.textBaseline = "middle";
    ctx.textAlign = "center";
    ctx.fillStyle = hit ? "#293e30" : "#e5efd4";
    ctx.font = "bold 11px ui-monospace, Menlo, monospace";
    ctx.fillText(i ? "R" : "L", px, py + 0.5);
  });
  for (const [j, start] of [0, 4].entries()) {
    const color = palette[j],
      px = X(x[start] + elapsed * x[start + 2]),
      py = Y(x[start + 1] + elapsed * x[start + 3]);
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.globalAlpha = 0.76;
    ctx.setLineDash(j ? [4, 4] : []);
    history.forEach((s, i) => {
      if (i === 0) ctx.moveTo(X(s[start]), Y(s[start + 1]));
      else ctx.lineTo(X(s[start]), Y(s[start + 1]));
    });
    ctx.lineTo(px, py);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    if (!result) arrow(px, py, ...(j ? force : command), color);
    ctx.beginPath();
    if (j) {
      ctx.moveTo(px, py - 7);
      ctx.lineTo(px + 7, py);
      ctx.lineTo(px, py + 7);
      ctx.lineTo(px - 7, py);
      ctx.closePath();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.stroke();
    } else {
      ctx.arc(px, py, 6, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
    }
    label(
      j ? "YOU" : "P1",
      px + (j ? 11 : -11),
      py + (j ? 12 : -12),
      color,
      j ? "left" : "right",
    );
  }
  // Scale bar stays in world units as the arena expands to fit players who venture out.
  const length = size * 0.5,
    px = w - 17 - length,
    py = h - 15;
  line(px, py, px + length, py, "#9bb2a2");
  line(px, py - 3, px, py + 3, "#9bb2a2");
  line(px + length, py - 3, px + length, py + 3, "#9bb2a2");
  ctx.fillStyle = "#a6baac";
  ctx.font = "9px ui-monospace, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("0.5 units", px + length / 2, py - 7);
}

function refresh() {
  const { state: x, initial, count, command, result, belief } = frame;
  el("model-name").textContent = policyNames[modelName];
  el("prior").textContent = `${initial[0] * 100}% / ${initial[1] * 100}%`;
  el("step").textContent = result
    ? `25 moves complete`
    : `Decision ${String(count + 1).padStart(2, "0")} / ${manifest.steps}`;
  el("live-controls").hidden = !!result;
  el("outcome").hidden = !result;
  if (result) {
    el("reveal").textContent =
      `The ${result.goal ? "right" : "left"} landmark was the target.`;
    el("score").textContent =
      (result.score >= 0 ? "+" : "−") + Math.abs(result.score).toFixed(3);
    el("your-dist").textContent = result.p2.toFixed(3);
    el("their-dist").textContent = result.p1.toFixed(3);
  }
  el("belief").textContent = `Left ${pct(belief[0])} · Right ${pct(belief[1])}`;
  const data = [
    ["P1 position", pair(x.slice(0, 2))],
    ["P1 velocity", pair(x.slice(2, 4))],
    ["Your position", pair(x.slice(4, 6))],
    ["Your velocity", pair(x.slice(6, 8))],
  ];
  if (command) data.push(["P1 command", pair(command)]);
  el("state").replaceChildren(
    ...data.map(([key, value]) => {
      const row = document.createElement("div"),
        dt = document.createElement("dt"),
        dd = document.createElement("dd");
      dt.textContent = key;
      dd.textContent = value;
      row.append(dt, dd);
      return row;
    }),
  );
  if (result)
    el("status").textContent =
      `${el("reveal").textContent} Your score ${el("score").textContent}.`;
}
function aim(x, y) {
  force = [x, y].map(
    (n) => Math.round(100 * Math.max(-1, Math.min(1, n))) / 100,
  );
  el("fx").value = force[0];
  el("fy").value = force[1];
  el("vx").textContent = fixed(force[0]);
  el("vy").textContent = fixed(force[1]);
  el("puck").style.left = `${50 + 44 * force[0]}%`;
  el("puck").style.top = `${50 - 44 * force[1]}%`;
  draw();
}
const arrows = new Set(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]);
const held = new Set();
let phase = "ready",
  elapsed = 0,
  lastPaint = 0,
  animation = 0,
  pointerId = null;

function updateClockControls() {
  el("clock").disabled = !game || phase === "finished";
  el("clock").textContent = {
    ready: "Start clock",
    running: "Pause",
    paused: "Resume",
    finished: "Finished",
  }[phase];
  el("move-title").textContent = {
    ready: "Ready to steer",
    running: "Steering",
    paused: "Paused",
    finished: "Round complete",
  }[phase];
  document.querySelector(".live-dot").dataset.phase = phase;
}
function animate(now) {
  if (phase !== "running") return;
  // Keep each public P1 command on screen. A delayed frame never advances
  // several policy decisions before the human can see and respond to them.
  elapsed += Math.min(
    manifest.dt,
    (Math.max(0, now - lastPaint) * Number(el("speed").value)) / 1000,
  );
  lastPaint = now;
  if (elapsed + 1e-10 >= manifest.dt) {
    elapsed = Math.max(0, elapsed - manifest.dt);
    frame = game.move(force);
    if (frame.result) {
      phase = "finished";
      elapsed = 0;
      clearSteering();
      updateClockControls();
    }
    refresh();
  }
  draw();
  if (phase === "running") animation = requestAnimationFrame(animate);
}
function clearSteering() {
  held.clear();
  pointerId = null;
  aim(0, 0);
}
function run() {
  if (
    !game ||
    phase === "running" ||
    phase === "finished" ||
    el("setup").open ||
    document.hidden
  )
    return;
  phase = "running";
  lastPaint = performance.now();
  updateClockControls();
  el("status").textContent = "Clock running.";
  animation = requestAnimationFrame(animate);
}
function pause() {
  if (phase !== "running") return;
  cancelAnimationFrame(animation);
  phase = "paused";
  clearSteering();
  updateClockControls();
  el("status").textContent = "Clock paused.";
}
function toggleClock() {
  if (phase === "running") pause();
  else run();
}
function start() {
  cancelAnimationFrame(animation);
  held.clear();
  pointerId = null;
  elapsed = 0;
  phase = "ready";
  modelName = el("opponent").value;
  activeLayout = el("layout").value;
  const descriptions = {
    p2: "You closer to both",
    p1: "P1 closer to both",
    split: "One goal each",
    random: "Unrestricted",
  };
  el("layout-name").textContent = descriptions[activeLayout];
  const prior = Number(el("initial").value);
  game = newGame(policies[modelName], manifest, prior, activeLayout);
  frame = game.view();
  for (const button of document.querySelectorAll("[data-prior]")) {
    button.disabled = false;
    button.setAttribute(
      "aria-pressed",
      String(Number(button.dataset.prior) === prior),
    );
  }
  el("reveal").textContent = "";
  aim(0, 0);
  refresh();
  updateClockControls();
  el("settings").disabled = false;
  el("status").textContent = "Round ready. Hold an arrow key to start.";
}
function syncSettings() {
  el("opponent").value = modelName;
  el("layout").value = activeLayout;
  el("initial").value = String(frame.initial[0]);
}
function settings() {
  pause();
  syncSettings();
  el("setup").showModal();
}
el("settings").addEventListener("click", settings);
el("again").addEventListener("click", settings);
el("close").addEventListener("click", () => el("setup").close());
el("setup-form").addEventListener("submit", (e) => {
  e.preventDefault();
  el("setup").close();
  start();
  canvas.focus({ preventScroll: true });
});
for (const button of document.querySelectorAll("[data-prior]")) {
  button.addEventListener("click", () => {
    if (phase === "running" || phase === "paused") {
      settings();
      el("initial").value = button.dataset.prior;
      return;
    }
    syncSettings();
    el("initial").value = button.dataset.prior;
    start();
    canvas.focus({ preventScroll: true });
  });
}
el("clock").addEventListener("click", toggleClock);
el("coast").addEventListener("click", clearSteering);
for (const id of ["fx", "fy"])
  el(id).addEventListener("input", () => {
    held.clear();
    aim(Number(el("fx").value), Number(el("fy").value));
    run();
  });
el("speed").addEventListener("change", () =>
  canvas.focus({ preventScroll: true }),
);
let origin = null;
function steerPointer(e) {
  const pad = e.currentTarget === el("pad"),
    r = e.currentTarget.getBoundingClientRect();
  if (pad)
    aim(
      ((e.clientX - r.left) / r.width - 0.5) / 0.44,
      (0.5 - (e.clientY - r.top) / r.height) / 0.44,
    );
  else aim((e.clientX - origin[0]) / 48, (origin[1] - e.clientY) / 48);
}
for (const area of [el("pad"), canvas]) {
  area.addEventListener("pointerdown", (e) => {
    if (!game || phase === "finished" || pointerId !== null || e.button !== 0)
      return;
    pointerId = e.pointerId;
    origin = [e.clientX, e.clientY];
    held.clear();
    area.setPointerCapture(pointerId);
    canvas.focus({ preventScroll: true });
    steerPointer(e);
    run();
  });
  area.addEventListener("pointermove", (e) => {
    if (e.pointerId === pointerId) steerPointer(e);
  });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"])
    area.addEventListener(type, (e) => {
      if (e.pointerId === pointerId) {
        pointerId = null;
        aim(0, 0);
      }
    });
}
function aimKeys() {
  aim(
    Number(held.has("ArrowRight")) - Number(held.has("ArrowLeft")),
    Number(held.has("ArrowUp")) - Number(held.has("ArrowDown")),
  );
}
document.addEventListener("keydown", (e) => {
  if (
    !game ||
    phase === "finished" ||
    el("setup").open ||
    e.ctrlKey ||
    e.metaKey ||
    e.altKey ||
    e.defaultPrevented
  )
    return;
  if (
    e.target.closest("input,select,textarea,summary,a,[contenteditable=true]")
  )
    return;
  if (arrows.has(e.key)) {
    e.preventDefault();
    if (e.repeat || pointerId !== null) return;
    held.add(e.key);
    aimKeys();
    run();
  } else if (
    e.code === "Space" &&
    (!e.target.closest("button") || e.target === el("clock"))
  ) {
    e.preventDefault();
    if (!e.repeat) toggleClock();
  }
});
document.addEventListener("keyup", (e) => {
  if (held.delete(e.key)) {
    e.preventDefault();
    aimKeys();
  }
});
window.addEventListener("blur", pause);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
window.addEventListener("pagehide", pause);

new ResizeObserver(draw).observe(canvas);
async function init() {
  const [meta, weights] = await Promise.all(
    ["./assets/navigation.json", "./assets/navigation.f32"].map(
      async (path) => {
        const r = await fetch(path);
        if (!r.ok) throw new Error(`Could not load ${path}`);
        return r;
      },
    ),
  );
  manifest = await meta.json();
  const bytes = await weights.arrayBuffer();
  const digest = Array.from(
    new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
    (v) => v.toString(16).padStart(2, "0"),
  ).join("");
  if (digest !== manifest.weights_sha256)
    throw new Error("The downloaded weights differ from the policy manifest.");
  policies = loadPolicies(manifest, bytes);
  const params = new URLSearchParams(location.search);
  for (const [param, id] of [
    ["prior", "initial"],
    ["layout", "layout"],
  ]) {
    const selection = params.get(param);
    if (Array.from(el(id).options).some((o) => o.value === selection))
      el(id).value = selection;
  }
  start();
}
init().catch((e) => {
  el("step").textContent = "Policy unavailable";
  el("status").className = "error";
  el("status").textContent = `${e.message} Reload the page to try again.`;
});
