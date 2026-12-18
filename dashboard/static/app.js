// cuda-vo dashboard: vanilla JS + SVG, no external libraries (works offline).
"use strict";

const $ = (id) => document.getElementById(id);
const root = document.querySelector(".viz-root");
const css = (n) => getComputedStyle(root).getPropertyValue(n).trim();
async function api(path, opt) {
  const r = await fetch(path, opt);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
const post = (path, body) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const fmt = (v, d = 2) => (v == null || Number.isNaN(+v) ? "–" : (+v).toFixed(d));
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// Colour follows the backend (fixed categorical slots), never its rank.
const BACKEND_VAR = { cuda: "--series-1", cpu1: "--series-2", cpu: "--series-2", cpuN: "--series-3",
  opencv: "--series-4", cuda_mt: "--series-5", cuda_features_only: "--series-6" };
const BACKEND_LABEL = { cuda: "CUDA", cpu1: "CPU 1 thread", cpu: "CPU", cpuN: "CPU N threads", opencv: "OpenCV",
  cuda_mt: "CUDA + MT host", cuda_features_only: "CUDA features only" };
const colourOf = (b) => css(BACKEND_VAR[b] || "--series-7");
const slot = (i) => css(`--series-${i + 1}`);

let SYS = null;
let RUNS = [];
let GROUPS = ["Pyramid", "FAST + NMS", "ORB", "Transfers + sort", "Stereo match", "Triangulate + refine",
  "Temporal match", "RANSAC"];
const renderers = {}; // re-run on resize / colour-scheme change

// ------------------------------------------------------------------ tooltip
const tip = $("tooltip");
function showTip(evt, html) {
  tip.innerHTML = html;
  tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(evt.clientX + 14, innerWidth - w - 8) + "px";
  tip.style.top = Math.min(evt.clientY + 14, innerHeight - h - 8) + "px";
}
const hideTip = () => (tip.style.display = "none");
const tipRow = (c, label, val) => `<div class="row"><i style="background:${c}"></i>${esc(label)} <b>${val}</b></div>`;

// ------------------------------------------------------------------ SVG helpers
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function niceTicks(min, max, n = 5) {
  const span = max - min || 1;
  const raw = span / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const e = raw / mag;
  const step = (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step) out.push(+v.toPrecision(12));
  return out;
}
function frame(container) {
  container.innerHTML = "";
  const W = container.clientWidth || 600, H = container.clientHeight || 300;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, container);
  return { svg, W, H };
}
function empty(container, msg) {
  container.innerHTML = `<div class="empty">${esc(msg)}</div>`;
}
function legend(elm, items) {
  elm.innerHTML = items.map((it) => `<span><i class="${it.dash ? "dash" : ""}" style="background:${it.color}"></i>${esc(it.name)}</span>`).join("");
}

// Line chart. series: [{name, color, pts: [[x, y], ...], dash, endDot}]
// opts: {equal, logY, xLabel, yLabel, hover: "x" | "point", xFmt, yFmt}
function lineChart(container, series, opts = {}) {
  series = series.filter((s) => s.pts && s.pts.length);
  if (!series.length) return empty(container, opts.emptyMsg || "No data yet.");
  const { svg, W, H } = frame(container);
  const m = { l: 56, r: 16, t: 12, b: 40 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const ty = (y) => (opts.logY ? Math.log10(Math.max(y, 1e-3)) : y);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const s of series) for (const [x, y] of s.pts) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, ty(y)); y1 = Math.max(y1, ty(y));
  }
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  if (y0 === y1) { y0 -= 1; y1 += 1; }
  if (!opts.logY && opts.zeroY) y0 = Math.min(0, y0);
  const padX = (x1 - x0) * 0.04, padY = (y1 - y0) * 0.06;
  x0 -= padX; x1 += padX; y0 -= padY; y1 += padY;
  if (opts.equal) { // same metres per pixel on both axes
    const sx = (x1 - x0) / pw, sy = (y1 - y0) / ph, s = Math.max(sx, sy);
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    x0 = cx - (s * pw) / 2; x1 = cx + (s * pw) / 2; y0 = cy - (s * ph) / 2; y1 = cy + (s * ph) / 2;
  }
  const X = (x) => m.l + ((x - x0) / (x1 - x0)) * pw;
  const Y = (y) => m.t + ph - ((ty(y) - y0) / (y1 - y0)) * ph;
  const xF = opts.xFmt || ((v) => +v.toFixed(1));
  const yF = opts.yFmt || ((v) => +v.toFixed(2));

  const g = el("g", {}, svg);
  for (const t of niceTicks(x0, x1, Math.max(3, Math.floor(pw / 90)))) {
    el("line", { x1: X(t), x2: X(t), y1: m.t, y2: m.t + ph, class: "gridline" }, g);
    el("text", { x: X(t), y: m.t + ph + 16, "text-anchor": "middle" }, g).textContent = xF(t);
  }
  if (opts.logY) {
    for (let e = Math.floor(y0); e <= Math.ceil(y1); e++) {
      for (const k of [1, 2, 5]) {
        const v = Math.log10(k) + e;
        if (v < y0 || v > y1) continue;
        const yy = m.t + ph - ((v - y0) / (y1 - y0)) * ph;
        el("line", { x1: m.l, x2: m.l + pw, y1: yy, y2: yy, class: "gridline" }, g);
        el("text", { x: m.l - 6, y: yy + 4, "text-anchor": "end" }, g).textContent = +(k * 10 ** e).toPrecision(3);
      }
    }
  } else {
    for (const t of niceTicks(y0, y1, Math.max(3, Math.floor(ph / 50)))) {
      el("line", { x1: m.l, x2: m.l + pw, y1: Y(t), y2: Y(t), class: "gridline" }, g);
      el("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, g).textContent = yF(t);
    }
  }
  el("line", { x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph, class: "axis" }, g);
  if (opts.xLabel) el("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle" }, g).textContent = opts.xLabel;
  if (opts.yLabel) el("text", { x: 14, y: m.t + ph / 2, transform: `rotate(-90 14 ${m.t + ph / 2})`, "text-anchor": "middle" }, g).textContent = opts.yLabel;

  const surface = css("--surface-1");
  for (const s of series) {
    const d = s.pts.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join("");
    el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round",
      "stroke-linecap": "round", "stroke-dasharray": s.dash ? "6 4" : "none" }, svg);
    if (s.endDot) {
      const p = s.pts[s.pts.length - 1];
      el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 5, fill: s.color, stroke: surface, "stroke-width": 2 }, svg);
    }
  }

  // hover layer
  const hover = el("g", { "pointer-events": "none" }, svg);
  const hit = el("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" }, svg);
  hit.addEventListener("mouseleave", () => { hover.innerHTML = ""; hideTip(); });
  hit.addEventListener("mousemove", (evt) => {
    const r = svg.getBoundingClientRect();
    const mx = ((evt.clientX - r.left) / r.width) * W, my = ((evt.clientY - r.top) / r.height) * H;
    hover.innerHTML = "";
    let rows = "";
    if (opts.hover === "point") {
      let best = null;
      for (const s of series) s.pts.forEach((p, i) => {
        const dd = (X(p[0]) - mx) ** 2 + (Y(p[1]) - my) ** 2;
        if (!best || dd < best.dd) best = { s, p, i, dd };
      });
      if (!best || best.dd > 40 * 40) return hideTip();
      el("circle", { cx: X(best.p[0]), cy: Y(best.p[1]), r: 5, fill: best.s.color, stroke: surface, "stroke-width": 2 }, hover);
      rows = `<div><b>${esc(best.s.name)}</b></div>` + tipRow(best.s.color, `${opts.xLabel || "x"}`, xF(best.p[0])) +
        tipRow(best.s.color, `${opts.yLabel || "y"}`, yF(best.p[1])) +
        (opts.indexLabel ? `<div>${opts.indexLabel(best.i, best.s)}</div>` : "");
    } else {
      const xv = x0 + ((mx - m.l) / pw) * (x1 - x0);
      el("line", { x1: mx, x2: mx, y1: m.t, y2: m.t + ph, stroke: css("--axis"), "stroke-width": 1 }, hover);
      rows = `<div><b>${opts.xLabel || "x"} ${xF(xv)}</b></div>`;
      for (const s of series) {
        let lo = 0, hi = s.pts.length - 1;
        while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (s.pts[mid][0] < xv) lo = mid; else hi = mid; }
        const p = Math.abs(s.pts[lo][0] - xv) < Math.abs(s.pts[hi][0] - xv) ? s.pts[lo] : s.pts[hi];
        el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: s.color, stroke: surface, "stroke-width": 2 }, hover);
        rows += tipRow(s.color, s.name, yF(p[1]) + (opts.unit || ""));
      }
    }
    showTip(evt, rows);
  });
}

// Horizontal grouped bars. cats: [name], series: [{name, color, values: []}]; extra: right-side text per cat
function hBars(container, cats, series, opts = {}) {
  if (!cats.length || !series.length) return empty(container, "No data yet.");
  const { svg, W, H } = frame(container);
  const m = { l: 140, r: 70, t: 6, b: 26 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const band = ph / cats.length, bh = Math.max(4, Math.min(14, (band - 8) / series.length - 2));
  const maxV = Math.max(1e-9, ...series.flatMap((s) => s.values.filter((v) => v != null)));
  const X = (v) => m.l + (v / maxV) * pw;
  for (const t of niceTicks(0, maxV, Math.max(3, Math.floor(pw / 90)))) {
    el("line", { x1: X(t), x2: X(t), y1: m.t, y2: m.t + ph, class: "gridline" }, svg);
    el("text", { x: X(t), y: m.t + ph + 16, "text-anchor": "middle" }, svg).textContent = t;
  }
  el("line", { x1: m.l, x2: m.l, y1: m.t, y2: m.t + ph, class: "axis" }, svg);
  cats.forEach((c, ci) => {
    const yc = m.t + ci * band + band / 2;
    el("text", { x: m.l - 8, y: yc + 4, "text-anchor": "end", class: "label-strong" }, svg).textContent = c;
    if (opts.extra && opts.extra[ci]) el("text", { x: W - 4, y: yc + 4, "text-anchor": "end", class: "label-strong" }, svg).textContent = opts.extra[ci];
    const top = yc - (series.length * (bh + 2)) / 2;
    series.forEach((s, si) => {
      const v = s.values[ci];
      if (v == null) return;
      const y = top + si * (bh + 2);
      const w = Math.max(1.5, X(v) - m.l);
      const r = el("path", { d: roundedRight(m.l, y, w, bh, Math.min(4, w / 2)), fill: s.color }, svg);
      const hitR = el("rect", { x: m.l, y: y - 1, width: Math.max(w, 24), height: bh + 2, fill: "transparent" }, svg);
      const html = `<div><b>${esc(c)}</b></div>` + series.map((t) => tipRow(t.color, t.name, t.values[ci] == null ? "–" : fmt(t.values[ci], 3) + " ms")).join("");
      for (const n of [r, hitR]) {
        n.addEventListener("mousemove", (e) => showTip(e, html));
        n.addEventListener("mouseleave", hideTip);
      }
    });
  });
  el("text", { x: m.l + pw / 2, y: H - 2, "text-anchor": "middle" }, svg).textContent = opts.xLabel || "ms per frame";
}
function roundedRight(x, y, w, h, r) {
  return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
}

// Vertical stacked bars: runs [{name, groups: {g: ms}}], one colour slot per stage group.
function stackedBars(container, runs) {
  if (!runs.length) return empty(container, "Select runs in the table above.");
  const { svg, W, H } = frame(container);
  const m = { l: 50, r: 12, t: 18, b: 40 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const totals = runs.map((r) => GROUPS.reduce((a, g) => a + (r.groups[g] || 0), 0));
  const maxV = Math.max(1e-9, ...totals);
  const Y = (v) => m.t + ph - (v / maxV) * ph;
  for (const t of niceTicks(0, maxV, 4)) {
    el("line", { x1: m.l, x2: m.l + pw, y1: Y(t), y2: Y(t), class: "gridline" }, svg);
    el("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, svg).textContent = t;
  }
  el("line", { x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph, class: "axis" }, svg);
  const band = pw / runs.length, bw = Math.min(70, band * 0.5);
  const surface = css("--surface-1");
  runs.forEach((r, i) => {
    const x = m.l + i * band + (band - bw) / 2;
    let acc = 0;
    GROUPS.forEach((g, gi) => {
      const v = r.groups[g] || 0;
      if (v <= 0) return;
      const y = Y(acc + v), h = Y(acc) - Y(acc + v);
      const rect = el("rect", { x, y, width: bw, height: Math.max(0.5, h), fill: slot(gi), stroke: surface, "stroke-width": h > 3 ? 2 : 0 }, svg);
      rect.addEventListener("mousemove", (e) => showTip(e, `<div><b>${esc(r.name)}</b></div>` + tipRow(slot(gi), g, fmt(v, 3) + " ms") + `<div>total ${fmt(totals[i], 2)} ms</div>`));
      rect.addEventListener("mouseleave", hideTip);
      acc += v;
    });
    el("text", { x: x + bw / 2, y: Y(totals[i]) - 5, "text-anchor": "middle", class: "label-strong" }, svg).textContent = fmt(totals[i], 1) + " ms";
    const lab = el("text", { x: x + bw / 2, y: m.t + ph + 16, "text-anchor": "middle" }, svg);
    lab.textContent = r.name.length > 26 ? r.name.slice(0, 25) + "…" : r.name;
  });
}

// ------------------------------------------------------------------ tabs, telemetry
function showTab(name) {
  const b = document.querySelector(`.tab[data-tab="${name}"]`);
  if (!b) return;
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  Object.values(renderers).forEach((f) => f());
}
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
if (location.hash) showTab(location.hash.slice(1)); // e.g. http://127.0.0.1:8765/#camera
let resizeT;
addEventListener("resize", () => { clearTimeout(resizeT); resizeT = setTimeout(() => Object.values(renderers).forEach((f) => f()), 150); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => Object.values(renderers).forEach((f) => f()));

async function telemetry() {
  try {
    const t = await api("/api/telemetry");
    $("tTemp").textContent = t["temperature.gpu"] ?? "–";
    $("tClock").textContent = t["clocks.sm"] ?? "–";
    $("tPower").textContent = t["power.draw"] ? (+t["power.draw"]).toFixed(1) : "–";
    $("tUtil").textContent = t["utilization.gpu"] ?? "–";
  } catch { /* server restarting */ }
}

// ------------------------------------------------------------------ overview
function pickPair() {
  // Newest CUDA run that has a CPU 1-thread run of the same sequence in the same folder.
  for (const c of RUNS.filter((r) => r.backend === "cuda")) {
    const same = RUNS.filter((r) => r.group === c.group && r.sequence === c.sequence);
    const cpu1 = same.find((r) => r.backend === "cpu1" || r.backend === "cpu");
    if (cpu1) return { cuda: c, cpu1, cpuN: same.find((r) => r.backend === "cpuN"), opencv: same.find((r) => r.backend === "opencv") };
  }
  const c = RUNS.find((r) => r.backend === "cuda");
  return c ? { cuda: c } : null;
}

async function renderOverview() {
  const pair = pickPair();
  if (!pair) {
    $("ovNote").textContent = "No results yet: run .\\run.ps1, or start a run in the Live run tab.";
    $("ovTiles").innerHTML = "";
    empty($("ovStages"), "No runs yet.");
    empty($("ovTraj"), "No runs yet.");
    return;
  }
  const { cuda, cpu1, cpuN, opencv } = pair;
  $("ovNote").innerHTML = `Showing <b>${esc(cuda.sequence)}</b>, ${cuda.frames} frames, from <code>results/${esc(cuda.group || cuda.id)}</code>.`;
  const tiles = [
    { label: "CUDA latency", value: fmt(cuda.ms, 2) + " ms", delta: "per frame, end to end" },
    { label: "CUDA throughput", value: fmt(cuda.fps, 0) + " FPS", delta: cpu1 ? `CPU 1 thread: ${fmt(cpu1.fps, 1)} FPS` : "" },
  ];
  if (cpu1) tiles.push({ label: "Speedup vs CPU 1 thread", value: fmt(cpu1.ms / cuda.ms, 1) + "×", delta: "same algorithm, own CPU code", good: true });
  if (cpuN) tiles.push({ label: "Speedup vs CPU N threads", value: fmt(cpuN.ms / cuda.ms, 1) + "×", delta: "OpenMP, all cores", good: true });
  if (cuda.t_err != null) {
    const same = cpu1 && cpu1.t_err != null && Math.abs(cpu1.t_err - cuda.t_err) < 1e-9;
    tiles.push({ label: "Translational error (CUDA)", value: fmt(cuda.t_err, 2) + " %",
      delta: cpu1 ? (same ? "✓ identical to CPU" : `CPU: ${fmt(cpu1.t_err, 2)} %`) : "", good: same });
  }
  if (cuda.ate != null) tiles.push({ label: "ATE RMSE (CUDA)", value: fmt(cuda.ate, 2) + " m", delta: `r_err ${fmt(cuda.r_err, 3)} °/100 m` });
  $("ovTiles").innerHTML = tiles.map((t) => `<div class="tile"><div class="label">${esc(t.label)}</div><div class="value">${esc(t.value)}</div><div class="delta ${t.good ? "good" : ""}">${esc(t.delta || "")}</div></div>`).join("");

  const runs = [["cpu1", cpu1], ["cpuN", cpuN], ["opencv", opencv], ["cuda", cuda]].filter(([, r]) => r);
  const series = runs.map(([b, r]) => ({ name: BACKEND_LABEL[b], color: colourOf(b), values: GROUPS.map((g) => (r.groups[g] > 0 ? r.groups[g] : null)) }));
  const cats = GROUPS.filter((g, i) => series.some((s) => s.values[i] != null));
  const idx = cats.map((c) => GROUPS.indexOf(c));
  const extra = cpu1 ? idx.map((i) => (cpu1.groups[GROUPS[i]] > 0 && cuda.groups[GROUPS[i]] > 0 ? fmt(cpu1.groups[GROUPS[i]] / cuda.groups[GROUPS[i]], 1) + "×" : "")) : null;
  legend($("ovStageLegend"), series.map((s) => ({ name: s.name, color: s.color })));
  $("ovStageHint").textContent = "Mean ms per frame per stage" + (extra ? "; right column = speedup of CUDA over CPU 1 thread." : ".");
  const draw = () => hBars($("ovStages"), cats, series.map((s) => ({ ...s, values: idx.map((i) => s.values[i]) })), { extra });
  draw();

  const det = await api("/api/run?id=" + encodeURIComponent(cuda.id));
  const tseries = [];
  if (det.gt.length) tseries.push({ name: "Ground truth", color: css("--gt"), pts: det.gt, dash: true });
  tseries.push({ name: "CUDA estimate", color: colourOf("cuda"), pts: det.est, endDot: true });
  legend($("ovTrajLegend"), tseries.map((s) => ({ name: s.name, color: s.color, dash: s.dash })));
  const drawT = () => lineChart($("ovTraj"), tseries, { equal: true, hover: "point", xLabel: "x [m]", yLabel: "z [m]" });
  drawT();
  renderers.overview = () => { draw(); drawT(); };
}

// ------------------------------------------------------------------ dataset selects
function fillDatasets(dsSel, seqSel, onChange) {
  const ds = SYS.datasets;
  const avail = ["synthetic", "kitti", "euroc"].filter((d) => ds[d] && ds[d].sequences.length);
  dsSel.innerHTML = avail.map((d) => `<option value="${d}">${d}</option>`).join("") || `<option value="">(no dataset found)</option>`;
  const fillSeq = () => {
    const d = dsSel.value;
    const seqs = d ? ds[d].sequences : [];
    seqSel.innerHTML = seqs.map((s) => (typeof s === "object"
      ? `<option value="${s.seq}" data-frames="${s.frames}">${String(s.seq).padStart(2, "0")} (${s.frames} frames${s.ground_truth ? ", GT" : ""})</option>`
      : `<option value="${s}">${d === "euroc" ? "MH sequence" : s}</option>`)).join("");
    onChange && onChange();
  };
  dsSel.onchange = fillSeq;
  seqSel.onchange = () => onChange && onChange();
  fillSeq();
}

// ------------------------------------------------------------------ live run
let live = null;
function liveColour(backend, threads) {
  return colourOf(backend === "cuda" ? "cuda" : backend === "opencv" ? "opencv" : threads > 1 ? "cpuN" : "cpu1");
}
function renderLive() {
  if (!live) return;
  const s = [];
  if (live.gt.length) s.push({ name: "Ground truth", color: css("--gt"), pts: live.gt, dash: true });
  s.push({ name: live.label, color: liveColour(live.backend, live.threads), pts: live.points, endDot: true });
  legend($("rLegend"), s.map((x) => ({ name: x.name, color: x.color, dash: x.dash })));
  lineChart($("rTraj"), s, { equal: true, hover: "point", xLabel: "x [m]", yLabel: "z [m]", emptyMsg: "Waiting for the first frames…",
    indexLabel: (i, ser) => (ser.name === "Ground truth" ? "" : `frame ${i + 1}`) });
  const msPts = live.ms.map((v, i) => [i + 1, v]);
  lineChart($("rMs"), [{ name: live.label, color: liveColour(live.backend, live.threads), pts: msPts }],
    { logY: true, hover: "x", xLabel: "frame", yLabel: "ms (log)", unit: " ms", xFmt: (v) => Math.round(v), emptyMsg: "Waiting…" });
}
renderers.live = renderLive;

$("runForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = { dataset: $("rDataset").value, seq: +$("rSeq").value, backend: $("rBackend").value,
    threads: +$("rThreads").value || 1, frames: +$("rFrames").value || 0 };
  $("rStart").disabled = true;
  $("rLog").textContent = "";
  try {
    const job = await post("/api/jobs", body);
    const gt = await api(`/api/gt?dataset=${body.dataset}&seq=${body.seq}&frames=${body.frames}`).catch(() => []);
    const label = (BACKEND_LABEL[body.backend === "cpu" ? (body.threads > 1 ? "cpuN" : "cpu1") : body.backend]) + (body.backend === "cpu" ? ` (${body.threads} thr)` : "");
    live = { id: job.id, gt, points: [], ms: [], since: 0, backend: body.backend, threads: body.threads, label, t0: Date.now() };
    pollLive();
  } catch (err) {
    $("rStatus").textContent = "Error: " + err.message;
    $("rStart").disabled = false;
  }
});

async function pollLive() {
  if (!live) return;
  let j;
  try { j = await api(`/api/jobs/${live.id}?since=${live.since}`); } catch (err) { $("rStatus").textContent = err.message; return; }
  live.points.push(...j.points);
  live.ms.push(...j.ms);
  live.since = j.next;
  const pct = j.total ? (100 * j.done) / j.total : 0;
  $("rBar").style.width = pct.toFixed(1) + "%";
  $("rStatus").textContent = `${j.state} · frame ${j.done}/${j.total || "?"} · ${j.elapsed}s` + (j.error ? ` · ${j.error}` : "");
  $("rLog").textContent = j.log.join("\n");
  const recent = live.ms.slice(-30).sort((a, b) => a - b);
  const med = recent.length ? recent[recent.length >> 1] : null;
  const tiles = [["Frame", `${j.done}/${j.total || "?"}`], ["ms/frame (recent median)", fmt(med, 2)], ["FPS", med ? fmt(1000 / med, 0) : "–"], ["Elapsed", j.elapsed + " s"]];
  if (j.state === "done" && j.run) {
    try {
      const d = await api("/api/run?id=" + encodeURIComponent(j.run));
      tiles.splice(1, 3, ["ms/frame", fmt(d.ms, 2)], ["t_err", fmt(d.t_err, 2) + " %"], ["ATE", fmt(d.ate, 2) + " m"]);
    } catch { /* metrics may be missing (no ground truth) */ }
  }
  $("rTiles").innerHTML = tiles.map(([l, v]) => `<div class="tile"><div class="label">${esc(l)}</div><div class="value">${esc(v)}</div></div>`).join("");
  renderLive();
  if (j.state === "done" || j.state === "failed") {
    $("rStart").disabled = false;
    if (j.state === "done") { await loadRuns(); renderOverview(); }
    return;
  }
  setTimeout(pollLive, 400);
}

// ------------------------------------------------------------------ live camera (live_demo.exe)
let cam = null; // {id, points, ms, since, backend}
const CAM_BACKEND = { cuda: "cuda", cpu: "cpuN", cpu1: "cpu1" };
const camSource = () => (document.querySelector('input[name="cSource"]:checked') || {}).value || "laptop";
async function scanCameras() {
  $("cLaptopName").textContent = $("cPhoneName").textContent = "checking…";
  let cams = [];
  try { cams = await api("/api/cameras"); } catch { /* live_demo not built */ }
  const laptop = cams.find((c) => c.kind === "laptop");
  const phone = cams.find((c) => c.kind === "phone");
  $("cLaptopName").textContent = laptop ? laptop.name : "not found";
  $("cPhoneName").textContent = phone ? phone.name : "not connected";
  document.querySelector('input[name="cSource"][value="laptop"]').disabled = !laptop;
  document.querySelector('input[name="cSource"][value="phone"]').disabled = !phone;
  $("cPhoneHelp").hidden = !!phone;
  if (!phone && camSource() === "phone") document.querySelector('input[name="cSource"][value="laptop"]').checked = true;
  if (!laptop && phone) document.querySelector('input[name="cSource"][value="phone"]').checked = true;
}
$("cRescan").addEventListener("click", scanCameras);

function renderCam() {
  if (!cam) return;
  const c = colourOf(CAM_BACKEND[cam.backend] || "cuda");
  const loopColor = css("--series-4"); // not used by any camera backend colour
  const loopSeries = (cam.loops || []).filter(([a, b]) => cam.points[a] && cam.points[b])
    .map(([a, b]) => ({ name: "Loop closure", color: loopColor, pts: [cam.points[a], cam.points[b]] }));
  const leg = [{ name: "Camera path, built live (arbitrary units, no GPS); dot = now", color: c }];
  if (loopSeries.length) leg.push({ name: `Loop closed (${loopSeries.length}×): back at a place seen before, drift removed`, color: loopColor });
  legend($("cLegend"), leg);
  lineChart($("cTraj"), [{ name: "Camera path", color: c, pts: cam.points, endDot: true }, ...loopSeries], {
    equal: true, hover: "point", xLabel: "x (units)", yLabel: "z (units, forward)",
    emptyMsg: "Waiting for the camera to move…", indexLabel: (i) => `keyframe ${i}` });
  const ms = cam.ms.slice(-600).map((v, i) => [i, v]);
  lineChart($("cMs"), [{ name: "ms / frame", color: c, pts: ms }],
    { logY: true, hover: "x", xLabel: "recent frames", yLabel: "ms (log)", unit: " ms", xFmt: (v) => Math.round(v), emptyMsg: "Waiting…" });
}
renderers.camera = renderCam;

$("camForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = { source: camSource(), backend: $("cBackend").value, fov: +$("cFov").value || 70,
    window: $("cWindow").checked };
  $("cStart").disabled = true;
  $("cStatus").textContent = "Starting the camera…";
  $("cImg").removeAttribute("src");
  try {
    const job = await post("/api/live/start", body);
    cam = { id: job.id, points: [], ms: [], since: 0, backend: body.backend, preview: job.preview, pathVersion: 0, loops: [] };
    $("cStop").disabled = false;
    document.querySelectorAll('input[name="cSource"]').forEach((r) => (r.disabled = true));
    pollCam();
  } catch (err) {
    $("cStatus").textContent = "Error: " + err.message;
    $("cStart").disabled = false;
  }
});
$("cStop").addEventListener("click", async () => {
  if (!cam) return;
  $("cStop").disabled = true;
  try { await post("/api/live/stop", { id: cam.id }); } catch (err) { $("cStatus").textContent = err.message; }
});

async function pollCam() {
  if (!cam) return;
  let j;
  try { j = await api(`/api/jobs/${cam.id}?since=${cam.since}`); } catch (err) { $("cStatus").textContent = err.message; return; }
  if ((j.path_version || 0) !== cam.pathVersion) {
    // a loop closure (or reset) moved earlier points: fetch the whole path again
    cam.pathVersion = j.path_version || 0;
    try { j.points = (await api(`/api/jobs/${cam.id}?since=0`)).points; } catch { /* next poll */ }
    cam.points = [];
  }
  cam.points.push(...j.points);
  cam.loops = j.loops || [];
  cam.ms.push(...j.ms);
  cam.since = j.next;
  const running = j.state === "running" || j.state === "starting" || j.state === "stopping";
  if (j.done > 0 && running) $("cImg").src = `/api/file?path=${encodeURIComponent(j.preview)}&t=${Date.now()}`;
  const recent = cam.ms.slice(-30).sort((a, b) => a - b);
  const med = recent.length ? recent[recent.length >> 1] : null;
  $("cStatus").textContent = j.error ? `${j.state}: ${j.error}` + (j.log.length ? " · " + j.log[j.log.length - 1] : "")
    : j.state === "done" ? `Stopped. Path saved to results/${j.run}/ (traj_est.txt, path.csv, path.png).`
    : `${j.state} · ${j.status || "waiting for frames"}`;
  $("cTiles").innerHTML = [["Time", j.time_s != null ? fmt(j.time_s, 1) + " s" : "–"], ["Keyframes", j.keyframes ?? "–"],
    ["Features / inliers", j.features != null ? `${j.features} / ${j.inliers}` : "–"],
    ["ms / frame", fmt(med, 1) + (med ? ` (${fmt(1000 / med, 0)} FPS max)` : "")]]
    .map(([l, v]) => `<div class="tile"><div class="label">${esc(l)}</div><div class="value">${esc(v)}</div></div>`).join("");
  renderCam();
  if (!running) {
    $("cStart").disabled = false;
    $("cStop").disabled = true;
    scanCameras(); // re-enable the source choices
    if (j.state === "done") $("cImg").src = `/api/file?path=${encodeURIComponent(j.run + "/path.png")}&t=${Date.now()}`;
    return;
  }
  setTimeout(pollCam, 200);
}

// ------------------------------------------------------------------ runs & compare
let selected = [];
async function loadRuns() {
  RUNS = await api("/api/runs");
  renderRunsTable();
}
function renderRunsTable() {
  const cols = [["", ""], ["Run", ""], ["Folder", ""], ["Sequence", ""], ["Backend", ""], ["Frames", "num"], ["ms/frame", "num"],
    ["FPS", "num"], ["t_err %", "num"], ["r_err °/100m", "num"], ["ATE m", "num"], ["Fail", "num"]];
  $("runsTable").tHead.innerHTML = "<tr>" + cols.map(([c, k]) => `<th class="${k}">${c}</th>`).join("") + "</tr>";
  $("runsTable").tBodies[0].innerHTML = RUNS.map((r) => `<tr data-id="${esc(r.id)}" class="${selected.includes(r.id) ? "sel" : ""}">
    <td>${selected.includes(r.id) ? "☑" : "☐"}</td>
    <td><span class="swatch" style="background:${colourOf(r.backend)}"></span>${esc(r.name)}</td>
    <td>${esc(r.group)}</td><td>${esc(r.sequence)}</td><td>${esc(BACKEND_LABEL[r.backend] || r.backend)}</td>
    <td class="num">${r.frames ?? "–"}</td><td class="num">${fmt(r.ms)}</td><td class="num">${fmt(r.fps, 1)}</td>
    <td class="num">${fmt(r.t_err)}</td><td class="num">${fmt(r.r_err, 3)}</td><td class="num">${fmt(r.ate)}</td><td class="num">${r.failures ?? "–"}</td></tr>`).join("");
  $("runsTable").tBodies[0].querySelectorAll("tr").forEach((tr) => tr.addEventListener("click", () => {
    const id = tr.dataset.id;
    selected = selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id].slice(-3);
    renderRunsTable();
    renderCompare();
  }));
}
async function renderCompare() {
  const dets = await Promise.all(selected.map((id) => api("/api/run?id=" + encodeURIComponent(id))));
  const distinct = new Set(dets.map((d) => d.backend)).size === dets.length;
  const col = (d, i) => (distinct ? colourOf(d.backend) : slot(i)); // same backend twice -> selection slots
  const draw = () => {
    const ts = [];
    const withGt = dets.find((d) => d.gt.length);
    if (withGt) ts.push({ name: "Ground truth", color: css("--gt"), pts: withGt.gt, dash: true });
    dets.forEach((d, i) => ts.push({ name: d.name, color: col(d, i), pts: d.est }));
    legend($("cmpTrajLegend"), ts.map((s) => ({ name: s.name, color: s.color, dash: s.dash })));
    lineChart($("cmpTraj"), ts, { equal: true, hover: "point", xLabel: "x [m]", yLabel: "z [m]", emptyMsg: "Select runs in the table above." });
    legend($("cmpStageLegend"), GROUPS.map((g, i) => ({ name: g, color: slot(i) })));
    stackedBars($("cmpStages"), dets.map((d) => ({ name: d.name, groups: d.groups })));
    const ms = dets.map((d, i) => ({ name: d.name, color: col(d, i), pts: d.frame_ms.map((v, k) => [k, v]) }));
    legend($("cmpMsLegend"), ms.length > 1 ? ms.map((s) => ({ name: s.name, color: s.color })) : []);
    lineChart($("cmpMs"), ms, { logY: true, hover: "x", xLabel: "frame", yLabel: "ms (log)", unit: " ms", xFmt: (v) => Math.round(v), emptyMsg: "Select runs in the table above." });
  };
  draw();
  renderers.compare = draw;
}
$("runsRefresh").addEventListener("click", () => loadRuns().then(renderCompare));

// ------------------------------------------------------------------ feature viewer
function syncFrameSlider() {
  const opt = $("vSeq").selectedOptions[0];
  const n = opt && opt.dataset.frames ? +opt.dataset.frames : 300;
  $("vFrame").max = Math.max(1, n - 1);
  if (+$("vFrame").value > n - 1) $("vFrame").value = 1;
  $("vFrameVal").textContent = $("vFrame").value;
}
$("vFrame").addEventListener("input", () => ($("vFrameVal").textContent = $("vFrame").value));
$("vFrame").addEventListener("change", () => renderViz());
$("vizForm").addEventListener("submit", (e) => { e.preventDefault(); renderViz(); });
async function renderViz() {
  const body = { dataset: $("vDataset").value, seq: +$("vSeq").value, frame: +$("vFrame").value, backend: $("vBackend").value };
  $("vInfo").textContent = "Rendering…";
  try {
    const r = await post("/api/viz", body);
    const i = r.info;
    $("vInfo").textContent = `${i.backend}: ${i.features_left} / ${i.features_right} features · ${i.stereo_matches} stereo matches · ${i.temporal_matches} temporal matches · extraction ${fmt(i.extract_ms, 2)} ms for both images`;
    $("vImg").src = `/api/file?path=${encodeURIComponent(r.image)}&t=${r.t}`;
  } catch (err) {
    $("vInfo").textContent = "Error: " + err.message;
  }
}

// ------------------------------------------------------------------ boot
(async function boot() {
  SYS = await api("/api/system");
  if (SYS.stage_groups) GROUPS = SYS.stage_groups;
  $("gpuName").textContent = SYS.gpu ? `${SYS.gpu.name} · driver ${SYS.gpu.driver_version}` : "No NVIDIA GPU detected";
  $("gitSha").textContent = `git ${SYS.git} · ${SYS.preset}`;
  $("rThreads").max = SYS.cpu_threads || 64;
  if (!SYS.built.vo_run) $("rHint").textContent = "vo_run.exe is not built yet: run .\\run.ps1 first.";
  if (!SYS.built.live_demo) $("cStatus").textContent = "live_demo.exe is not built yet: run .\\scripts\\build.ps1 first.";
  scanCameras();
  fillDatasets($("rDataset"), $("rSeq"));
  fillDatasets($("vDataset"), $("vSeq"), syncFrameSlider);
  telemetry();
  setInterval(telemetry, 2000);
  await loadRuns();
  await renderOverview();
})().catch((err) => { $("ovNote").textContent = "Dashboard error: " + err.message; });
