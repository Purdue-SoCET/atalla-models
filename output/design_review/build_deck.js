// Software Benchmarking design review deck (Fall 2026).
// Run: ./rebuild.sh   -> SB_Design_Review_FA26.pptx
// Plain default-style slides. Everything is a native text box, table or shape (no chart objects, no images),
// so each piece stays separately editable after import into Google Slides.
const path = require("path");
const pptxgen = require("pptxgenjs");
const SKILL = process.env.PPTX_SKILL_DIR;
const { applyTheme } = require(path.join(SKILL, "scripts/apply_theme.js"));
const DATA = require("./deck_data.json");

const THEME = {
  name: "Simple Light",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "222222", lt1: "FFFFFF", dk2: "1F2937", lt2: "F3F3F3",
    accent1: "1F2937", accent2: "1F2937", accent3: "595959",
    accent4: "CDEFC9", accent5: "999999", accent6: "D9D9D9",
    hlink: "1155CC", folHlink: "1155CC",
  },
};
// Diagram fills, in the style of the figures in our spring report.
const HEX = { grid: "D9D9D9", border: "BFBFBF", muted: "595959", ink: "222222",
  lav: "D9D2F9", green: "CDEFC9", blue: "CFE2F9", orange: "F9D9B5", yellow: "FBE8A6", pink: "F8C9C9", grey: "E8E8E8",
  b1: "2F6DB5", b2: "D0661A", b3: "7A7A7A", b4: "6AA84F", b5: "8E63B0", b6: "BDBDBD", edge: "666666" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Software Benchmarking Design Review FA26";
pres.author = "Robert Zhang, Vihaan Chinthakindi";
const C = pres.SchemeColor;
const M = 0.5, W = 9.0, TOP = 1.25;

pres.defineSlideMaster({
  title: "TITLE", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.4, w: W, h: 1.6, fontSize: 36, bold: true, color: C.text2, align: "left", valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.2, w: W, h: 1.4, fontSize: 18, color: C.accent3, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 }, margin: [0.5, 0.5, 0.6, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.3, w: W, h: 0.75, fontSize: 28, bold: true, color: C.text2, align: "left", valign: "middle" }, text: "" } },
  ],
  slideNumber: { x: 9.0, y: 5.15, w: 0.5, h: 0.3, fontSize: 10, color: HEX.muted, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.9, w: W, h: 1.0, fontSize: 36, bold: true, color: C.text2, align: "left", valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.0, w: W, h: 1.0, fontSize: 18, color: C.accent3, align: "left", valign: "top" }, text: "" } },
  ],
});

let section = "";
function sec(title) { section = title; pres.addSection({ title }); }
function content(title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function bullets(s, items, o = {}) {
  const runs = items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: o.gap ?? 10 } }));
  s.addText(runs, { x: o.x ?? M, y: o.y ?? TOP, w: o.w ?? W, h: o.h ?? 3.4, fontSize: o.fontSize ?? 18, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: o.name ?? "Bullets" });
}
function text(s, t, x, y, w, h, o = {}) {
  s.addText(t, { x, y, w, h, fontSize: o.fontSize ?? 14, bold: !!o.bold, italic: !!o.italic, color: o.color ?? C.text1, align: o.align ?? "left", valign: o.valign ?? "top", margin: 0, isTextBox: true, objectName: o.name ?? "Text" });
}
// Plain sub-heading with a short paragraph under it (no filled card).
function card(s, x, y, w, h, head, body, o = {}) {
  s.addText(head, { x, y, w, h: 0.4, fontSize: 18, bold: true, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: `Heading ${head}` });
  s.addText(body, { x, y: y + 0.45, w, h: h - 0.45, fontSize: o.bodySize ?? 15, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `Body ${head}` });
}
function note(s, t, y = 4.8) {
  s.addText(t, { x: M, y, w: 8.4, h: 0.4, fontSize: 10, color: HEX.muted, margin: 0, valign: "top", isTextBox: true, objectName: "Conditions" });
}
function table(s, header, rows, o = {}) {
  const fs = o.fontSize ?? 12;
  const hdr = header.map((t) => ({ text: t, options: { bold: true, color: C.text1, fill: { color: "EFEFEF" }, fontSize: fs, align: "left", valign: "middle" } }));
  const body = rows.map((r) => r.map((t) => (typeof t === "object" ? t : { text: String(t), options: {} })).map((c) => ({ text: c.text, options: { fontSize: fs, color: C.text1, valign: "middle", ...c.options } })));
  s.addTable([hdr, ...body], { x: o.x ?? M, y: o.y ?? TOP, w: o.w ?? W, colW: o.colW, rowH: o.rowH ?? 0.36, border: { type: "solid", pt: 0.75, color: HEX.border }, margin: [0.04, 0.08, 0.04, 0.08], objectName: o.name ?? "Table" });
}
function box(s, x, y, w, h, t, o = {}) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.04, fill: { color: o.fill ?? HEX.blue }, line: { color: HEX.edge, width: 0.75 }, objectName: `Box ${t}` });
  s.addText(t, { x, y, w, h, fontSize: o.fontSize ?? 12, bold: !!o.bold, color: HEX.ink, align: "center", valign: "middle", margin: 0.04, isTextBox: true, objectName: `Box label ${t}` });
}
function arrow(s, x, y, w) {
  s.addShape(pres.ShapeType.line, { x, y, w, h: 0, line: { color: HEX.edge, width: 1.25, endArrowType: "triangle" }, objectName: "Arrow" });
}
function varrow(s, x, y, h) {
  s.addShape(pres.ShapeType.line, { x, y, w: 0, h, line: { color: HEX.edge, width: 1, endArrowType: "triangle" }, objectName: "Arrow down" });
}
function stat(s, x, y, w, value, label) {
  s.addText(value, { x, y, w, h: 0.5, fontSize: 24, bold: true, color: C.text2, margin: 0, valign: "bottom", isTextBox: true, objectName: `Figure ${label}` });
  s.addText(label, { x, y: y + 0.55, w, h: 0.7, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `Figure label ${label}` });
}
function legend(s, x, y, items, o = {}) {
  let xx = x;
  items.forEach(([name, color]) => {
    s.addShape(pres.ShapeType.rect, { x: xx, y: y + 0.05, w: 0.15, h: 0.15, fill: { color }, line: { color: HEX.edge, width: 0.5 }, objectName: `Legend swatch ${name}` });
    const tw = o.itemW ?? (0.3 + name.length * 0.075);
    s.addText(name, { x: xx + 0.2, y, w: tw, h: 0.25, fontSize: o.fontSize ?? 10, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: `Legend ${name}` });
    xx += 0.2 + tw;
  });
}
// Stacked horizontal bars built from rectangles.
function hbarStack(s, o) {
  const { x, y, w, rowH, labels, series, colors, labelW } = o;
  const barW = w - labelW;
  labels.forEach((lab, r) => {
    const yy = y + r * rowH;
    s.addText(lab, { x, y: yy, w: labelW - 0.1, h: rowH * 0.7, fontSize: 11, color: C.text1, align: "right", valign: "middle", margin: 0, isTextBox: true, objectName: `Row ${lab}` });
    let xx = x + labelW;
    const total = series.reduce((a, se) => a + se.values[r], 0);
    series.forEach((se, k) => {
      const ww = (se.values[r] / total) * barW;
      s.addShape(pres.ShapeType.rect, { x: xx, y: yy, w: ww, h: rowH * 0.7, fill: { color: colors[k] }, line: { color: "FFFFFF", width: 0.5 }, objectName: `${lab} ${se.name}` });
      xx += ww;
    });
  });
}
// Grouped vertical bars built from rectangles.
function vbarGroup(s, o) {
  const { x, y, w, h, cats, series, colors, max, step, unit } = o;
  const axW = 0.45, plotX = x + axW, plotW = w - axW, plotH = h - 0.5;
  for (let v = 0; v <= max; v += step) {
    const yy = y + plotH - (v / max) * plotH;
    s.addShape(pres.ShapeType.line, { x: plotX, y: yy, w: plotW, h: 0, line: { color: v === 0 ? HEX.edge : HEX.grid, width: v === 0 ? 1 : 0.5 }, objectName: `Grid ${v}` });
    s.addText(`${v}${unit}`, { x, y: yy - 0.1, w: axW - 0.06, h: 0.2, fontSize: 9, color: HEX.muted, align: "right", margin: 0, isTextBox: true, objectName: `Axis ${v}` });
  }
  const gw = plotW / cats.length, bw = (gw * 0.7) / series.length;
  cats.forEach((c, i) => {
    series.forEach((se, k) => {
      const v = se.values[i], bh = Math.max((v / max) * plotH, 0.015);
      const bx = plotX + i * gw + gw * 0.15 + k * bw;
      s.addShape(pres.ShapeType.rect, { x: bx, y: y + plotH - bh, w: bw - 0.02, h: bh, fill: { color: colors[k] }, line: { color: colors[k], width: 0 }, objectName: `Bar ${c[0]} ${c[1]} ${se.name}` });
      if (v >= o.labelMin) s.addText(`${Math.round(v)}${unit}`, { x: bx - 0.15, y: y + plotH - bh - 0.2, w: bw + 0.28, h: 0.2, fontSize: 9, color: C.text1, align: "center", margin: 0, isTextBox: true, objectName: `Value ${c[0]} ${c[1]} ${se.name}` });
    });
    s.addText([{ text: c[0], options: { bold: true, breakLine: true } }, { text: c[1] }], { x: plotX + i * gw, y: y + plotH + 0.05, w: gw, h: 0.4, fontSize: 9, color: C.text1, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: `Cat ${c[0]} ${c[1]}` });
  });
}
// Simple horizontal bars with a value label.
function hbars(s, o) {
  const { x, y, w, rowH, rows, max, labelW } = o;
  rows.forEach(([lab, v, color, vlabel], r) => {
    const yy = y + r * rowH, bw = Math.max((v / max) * (w - labelW - 1.0), 0.03);
    s.addText(lab, { x, y: yy, w: labelW - 0.1, h: rowH * 0.7, fontSize: 12, color: C.text1, align: "right", valign: "middle", margin: 0, isTextBox: true, objectName: `Row ${lab}` });
    s.addShape(pres.ShapeType.rect, { x: x + labelW, y: yy, w: bw, h: rowH * 0.7, fill: { color }, line: { color, width: 0 }, objectName: `Bar ${lab}` });
    s.addText(vlabel, { x: x + labelW + bw + 0.08, y: yy, w: 1.2, h: rowH * 0.7, fontSize: 12, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: `Value ${lab}` });
  });
}
// Corner tag saying which simulator a slide's numbers come from.
function tag(s, kind) {
  const f = kind === "functional" ? ["Functional simulator: counts", HEX.blue] : ["Cycle simulator: cycles", HEX.orange];
  s.addShape(pres.ShapeType.roundRect, { x: 7.0, y: 0.1, w: 2.5, h: 0.28, rectRadius: 0.05, fill: { color: f[1] }, line: { color: HEX.edge, width: 0.5 }, objectName: "Simulator tag" });
  s.addText(f[0], { x: 7.0, y: 0.1, w: 2.5, h: 0.28, fontSize: 10, bold: true, color: HEX.ink, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Simulator tag text" });
}
const P = DATA.pending || {};

// ================================================================ MAIN DECK
sec("Introduction");
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: section });
  s.addText("Benchmarking and Graph Compilation for PyTorch Models on Atalla", { placeholder: "title" });
  s.addText([
    { text: "Robert Zhang, Vihaan Chinthakindi", options: { breakLine: true } },
    { text: "AI Hardware, Software Benchmarking", options: { breakLine: true } },
    { text: "Design Review, December 1, 2026" },
  ], { placeholder: "body" });
  s.addNotes("Slot: Tuesday Dec 1, 5:14-5:34 PM, MRGN 129. 15-17 minutes plus questions. Robert: slides 1-12 and 16-18. Vihaan: slides 13-15.");
}
{
  const s = content("Introduction and Background", "Robert, 1 min. Terms, once: the systolic array is Atalla's 32x32 grid of multiply-accumulate cells; scratchpads are small on-chip memories that feed it; a tile is one 32x32 block of a matrix. Our proposal had three threads: a benchmarking harness, scheduling strategies, and a graph compiler redesigned around MLIR.");
  bullets(s, [
    "Atalla's 32x32 systolic array only computes on data already moved on chip",
    "Software decides what moves from DRAM to the scratchpads, and when",
    "Design question: what do those decisions cost on whole models, and how do we reduce it?",
    "Our work: a benchmarking harness, scheduling strategies, and a graph compiler rebuilt on MLIR",
  ], { h: 2.3, fontSize: 18 });
  const y = 3.85, h = 0.6;
  box(s, 1.2, y, 2.0, h, "DRAM: whole model", { fill: HEX.lav });
  arrow(s, 3.25, y + h / 2, 0.7);
  box(s, 4.0, y, 2.3, h, "Scratchpads: a few tiles", { fill: HEX.blue });
  arrow(s, 6.35, y + h / 2, 0.7);
  box(s, 7.1, y, 1.9, h, "Systolic array", { fill: HEX.green });
  text(s, "software schedules every move", 3.0, y + h + 0.05, 4.4, 0.25, { fontSize: 11, italic: true, color: HEX.muted, align: "center", name: "Move caption" });
}
{
  const s = content("System Overview", "Robert, 1 min. Green boxes are ours. Two ways to build a model: our graph compiler emits one small program per layer (best for per-layer counts and schedule experiments); the shared ELF path (atalla-inference plus atalla-kernels) links one program per model and is what runs on RTL. Three places to run: the functional simulator counts instructions and bytes; atalla-sim is cycle-accurate; RTL is the ground truth and is run by the integration team, not by us.");
  const y = 1.35, h = 0.7, w = 1.5, gap = 0.35;
  box(s, M, y + 0.5, w, h, "PyTorch model", { fill: HEX.lav });
  arrow(s, M + w + 0.04, y + 0.5 + h / 2, gap - 0.08);
  const x2 = M + w + gap;
  box(s, x2, y, 2.1, h, "Graph compiler: one program per layer", { fill: HEX.green, fontSize: 11 });
  box(s, x2, y + 1.0, 2.1, h, "ELF path: one program per model", { fill: HEX.blue, fontSize: 11 });
  const x3 = x2 + 2.1 + gap;
  arrow(s, x2 + 2.14, y + 0.5 + h / 2, gap - 0.08);
  box(s, x3, y + 0.5, 1.25, h, "AtallaCC compiler", { fill: HEX.yellow, fontSize: 11 });
  const x4 = x3 + 1.25 + gap;
  arrow(s, x3 + 1.29, y + 0.5 + h / 2, gap - 0.08);
  [["Functional simulator", "counts"], ["atalla-sim", "cycles"], ["RTL", "ground truth"]].forEach(([n, what], i) => {
    const yy = y - 0.1 + i * 0.66;
    box(s, x4, yy, 1.5, 0.54, n, { fill: HEX.pink, fontSize: 11 });
    text(s, what, x4 + 1.56, yy, 9.5 - (x4 + 1.56), 0.54, { fontSize: 11, color: HEX.muted, valign: "middle", name: `Target ${n}` });
  });
  box(s, M, 3.45, W, 0.45, "Benchmark harness: one command, per-layer check against PyTorch, metrics from every target", { fill: HEX.green, fontSize: 12 });
  box(s, x2 - 0.2, 4.05, 2.5, 0.4, "MLIR graph compiler (in progress)", { fill: HEX.green, fontSize: 11 });
  legend(s, M, 4.75, [["built by our team", HEX.green], ["shared with other teams", HEX.blue]]);
}
{
  const s = content("What a Model Looks Like to Atalla", "Robert, 1 min. Each box is one operation in the PyTorch graph; the compiler maps each to a kernel. Convolutions and linear layers become matrix multiplies (GEMM) on the systolic array; layer norm, softmax and adds use the vector core. Green runs on the Atalla simulator, orange falls back to host NumPy (GELU by default), grey is layout only. AlexNetSmall: 21 operations on Atalla, 0 host. GPT-2 block: 21 on Atalla, 1 host.");
  const col = (x, title, nodes) => {
    text(s, title, x, 1.1, 2.6, 0.28, { fontSize: 13, bold: true, color: C.text2, align: "center", name: `Graph ${title}` });
    const bh = 0.235, pitch = 0.275;
    nodes.forEach(([n, f], i) => {
      const y = 1.42 + i * pitch;
      s.addShape(pres.ShapeType.roundRect, { x, y, w: 2.6, h: bh, rectRadius: 0.03, fill: { color: f }, line: { color: HEX.edge, width: 0.5 }, objectName: `${title} ${i} ${n}` });
      text(s, n, x, y, 2.6, bh, { fontSize: 9, align: "center", valign: "middle", color: HEX.ink, name: `${title} ${i} ${n} label` });
      if (i < nodes.length - 1) varrow(s, x + 1.3, y + bh, pitch - bh);
    });
  };
  const G = HEX.green, O = HEX.orange, L = HEX.lav, Y = HEX.grey;
  col(M, "AlexNetSmall", [["Input image", L], ["Conv + ReLU", G], ["MaxPool", G], ["Conv + ReLU", G], ["MaxPool", G], ["Conv + ReLU (x3)", G], ["MaxPool", G], ["Flatten", Y], ["Linear (GEMM) + ReLU", G], ["Linear (GEMM) + ReLU", G], ["Linear (GEMM)", G], ["Output", L]]);
  col(M + 2.95, "GPT-2 block", [["Input tokens", L], ["LayerNorm", G], ["Q, K, V projections (GEMM)", G], ["Attention scores Q K^T (GEMM)", G], ["Softmax", G], ["Weighted sum P V (GEMM)", G], ["Projection (GEMM) + Add", G], ["LayerNorm", G], ["Linear (GEMM)", G], ["GELU", O], ["Linear (GEMM) + Add", G], ["Output", L]]);
  bullets(s, [
    "Each operation maps to a kernel",
    "Convolutions and linear layers become matrix multiplies (GEMM)",
    "Models: AlexNetSmall, ViT Micro, GPT-2 blocks",
  ], { x: 6.55, w: 2.95, h: 2.6, fontSize: 15 });
  legend(s, 6.55, 4.1, [["on Atalla", G], ["host fallback", O]], { fontSize: 10 });
}

sec("Benchmark harness");
{
  const s = content("Two Simulators, Two Kinds of Result", "Robert, 1 min. Every result slide from here carries a corner tag: blue means functional simulator (counts), orange means cycle simulator (cycles). The functional simulator executes instructions with no notion of time, so it is fast and we use it to check every layer and count work. The cycle simulator (atalla-sim, from the simulator team) models the pipeline, caches and memory latency, so it is slow and we use it for anything about speed. Our proposal planned only the first; we added the second this semester.");
  const b = (t) => ({ text: t, options: { bold: true } });
  table(s, ["", "Functional simulator", "Cycle simulator (atalla-sim)"], [
    [b("Models"), "What each instruction does; no timing", "Pipeline, caches, memory latency"],
    [b("Gives"), "Correctness, instruction counts, bytes moved", "Cycles, stalls, how busy each unit is"],
    [b("Speed"), "A whole model in seconds to minutes", "Minutes to hours per model"],
    [b("We use it for"), "Checking every layer of 7 models against PyTorch", "Comparing schedules; whole-model cycles"],
    [b("Checked against"), "PyTorch", "RTL: about 30% more cycles on the same program"],
  ], { colW: [1.7, 3.6, 3.7], rowH: 0.5, fontSize: 13 });
  legend(s, M, 4.45, [["functional simulator results", HEX.blue], ["cycle simulator results", HEX.orange]], { itemW: 2.4, fontSize: 11 });
}
{
  const s = content("Harness: Seven Models Match PyTorch", "Robert, 1 min. One command builds a model, runs it and compares every layer with PyTorch; the run fails if the final output misses strict thresholds (cosine at least 0.999, relative error at most 0.02) or any packet breaks the RTL packet rules. Seed, settings and code versions are saved with each result. Table: baseline sizes (AlexNetSmall at scale 0.01; transformer blocks at 32 tokens, width 32), seed 42. Host fallback: ViT attention and GELU, GPT-2 GELU. After two layout fixes this week, larger sizes also pass: AlexNetSmall at full scale and a GPT-2 block at GPT-2 Small width (768); appendix.");
  tag(s, "functional");
  bullets(s, [
    "One command runs a model end to end",
    "Every layer is checked against PyTorch",
    "A run fails if the output misses strict thresholds",
    "Settings and code versions saved with each result",
  ], { w: 3.7, fontSize: 15 });
  table(s, ["Model", "Layers on Atalla", "Host", "Output cosine"],
    DATA.models.map((m) => [m.label, m.emulated, m.numpy, m.cos]),
    { x: 4.5, w: 5.0, colW: [1.9, 1.2, 0.7, 1.2], rowH: 0.34, fontSize: 12 });
  note(s, "Seed 42, baseline sizes. Larger sizes also pass: AlexNetSmall at full scale, GPT-2 block at width 768 (appendix).", 4.6);
}
{
  const s = content("Where the Instructions Go", "Robert, 1 min. Each bar is 100% of the instructions the simulator executed for one model. The green sliver is the instruction that fires the systolic array. The array does most of the arithmetic (73 to 97% of floating-point operations are matrix multiply) with only 1 to 3% of the instructions; the rest move and prepare its data. That is why we look at scheduling next.");
  tag(s, "functional");
  const labels = DATA.models.map((m) => m.label);
  const defs = [["Scalar ALU", "scalar_alu", HEX.b1], ["Scalar memory", "memory_scalar", HEX.b2], ["Branch", "branch", HEX.b3], ["Vector", "vector", HEX.b5], ["Systolic array", "gemm", HEX.b4], ["Other", "other", HEX.b6]];
  hbarStack(s, { x: M, y: TOP, w: 5.8, rowH: 0.4, labelW: 1.45, labels, series: defs.map(([name, k]) => ({ name, values: DATA.models.map((m) => m.mix[k]) })), colors: defs.map((d) => d[2]) });
  legend(s, M + 0.3, TOP + 2.9, defs.slice(0, 3).map((d) => [d[0], d[2]]), { itemW: 1.3 });
  legend(s, M + 0.3, TOP + 3.15, defs.slice(3).map((d) => [d[0], d[2]]), { itemW: 1.3 });
  bullets(s, [
    "The systolic array is 1-3% of instructions",
    "It does 73-97% of the arithmetic",
    "So we optimise data movement, not the array",
  ], { x: 6.6, w: 2.9, h: 2.8, fontSize: 16 });
  note(s, "Share of executed instructions per model, functional simulator.");
}

sec("Scheduling");
{
  const s = content("Matrix Multiplies Are Cut into 32x32 Tiles", "Robert, 1 min. We write a matrix multiply as rows x outputs x inputs. A linear layer on one input is one row and many columns: 1 x 512 x 512 is 16 tiles wide, and each tile needs a different weight tile. A convolution is first unrolled so each output pixel is one row of its input patch; AlexNetSmall's first convolution becomes 1024 rows by 27 inputs, 32 tiles tall, and every tile uses the same small weight tile. That difference is why different schedules win.");
  text(s, "Linear layer: wide", M, 1.2, 4.2, 0.35, { fontSize: 16, bold: true, color: C.text2, name: "Linear head" });
  for (let i = 0; i < 16; i++) s.addShape(pres.ShapeType.rect, { x: M + i * 0.25, y: 1.7, w: 0.25, h: 0.25, fill: { color: i === 0 ? HEX.green : HEX.blue }, line: { color: HEX.edge, width: 0.5 }, objectName: `Linear tile ${i}` });
  bullets(s, ["1 row x 512 inputs = 16 tiles", "Each tile needs a different weight tile"], { x: M, y: 2.15, w: 4.2, h: 1.2, fontSize: 14, gap: 6 });
  const cx = 5.3;
  text(s, "Convolution: tall", cx, 1.2, 4.2, 0.35, { fontSize: 16, bold: true, color: C.text2, name: "Conv head" });
  for (let i = 0; i < 12; i++) s.addShape(pres.ShapeType.rect, { x: cx, y: 1.7 + i * 0.2, w: 0.25, h: 0.2, fill: { color: i === 0 ? HEX.green : HEX.blue }, line: { color: HEX.edge, width: 0.5 }, objectName: `Conv tile ${i}` });
  text(s, "...", cx, 4.08, 0.25, 0.2, { fontSize: 12, color: HEX.muted, align: "center", name: "Conv dots" });
  bullets(s, ["Unrolled into rows of patches", "1024 rows x 27 inputs = 32 tiles", "Every tile uses the same weight tile"], { x: cx + 0.5, y: 1.7, w: 3.7, h: 1.6, fontSize: 14, gap: 6 });
  note(s, "Green = one 32x32 tile, what the array computes at once. Convolution drawn shortened.", 4.75);
}
{
  const s = content("Three Ways to Schedule the Tiles", P.auto_note || "");
  const kinds = { W: ["wt", HEX.orange], A: ["in", HEX.blue], C: ["run", HEX.green], S: ["out", HEX.grey] };
  const bw = 0.56, bh = 0.38, x0 = 2.6;
  const blk = (x, y, k, name) => {
    s.addShape(pres.ShapeType.rect, { x, y, w: bw - 0.04, h: bh, fill: { color: kinds[k][1] }, line: { color: HEX.edge, width: 0.5 }, objectName: `${name} ${k}` });
    text(s, kinds[k][0], x, y, bw - 0.04, bh, { fontSize: 11, align: "center", valign: "middle", color: HEX.ink, name: `${name} ${k} label` });
  };
  [
    ["baseline", "Reload weights and input for every tile", [["W", "A", "C", "S", "W", "A", "C", "S"]], "Pays both loads every time"],
    ["double_buffer", "Load the next tile while this one runs", [["W", "A", "W", "A"], [null, null, "C", "S", "C", "S"]], "Best for wide shapes (linear layers)"],
    ["weight_stationary", "Load weights once, sweep the inputs", [["W", "A", "C", "S", "A", "C", "S"]], "Best for tall shapes (convolutions)"],
  ].forEach(([name, what, lanes, when], r) => {
    const y = 1.2 + r * 1.05;
    text(s, name, M, y, 2.0, 0.3, { fontSize: 14, bold: true, color: C.text2, name: `Sched ${name}` });
    text(s, what, M, y + 0.32, 2.0, 0.55, { fontSize: 12, name: `Sched what ${name}` });
    lanes.forEach((lane, li) => lane.forEach((k, i) => { if (k) blk(x0 + i * bw, y + (lanes.length === 1 ? 0.2 : li * (bh + 0.04)), k, `${name} ${li}-${i}`); }));
    text(s, when, 7.3, y + 0.1, 2.2, 0.7, { fontSize: 13, valign: "middle", name: `Sched when ${name}` });
  });
  s.addShape(pres.ShapeType.line, { x: x0, y: 4.35, w: 4.5, h: 0, line: { color: HEX.edge, width: 1, endArrowType: "triangle" }, objectName: "Time axis" });
  text(s, "time (two tiles shown, not to scale)", x0, 4.38, 4.5, 0.25, { fontSize: 10, color: HEX.muted, name: "Time label" });
  legend(s, M, 4.75, [["load weights", HEX.orange], ["load input", HEX.blue], ["array computes", HEX.green], ["store output", HEX.grey]]);
}
{
  const s = content("Result: Best Schedule Depends on Shape", "Robert, 1.5 min. Each pair of bars is one matrix-multiply program on the cycle simulator, output checked against NumPy; 7 of 46 measured shapes shown, labelled rows x outputs x inputs. Left three are wide or square (linear layers, attention); right four are tall (convolutions). The automatic selector we fitted to these measurements is within 1% of the best schedule on all 46 shapes; the rule it replaced was up to 32% slower on 18 of them. Estimated effect on a whole model: about 34% fewer matrix-multiply cycles for AlexNetSmall, about 3% for the GPT-2 block. atalla-sim a7f2209, unoptimised build.");
  tag(s, "cycle");
  const g = DATA.gemm_cycles;
  vbarGroup(s, { x: M, y: TOP, w: 5.9, h: 3.2, cats: g.cats, series: g.schedules.map((name, i) => ({ name, values: g.values.map((r) => r[i]) })), colors: [HEX.b1, HEX.b2], max: 40, step: 10, unit: "%", labelMin: 8 });
  legend(s, M + 0.5, TOP + 3.25, [["double_buffer", HEX.b1], ["weight_stationary", HEX.b2]], { itemW: 1.6 });
  bullets(s, [
    "Tall shapes (convolutions): up to 39% fewer cycles with weight_stationary",
    "Wide shapes (linear layers): up to 14% with double_buffer",
    "Design change: the compiler now picks the schedule per multiply from its shape, within 1% of the best on all 46",
  ], { x: 6.6, w: 2.9, h: 3.2, fontSize: 14 });
  note(s, "Cycles saved vs baseline on the cycle simulator; 7 of 46 measured shapes. Not yet validated on RTL.");
}

sec("Whole models");
{
  const s = content("Where the Cycles Go, Model by Model", "Robert, 1.5 min. New this week: all seven models run as one program each on the cycle simulator (we ported layer norm, softmax, GELU and run-time matmul kernels to the shared path to do it). Each bar is 100% of one model's cycles, split by the kind of operation. Convolution dominates only in AlexNetSmall, because it is the only convolutional model: 87% of its cycles are in convolution layers, and 68% of all its cycles go to unrolling input patches into rows on the scalar core before each multiply (im2col); the systolic array itself is busy 1.2% of the time. In the transformer models matrix multiply leads at 43 to 54% of cycles, then adds (19 to 26%, mostly the bias add after each linear layer), GELU where present (10 to 29%), layer norm (8 to 11%) and softmax (4 to 8%). The systolic array is busy 8 to 9.5% of cycles in those models and 1.2% in AlexNetSmall. Each cycle is charged to the kernel call in flight; ReLU, flatten and start-up are in Other. Calibration: on the same AlexNetSmall program the integration team's RTL run takes about 30% more cycles than the simulator; cause not yet known. atalla-sim 42245aa, 8 KB cold instruction cache, seed 42; transformer kernels are on our local branches.");
  tag(s, "cycle");
  const pm = DATA.per_model;
  if (pm) {
    hbarStack(s, { x: M, y: TOP, w: 5.9, rowH: 0.4, labelW: 1.45, labels: pm.models.map((m) => m.label), series: pm.kinds.map(([name, k]) => ({ name, values: pm.models.map((m) => m.shares[k] || 0) })), colors: pm.kinds.map((k) => k[2]) });
    legend(s, M + 0.2, TOP + 2.9, pm.kinds.slice(0, 4).map((k) => [k[0], k[2]]), { itemW: 1.15 });
    legend(s, M + 0.2, TOP + 3.15, pm.kinds.slice(4).map((k) => [k[0], k[2]]), { itemW: 1.15 });
    bullets(s, pm.bullets, { x: 6.6, w: 2.9, h: 3.2, fontSize: 14 });
    note(s, pm.note);
  } else {
    text(s, "Share of AlexNetSmall cycles", M, TOP - 0.05, 5.6, 0.3, { fontSize: 13, bold: true, color: C.text2, name: "Figure title" });
    hbars(s, { x: M, y: TOP + 0.4, w: 5.8, rowH: 0.55, labelW: 2.1, max: 100, rows: [["Convolution layers", 86.9, HEX.b1, "87%"], ["of which: unrolling patches", 67.6, HEX.b2, "68%"], ["Max-pool layers", 11.1, HEX.b3, "11%"], ["Systolic array busy", 1.2, HEX.b4, "1.2%"]] });
    bullets(s, ["All 7 models now run on the cycle simulator", "In AlexNetSmall, preparing the array's inputs costs far more than the array", "RTL takes about 30% more cycles than the simulator"], { x: 6.6, w: 2.9, h: 3.2, fontSize: 14 });
    note(s, "AlexNetSmall at scale 0.01 on the cycle simulator. RTL count from the integration team.");
  }
}
{
  const s = content("What the Findings Change in Our Design", "Robert, 1 min. This is the point of the measurements: each finding changed, or will change, what the compiler does. The selector is in the graph compiler now (auto picks weight_stationary when the rows span more than one tile, otherwise double_buffer) and is the first pass we want the MLIR compiler to host. Patch unrolling runs on the scalar core today; moving it to the vector core and memory engine, or scheduling it together with the multiply, is the biggest available win for convolutional models. Legal packets: per-layer programs used a packer whose output the RTL would reject in about 6% of rows; the compiler's packer is now the default and every run is audited.");
  table(s, ["Finding", "What it changes", "State"], [
    ["Only 1-3% of instructions fire the array", "We measure and optimise data movement per layer, not array time", "Done"],
    ["Best schedule depends on the shape", "Compiler picks the schedule for each matrix multiply from its shape", "Done"],
    ["Patch unrolling is 68% of AlexNetSmall cycles", "Move unrolling off the scalar core and schedule it with the multiply", "Spring"],
    ["RTL takes about 30% more cycles than the simulator", "Use simulator cycles for comparisons only; reproduce the RTL run", "Spring"],
    ["Old packets broke RTL packing rules", "Compiler's packer is now the default; every run is audited", "Done"],
  ], { colW: [3.3, 4.6, 1.1], rowH: 0.52, fontSize: 13 });
}

sec("MLIR graph compiler");
{
  const s = content("Why Rebuild the Graph Compiler", "VIHAAN, 1.5 min. Drafted for you from the repo; change anything that is not how you would say it. The current graph compiler works (it produced every result so far) but it is one PyTorch-specific pass: adding a schedule like the ones Robert just showed means editing kernel emitters by hand. MLIR gives a standard intermediate form (Linalg) that PyTorch, JAX and TensorFlow can all export, and a pass framework where a schedule is one more pass.");
  card(s, M, TOP, 4.2, 2.6, "Today: one-pass FX compiler", "", {});
  bullets(s, ["PyTorch only", "Lowering, memory layout and scheduling are tangled together", "Each new schedule is hand-edited into the kernel emitters"], { x: M, y: TOP + 0.5, w: 4.2, h: 2.4, fontSize: 15 });
  card(s, M + 4.7, TOP, 4.3, 2.6, "Goal: MLIR compiler", "", {});
  bullets(s, ["Any front end that exports Linalg", "Small, separate passes", "A new schedule or memory plan is one more pass"], { x: M + 4.7, y: TOP + 0.5, w: 4.3, h: 2.4, fontSize: 15 });
}
{
  const s = content("MLIR Compiler: Design", "VIHAAN, 2 min. Walk the pipeline left to right. Linalg in (we have test exports from PyTorch, JAX and TensorFlow). Normalize rewrites operations into the patterns the back end supports; bufferize turns values into memory buffers. Kernel selection maps each operation to a runtime kernel call. The memory planner gives every buffer a fixed address and reuses space once a result is dead. Output is a C schedule of kernel calls, compiled by AtallaCC like everything else. Design decision to stress: the compiler emits calls, not inline loops, so the same schedule can link against scalar kernels or the accelerator kernels.");
  const names = [["PyTorch / JAX / TF", HEX.lav], ["Linalg IR", HEX.blue], ["Normalize + bufferize", HEX.green], ["Select kernels", HEX.green], ["Plan memory", HEX.green], ["C schedule", HEX.yellow]];
  const w = 1.28, gap = 0.264, y = 1.3, h = 0.8;
  names.forEach(([n, f], i) => {
    const x = M + i * (w + gap);
    box(s, x, y, w, h, n, { fill: f, fontSize: 12 });
    if (i < names.length - 1) arrow(s, x + w + 0.03, y + h / 2, gap - 0.06);
  });
  bullets(s, [
    "One input form (Linalg), so three front ends share one compiler",
    "Static memory plan: every buffer gets a fixed address, reused once a result is dead",
    "Emits kernel calls, not loops: the same schedule links against scalar or accelerator kernels",
  ], { y: 2.5, h: 2.2, fontSize: 16 });
}
{
  const s = content("MLIR Compiler: Results and Status", "VIHAAN, 2 min. All rows are real compiler output (atalla-graph --emit=c) linked into one program and run on the cycle simulator, measured 2026-11-30: atalla-sim 42245aa, AtallaCC 4830deaa, atalla-kernels 760e389, one run each. Scalar kernels are the runtime's plain C loops; accelerator kernels means matmul calls the shared atalla-kernels (branch robert/accel-kernels on top of cleanup/atallac-backend). Outputs are bit-exact against the compiler's golden values for the two small MLPs and within tolerance of PyTorch for the 32-wide one. The compiler builds natively and in Docker and its 7 test suites pass. AlexNet: the schedule (46 kernel calls) validates on the host with 0 mismatches over 61 million elements, but has not run on a simulator. Known defect to fix first: the default runtime (scalar kernels plus the vector add) gives wrong results on atalla-sim (31 of 32 outputs on ReLU plus add) while passing on the functional simulator. TensorFlow-style exports that pass weights as inputs do not yet run on the accelerator path. 10 of 105 Linalg operations have a lowering route. Data still missing that would strengthen this slide: AlexNet on a simulator, compile time against the FX compiler, and memory-planner savings from buffer reuse.");
  tag(s, "cycle");
  table(s, ["Model", "Exported from", "Scalar kernels", "Accelerator kernels", "Fewer cycles"], [
    ["MLP, 4-8-3", "PyTorch (Linalg)", "250,997", "30,499", { text: "8.2x", options: { bold: true } }],
    ["MLP, 4-8-3", "JAX (StableHLO)", "252,245", "30,497", { text: "8.3x", options: { bold: true } }],
    ["ReLU + add, 32 wide", "StableHLO", "111,766", "5,103", { text: "21.9x", options: { bold: true } }],
    ["MLP, three 32x32 layers", "StableHLO", "5,101,821", "53,766", { text: "94.9x", options: { bold: true } }],
  ], { colW: [2.4, 1.9, 1.5, 1.9, 1.3], rowH: 0.38, fontSize: 13 });
  bullets(s, [
    "Compiler output runs end to end and matches the reference on both simulators",
    "AlexNet schedule checks out on the host; not yet on a simulator",
    "10 of 105 Linalg operations lowered so far",
  ], { y: 3.35, h: 1.35, fontSize: 15, gap: 6 });
  note(s, "Cycles on the cycle simulator, real compiler output, one run each.");
}

sec("Wrap-up");
{
  const s = content("Current Limitations", "Robert, 1 min. Be direct about these. Cycle counts: on the same AlexNetSmall program the integration team's RTL run takes about 30% more cycles than the simulator, and we have not reproduced the RTL run. Sizes: full-scale AlexNetSmall and a GPT-2 block at width 768 pass on the functional simulator; a cycle-simulator run at those sizes is estimated at hours to days. Schedules: the 39% and 14% are per matrix multiply; the whole-model effect is an estimate (about 34% of AlexNetSmall's matrix-multiply cycles). No energy or CPU/GPU comparison.");
  bullets(s, [
    "Cycle counts come from the simulator; RTL takes about 30% more cycles, cause unknown",
    "Large models are verified on the functional simulator only",
    "Schedule gains are measured per matrix multiply, not yet on whole models",
    "Small configurations: one attention head, 32x32 images, random weights",
    "MLIR compiler: small MLPs end to end; 10 of 105 operations lowered",
  ], { fontSize: 18 });
}
{
  const s = content("Future Work and Timeline", "Robert, 1 min. Spring plan is a proposal; confirm owners with Vihaan. Exit criteria: RTL gap explained to within 5%; AlexNetSmall whole-model cycles reduced by scheduling the patch unrolling; one whole model compiled by the MLIR path and run on atalla-sim. The first item depends on the RTL team for a Verilator setup or access to their CI logs. December: merge the wrap-up branch and upstream the transformer kernels.");
  const steps = [
    ["Sep-Oct", "Harness, baselines, schedules (Robert). MLIR backend (Vihaan).", "done"],
    ["Nov", "Cycle study, 7 models with cycles, RTL cross-check.", "now"],
    ["Jan-Feb", "Reproduce RTL cycles, explain the 30% gap (Robert).", "next"],
    ["Feb-Mar", "Schedule whole models: cut the patch-unrolling cost (Robert).", "next"],
    ["Mar-Apr", "Whole models through the MLIR compiler (Vihaan).", "next"],
  ];
  const w = 1.6, gap = 0.25, y = 1.6;
  s.addShape(pres.ShapeType.line, { x: M, y: y + 0.2, w: W, h: 0, line: { color: HEX.edge, width: 1.5 }, objectName: "Timeline" });
  steps.forEach(([when, what, st], i) => {
    const x = M + i * (w + gap);
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.02, y: y + 0.07, w: 0.26, h: 0.26, fill: { color: st === "next" ? "FFFFFF" : st === "now" ? HEX.b4 : HEX.b3 }, line: { color: HEX.edge, width: 1 }, objectName: `Marker ${when}` });
    if (st === "now") text(s, "We are here", x - 0.1, y - 0.35, 1.6, 0.3, { fontSize: 12, bold: true, name: "Here" });
    text(s, when, x, y + 0.5, w, 0.4, { fontSize: 16, bold: true, color: C.text2, name: `When ${when}` });
    text(s, what, x, y + 0.95, w, 1.5, { fontSize: 12, name: `What ${when}` });
  });
  note(s, "Filled = done. Open = proposed for spring.", 4.5);
}
{
  const s = content("Conclusion", "Robert, 45 s. Measured against our proposal: the harness and model set are done; scheduling is partly done (per multiply, with the selector in the compiler); the MLIR redesign runs its first models; and cycle-accurate simulation, which the proposal listed as future work, is done for all seven models. Status doc: 14 of 24 detailed requirements delivered, 5 partial, 5 not, with the final integration branch merged. Table version is in the appendix.");
  bullets(s, [
    "Harness: 7 models run end to end and match PyTorch, with one reproducible command",
    "Cycle-accurate results for all 7 models, a semester ahead of our proposal",
    "Scheduling: up to 39% fewer cycles per matrix multiply; the compiler now picks per shape",
    "Main finding: time goes to preparing data, not to the array",
    "MLIR compiler runs its first models end to end, 8x faster with accelerator kernels",
  ], { fontSize: 18 });
}
{
  const s = pres.addSlide({ masterName: "CLOSING", sectionTitle: section });
  s.addText("Questions?", { placeholder: "title" });
  s.addText("Robert Zhang, Vihaan Chinthakindi", { placeholder: "body" });
}

// ================================================================ APPENDIX
sec("Appendix");
{
  const s = content("Progress against our proposal (appendix)", "Robert, 1 min. Rows are the three threads of our proposal plus its model set and its stated future work; the proposal named cycle-accurate simulation as future integration and we reached it this semester. Status doc: 14 of 24 detailed requirements delivered, 5 partial, 5 not, with the final integration branch merged. Limits: cycle counts come from the simulator and RTL takes about 30% more cycles; large models pass on the functional simulator only; schedule gains are measured per matrix multiply, not yet on whole-model cycles; one attention head, 32x32 images, random weights; no energy or CPU/GPU comparison.");
  table(s, ["What we proposed", "Status", "Main limit"], [
    ["Benchmarking harness with fixed baselines", "Done", "Per-layer numbers are simulator counts"],
    ["Model set: AlexNet, ViT Micro, GPT-2 blocks", "Done: 7 models match PyTorch", "Large sizes on one simulator only"],
    ["Scheduling strategies vs the baseline", "Partial: up to 39% fewer cycles per multiply", "Not yet measured on whole models"],
    ["Graph compiler redesigned around MLIR", "Partial: MLP end to end", "10 of 105 operations"],
    ["Cycle-accurate simulation (listed as future work)", "Done early: 7 models", "RTL takes about 30% more cycles"],
  ], { colW: [3.6, 2.8, 2.6], rowH: 0.5, fontSize: 13 });
}
{
  const s = content("Harness: output of one run (appendix)", "Robert, 1 min. The right side is real output from one run of the GPT-2 block, trimmed. Strict thresholds: cosine at least 0.999, relative error at most 0.02 on the final output, and zero packets that break the RTL packet rules. Every result is stored with its seed, settings and git versions, so two runs can be compared fairly.");
  bullets(s, [
    "One command runs a model end to end",
    "Every layer is checked against PyTorch",
    "A run fails if the output misses strict accuracy thresholds",
    "Seed, settings and code versions are saved with each result",
  ], { w: 3.9, fontSize: 16 });
  const lines = [
    "$ run_benchmark.py --model gpt2_block",
    " [matmul_7] -> emulator  cos=0.999977",
    " [gelu]     -> NumPy     cos=0.999984",
    " [add_2]    -> emulator  cos=0.999996",
    " Nodes: 21 emulated, 1 numpy",
    " Packets: 6524 rows, 0 violate RTL rules",
    " cos=0.999996  rel_l2=0.002945",
    " PASS (strict, legal packets)",
  ];
  s.addShape(pres.ShapeType.rect, { x: 4.6, y: TOP, w: 4.9, h: 2.3, fill: { color: "F3F3F3" }, line: { color: HEX.border, width: 0.75 }, objectName: "Terminal" });
  s.addText(lines.map((t, i) => ({ text: t, options: { breakLine: i < lines.length - 1, bold: i === lines.length - 1 } })), { x: 4.7, y: TOP + 0.1, w: 4.7, h: 2.1, fontFace: "Courier New", fontSize: 10.5, color: HEX.ink, lineSpacingMultiple: 1.2, margin: 0, valign: "top", isTextBox: true, objectName: "Terminal text" });
  text(s, "Output of one run (trimmed)", 4.6, TOP + 2.35, 4.9, 0.25, { fontSize: 10, color: HEX.muted, name: "Terminal caption" });
}
{
  const s = content("Cross-check against RTL (appendix)", "RTL counts are from the integration team's README on FA26_integration_memory at 40b7fcd9 (Verilator); we did not reproduce them (no Verilator on our machine). Simulator: atalla-sim a7f2209 configured like that RTL (16 KB icache, per-row scratchpad order). The program files are byte-identical. Hypothesis for the gap: scalar pipeline timing, not memory; unconfirmed.");
  table(s, ["Same program file", "RTL (Verilator)", "atalla-sim", "RTL slower by"], [
    ["AlexNetSmall, random weights", "6,058,305", "4,651,265", { text: "30.3%", options: { bold: true } }],
    ["AlexNetSmall, trained (triangle)", "9,703,180", "7,370,962", { text: "31.6%", options: { bold: true } }],
  ], { colW: [3.3, 1.9, 1.9, 1.9], rowH: 0.5, fontSize: 13 });
  bullets(s, [
    "The gap is similar on both workloads (30.3%, 31.6%)",
    "RTL takes about 30% more cycles than the simulator on the same program",
    "Cause not yet identified; whether schedule rankings carry over to RTL is untested",
  ], { y: 3.0, h: 1.6, fontSize: 14 });
  note(s, "Cycles to run the same program. RTL counts from the integration team; simulator configured to match.");
}
if (P.how_measured) {
  const s = content("How we measured (appendix)", P.how_measured.notes || "");
  bullets(s, P.how_measured.bullets, { fontSize: 15 });
}
if (P.shape_map) {
  const s = content("Where each GEMM shape appears (appendix)", P.shape_map.notes || "");
  table(s, P.shape_map.header, P.shape_map.rows, { colW: P.shape_map.colW, rowH: 0.36, fontSize: 12 });
  if (P.shape_map.note) note(s, P.shape_map.note, 4.6);
}
{
  const s = content("Schedule results on whole models (appendix)", "Cosine is identical across schedules. Fewer packets is not a speedup claim: these are functional-simulator counts.");
  table(s, ["Model", "Dynamic packets, baseline", "With auto", "Packets", "Instructions"],
    DATA.whole_model.map((r) => [r.label, r.base, r.auto, { text: r.d_packets, options: { bold: true } }, r.d_bytes]),
    { colW: [2.2, 2.3, 1.5, 1.5, 1.5], rowH: 0.42, fontSize: 13 });
  s.addText("AlexNetSmall gains most because its convolutions reuse each weight tile many times.", { x: M, y: 3.55, w: W, h: 0.5, fontSize: 14, color: C.text1, margin: 0, isTextBox: true, objectName: "Takeaway" });
  note(s, DATA.whole_model_note || "Functional-simulator counts, not cycles. Seed 42, compiler a9f5d529, simulator d3bff9d, AlexNetSmall at scale 0.01.");
}
{
  const s = content("Cycles for all seven models (appendix)", "All built as one ELF per model through atalla-inference with atalla-kernels. The three attention models miss one intermediate layer, the raw attention scores, by 21 to 32 of 1,024 elements; the kernel is exact given the simulator's own inputs. Thresholds unchanged.");
  table(s, ["Model", "Cycles", "Layers in tolerance"], DATA.elf_cycles, { colW: [2.4, 1.6, 1.8], w: 5.8, rowH: 0.36, fontSize: 12 });
  stat(s, 6.7, 1.15, 2.8, "7 of 7", "final outputs match PyTorch");
  note(s, "atalla-sim 42245aa, 8 KB cold icache, fixed 6-cycle DRAM, -O2, seed 42. AlexNetSmall at scale 0.01. Transformer kernels are on local branches.", 4.55);
}
{
  const s = content("Where our work sits in the stack (appendix)", "atalla-inference imported graph-compiler files from atalla-models on 11/04; atalla-kernels (11/22) imported the linalg-kernels branch (Rafael Pinheiro and Aman) and our GEMM schedules. Full repo, team and branch map: docs/atalla_repo_map_2026-11-29.md.");
  const cw = 2.8, ch = 2.1, g = 0.3;
  card(s, M, TOP, cw, ch, "atalla-models (ours)", "FX graph compiler and harness. Per-layer counts and schedule experiments on the functional simulator.", { bodySize: 13 });
  card(s, M + cw + g, TOP, cw, ch, "ELF path (shared)", "atalla-inference + atalla-kernels. One ELF per model; runs on both simulators and RTL.", { bodySize: 13, headColor: C.text2 });
  card(s, M + 2 * (cw + g), TOP, cw, ch, "atalla-graph (MLIR)", "Rebuild of the graph compiler. Not yet used by another repo.", { bodySize: 13 });
  s.addText("Our harness now builds and benchmarks the ELF path too, so one tool reports both.", { x: M, y: 3.6, w: W, h: 0.4, fontSize: 14, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Alignment takeaway" });
}
{
  const s = content("What verification caught (appendix)", "Max-pool: the stride 2048 was emitted as a signed 12-bit immediate and executed as -2048. All fixes are on the integration branch.");
  table(s, ["Finding", "Effect", "State"], DATA.findings, { colW: [3.1, 3.3, 2.6], rowH: 0.62, fontSize: 12 });
  note(s, "Fixes are on the local integration branch, not yet merged to main.", 4.6);
}
if (P.packets) {
  const s = content("RTL-legal packets (appendix)", P.packets.notes || "");
  table(s, P.packets.header, P.packets.rows, { colW: P.packets.colW, rowH: 0.36, fontSize: 12 });
  if (P.packets.note) note(s, P.packets.note, 4.6);
}
if (P.size) {
  const s = content("How large the models can go (appendix)", P.size.notes || "");
  table(s, P.size.header, P.size.rows, { colW: P.size.colW, rowH: 0.4, fontSize: 12 });
  if (P.size.note) note(s, P.size.note, 4.6);
}
{
  const s = content("Teamwork (appendix)", "From git history since 8/25. Edit before presenting.");
  table(s, ["Person", "Work"], [
    ["Robert Zhang", "Benchmark harness, baselines, workbench UI, GEMM schedule study, GPT-2 blocks, transformer kernels on the ELF path, close-out fixes"],
    ["Vihaan Chinthakindi", "MLIR graph compiler (ITaP atalla-graph): Linalg lowering, kernel selection, memory planner"],
    ["Other teams", "Rafael Pinheiro: linalg kernels. Peter KG: backprop in the graph compiler. Seth Baird: atalla-inference"],
  ], { colW: [2.3, 6.7], rowH: 0.7, fontSize: 13 });
}
{
  const s = content("Verified compatible set (appendix)", "Checked on 2026-11-29 by building and running basic and alexnet_small. RTL itself was not simulated; the AlexNetSmall ELF checked into the RTL branch is byte-identical to a fresh atalla-inference build.");
  table(s, ["Repository", "Branch", "Commit"], [
    ["atalla-inference", "main", "0707ac4"],
    ["atalla-kernels", "main", "760e389"],
    ["aihw-ppci-compiler", "atalla-arch", "4830deaa"],
    ["atalla-functional-sim", "main", "d3bff9d"],
    ["atalla-sim", "master", "42245aa"],
    ["atalla (RTL)", "FA26_integration_memory", "40b7fcd9"],
  ], { colW: [3.4, 3.4, 2.2], rowH: 0.38, fontSize: 13 });
  note(s, "Full repository, team and branch map: docs/atalla_repo_map_2026-11-29.md", 4.45);
}

(async () => {
  const out = path.join(__dirname, "SB_Design_Review_FA26.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
