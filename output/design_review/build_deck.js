// Software Benchmarking design review deck (Fall 2026).
// Run: node build_deck.js   -> SB_Design_Review_FA26.pptx
// All content is native text boxes, tables, shapes and charts so it imports to Google Slides.
const path = require("path");
const pptxgen = require("pptxgenjs");
const SKILL = process.env.PPTX_SKILL_DIR;
const { applyTheme } = require(path.join(SKILL, "scripts/apply_theme.js"));
const DATA = require("./deck_data.json");

const THEME = {
  name: "Atalla SB",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "262626", lt1: "FFFFFF", dk2: "0E2841", lt2: "F3F1EA",
    accent1: "8E6F00", accent2: "0E2841", accent3: "5B7083",
    accent4: "C9A227", accent5: "A6B4C0", accent6: "D9D9D9",
    hlink: "0E2841", folHlink: "5B7083",
  },
};
const HEX = { grid: "D9D9D9", border: "BFBFBF", muted: "595959" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in, same as Google Slides default
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Software Benchmarking Design Review FA26";
pres.author = "Robert Zhang, Vihaan Chinthakindi";
const C = pres.SchemeColor;

const M = 0.5; // side margin
const W = 9.0; // content width
const TOP = 1.2; // content top

pres.defineSlideMaster({
  title: "TITLE",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.5, w: W, h: 1.5, fontSize: 32, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.2, w: W, h: 1.4, fontSize: 16, color: C.accent6, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.5, 0.6, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W, h: 0.7, fontSize: 26, bold: true, color: C.text2, align: "left", valign: "middle" }, text: "" } },
  ],
  slideNumber: { x: 9.0, y: 5.15, w: 0.5, h: 0.3, fontSize: 10, color: HEX.muted, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.9, w: W, h: 1.0, fontSize: 36, bold: true, color: C.background1, align: "left", valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.0, w: W, h: 1.0, fontSize: 16, color: C.accent6, align: "left", valign: "top" }, text: "" } },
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
  const runs = items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 10 } }));
  s.addText(runs, { x: o.x ?? M, y: o.y ?? TOP, w: o.w ?? W, h: o.h ?? 3.4, fontSize: o.fontSize ?? 16, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: o.name ?? "Bullets" });
}
function card(s, x, y, w, h, head, body, o = {}) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.06, fill: { color: o.fill ?? C.background2 }, line: { color: o.fill ?? C.background2, width: 0 }, objectName: `Card ${head}` });
  s.addText(head, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: 0.4, fontSize: o.headSize ?? 16, bold: true, color: o.headColor ?? C.accent1, margin: 0, valign: "top", isTextBox: true, objectName: `Card head ${head}` });
  s.addText(body, { x: x + 0.2, y: y + 0.6, w: w - 0.4, h: h - 0.75, fontSize: o.bodySize ?? 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `Card body ${head}` });
}
function note(s, text, y = 4.75) {
  s.addText(text, { x: M, y, w: 8.4, h: 0.45, fontSize: 10, color: HEX.muted, margin: 0, valign: "top", isTextBox: true, objectName: "Conditions" });
}
function table(s, header, rows, o = {}) {
  const fs = o.fontSize ?? 12;
  const hdr = header.map((t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: fs, align: "left", valign: "middle" } }));
  const body = rows.map((r) => r.map((t) => (typeof t === "object" ? t : { text: String(t), options: {} })).map((c) => ({ text: c.text, options: { fontSize: fs, color: C.text1, valign: "middle", ...c.options } })));
  s.addTable([hdr, ...body], { x: o.x ?? M, y: o.y ?? TOP, w: o.w ?? W, colW: o.colW, rowH: o.rowH ?? 0.36, border: { type: "solid", pt: 0.75, color: HEX.border }, margin: [0.04, 0.08, 0.04, 0.08], objectName: o.name ?? "Table" });
}
function box(s, x, y, w, h, text, o = {}) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.05, fill: { color: o.fill ?? C.background2 }, line: { color: o.line ?? C.accent5, width: 1 }, objectName: `Box ${text}` });
  s.addText(text, { x, y, w, h, fontSize: o.fontSize ?? 12, bold: !!o.bold, color: o.color ?? C.text1, align: "center", valign: "middle", margin: 0.05, isTextBox: true, objectName: `Box label ${text}` });
}
function arrow(s, x, y, w) {
  s.addShape(pres.ShapeType.line, { x, y, w, h: 0, line: { color: C.accent3, width: 1.5, endArrowType: "triangle" }, objectName: "Arrow" });
}
function stat(s, x, y, w, value, label) {
  s.addText(value, { x, y, w, h: 0.9, fontSize: 40, bold: true, color: C.text2, margin: 0, valign: "bottom", isTextBox: true, objectName: `Stat ${label}` });
  s.addText(label, { x, y: y + 0.95, w, h: 0.7, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `Stat label ${label}` });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, legendFontSize: 11, catAxisLabelColor: "262626", valAxisLabelColor: "262626", legendColor: "262626", valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" } };


// Charts are drawn from rectangles and text boxes (not chart objects) so every bar stays an editable shape in Google Slides.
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
      s.addShape(pres.ShapeType.rect, { x: xx, y: yy, w: ww, h: rowH * 0.7, fill: { color: colors[k] }, line: { color: C.background1, width: 0.5 }, objectName: `${lab} ${se.name}` });
      xx += ww;
    });
  });
  const ly = y + labels.length * rowH + 0.05;
  const lw = w / series.length;
  series.forEach((se, k) => {
    s.addShape(pres.ShapeType.rect, { x: x + k * lw, y: ly + 0.05, w: 0.14, h: 0.14, fill: { color: colors[k] }, line: { color: colors[k], width: 0 }, objectName: `Legend swatch ${se.name}` });
    s.addText(se.name, { x: x + k * lw + 0.18, y: ly, w: lw - 0.2, h: 0.24, fontSize: 9, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: `Legend ${se.name}` });
  });
}
function vbarGroup(s, o) {
  const { x, y, w, h, cats, series, colors, max, step, unit } = o;
  const axW = 0.45, plotX = x + axW, plotW = w - axW, plotH = h - 0.75;
  for (let v = 0; v <= max; v += step) {
    const yy = y + plotH - (v / max) * plotH;
    s.addShape(pres.ShapeType.line, { x: plotX, y: yy, w: plotW, h: 0, line: { color: v === 0 ? C.accent3 : HEX.grid, width: v === 0 ? 1 : 0.5 }, objectName: `Grid ${v}` });
    s.addText(`${v}${unit}`, { x, y: yy - 0.1, w: axW - 0.06, h: 0.2, fontSize: 9, color: HEX.muted, align: "right", margin: 0, isTextBox: true, objectName: `Axis ${v}` });
  }
  const gw = plotW / cats.length, bw = (gw * 0.7) / series.length;
  cats.forEach((c, i) => {
    series.forEach((se, k) => {
      const v = se.values[i], bh = Math.max((v / max) * plotH, 0.015);
      const bx = plotX + i * gw + gw * 0.15 + k * bw;
      s.addShape(pres.ShapeType.rect, { x: bx, y: y + plotH - bh, w: bw - 0.02, h: bh, fill: { color: colors[k] }, line: { color: colors[k], width: 0 }, objectName: `Bar ${c[0]} ${se.name}` });
      if (v >= o.labelMin) s.addText(`${Math.round(v)}${unit}`, { x: bx - 0.15, y: y + plotH - bh - 0.2, w: bw + 0.28, h: 0.2, fontSize: 9, bold: true, color: C.text1, align: "center", margin: 0, isTextBox: true, objectName: `Value ${c[0]} ${se.name}` });
    });
    s.addText([{ text: c[0], options: { bold: true, breakLine: true } }, { text: c[1] }], { x: plotX + i * gw, y: y + plotH + 0.05, w: gw, h: 0.4, fontSize: 9, color: C.text1, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: `Cat ${c[0]} ${c[1]}` });
  });
  series.forEach((se, k) => {
    const lx = plotX + k * 2.1;
    s.addShape(pres.ShapeType.rect, { x: lx, y: y + h - 0.2, w: 0.14, h: 0.14, fill: { color: colors[k] }, line: { color: colors[k], width: 0 }, objectName: `Legend swatch ${se.name}` });
    s.addText(se.name, { x: lx + 0.2, y: y + h - 0.25, w: 1.8, h: 0.24, fontSize: 10, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: `Legend ${se.name}` });
  });
}

// PENDING holds results still being measured; filled in from deck_data.json when present.
const P = DATA.pending || {};

// ================================================================ MAIN DECK
// ---------------------------------------------------------------- 1 Title
sec("Introduction");
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: section });
  s.addText("Benchmarking and Graph Compilation for PyTorch Models on Atalla", { placeholder: "title" });
  s.addText([
    { text: "Design Review, 12/1/2026", options: { breakLine: true } },
    { text: "Senior Design: Robert Zhang, Vihaan Chinthakindi", options: { breakLine: true } },
    { text: "AI Hardware, Software Benchmarking" },
  ], { placeholder: "body" });
  s.addNotes("Slot: Tuesday Dec 1, 5:14-5:34 PM, MRGN 129. Rubric: 15-17 minutes plus 3-5 of questions; 15 content slides at about one minute each. Robert: slides 1-10 and 14-15 (about 10 minutes). Vihaan: slides 11-13 (about 5 minutes).");
}

// ---------------------------------------------------------------- 2 Motivation
{
  const s = content("Motivation", "Robert, 1 min. Our proposal had three threads: a benchmarking harness, scheduling and memory-planning strategies, and a compiler redesigned around MLIR. Define the terms here, once. Systolic array: Atalla's 32x32 grid of multiply-accumulate cells. Scratchpads: small on-chip memories that feed it. Tile: one 32x32 block of a matrix. The array only computes on data already in the scratchpads, so software decides what moves and when.");
  const y = 1.25, h = 0.75;
  box(s, M, y, 2.2, h, "DRAM: whole model", { fontSize: 13 });
  arrow(s, M + 2.25, y + h / 2, 0.9);
  box(s, M + 3.2, y, 2.6, h, "Scratchpads: a few 32x32 tiles", { fontSize: 13 });
  arrow(s, M + 5.85, y + h / 2, 0.9);
  box(s, M + 6.8, y, 2.2, h, "32x32 systolic array", { fill: C.accent4, line: C.accent1, bold: true, fontSize: 13 });
  s.addText("software schedules every move", { x: M + 1.9, y: y + h + 0.05, w: 5.2, h: 0.3, fontSize: 12, italic: true, color: HEX.muted, align: "center", margin: 0, isTextBox: true, objectName: "Move caption" });
  card(s, M, 2.55, 4.35, 1.75, "Problem", "The array only computes on tiles already on chip. Nobody could measure what the moving costs on whole models.", { bodySize: 14 });
  card(s, M + 4.65, 2.55, 4.35, 1.75, "Our approach", "A benchmarking harness that measures whole models, scheduling strategies to cut the moving, and a compiler rebuilt on MLIR to host them.", { bodySize: 14 });
}

// ---------------------------------------------------------------- 3 Goals

// ---------------------------------------------------------------- 4 System overview
{
  const s = content("System overview", "Gold boxes are ours. Two ways to build a model: our graph compiler emits one small program per layer (best for per-layer counts and schedule experiments); the shared ELF path (atalla-inference plus atalla-kernels, Seth Baird; seeded in November from the atalla-models repository: our graph-compiler files, the linalg-kernels branch by Rafael Pinheiro and Aman, and our GEMM schedules) links one program per model and is what runs on RTL. Three places to run: the functional simulator counts instructions and bytes; atalla-sim is cycle-accurate; RTL is the ground truth and is run by the integration team, not by us. Full repo map: docs/atalla_repo_map_2026-11-29.md.");
  const y = 1.3, h = 0.8, w = 1.55, gap = 0.35;
  box(s, M, y + 0.55, w, h, "PyTorch model", { fontSize: 13 });
  arrow(s, M + w + 0.04, y + 0.55 + h / 2, gap - 0.08);
  const x2 = M + w + gap;
  box(s, x2, y, 2.0, h, "Graph compiler: one program per layer", { fill: C.accent4, line: C.accent1, bold: true, fontSize: 12 });
  box(s, x2, y + 1.1, 2.0, h, "ELF path: one program per model", { fontSize: 12 });
  const x3 = x2 + 2.0 + gap;
  arrow(s, x2 + 2.04, y + 0.55 + h / 2, gap - 0.08);
  box(s, x3, y + 0.55, 1.3, h, "AtallaCC compiler", { fontSize: 12 });
  const x4 = x3 + 1.3 + gap;
  arrow(s, x3 + 1.34, y + 0.55 + h / 2, gap - 0.08);
  const rows = [["Functional simulator", "instruction and byte counts"], ["atalla-sim", "cycles"], ["RTL", "ground truth (integration team)"]];
  rows.forEach(([n, what], i) => {
    const yy = y - 0.1 + i * 0.72;
    box(s, x4, yy, 1.45, 0.6, n, { fontSize: 12, bold: true });
    s.addText(what, { x: x4 + 1.5, y: yy, w: 9.5 - (x4 + 1.5), h: 0.6, fontSize: 11, color: HEX.muted, margin: 0, valign: "middle", isTextBox: true, objectName: `Target ${n}` });
  });
  box(s, M, 3.6, W, 0.5, "Benchmark harness (ours): one command, per-layer check against PyTorch, metrics from every target", { fill: C.accent4, line: C.accent1, bold: true, fontSize: 12 });
  box(s, x2 - 0.3, 4.25, 2.6, 0.42, "MLIR rebuild (in progress)", { fill: C.accent4, line: C.accent1, bold: true, fontSize: 11 });
  note(s, "Gold = built by Software Benchmarking.", 4.85);
}

// ---------------------------------------------------------------- 5 Harness
sec("Benchmark harness");
{
  const s = content("Benchmark harness: design choices", "Right side is real output from one run of the GPT-2 block (trimmed). Strict thresholds: cosine >= 0.999, relative L2 <= 0.02, relative max <= 0.05 on the final output, and since this week zero packets that break the RTL packet rules. Every result is stored with its seed, settings and git SHAs. A workbench UI shows the same runs with the call graph.");
  bullets(s, [
    "One command per model",
    "Every layer checked against PyTorch",
    "A run fails if the output misses strict thresholds",
    "Seed, settings and code versions saved with each result",
  ], { w: 3.6, fontSize: 15 });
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
  s.addShape(pres.ShapeType.roundRect, { x: 4.3, y: TOP, w: 5.2, h: 2.35, rectRadius: 0.05, fill: { color: C.text2 }, line: { color: C.text2, width: 0 }, objectName: "Terminal" });
  s.addText(lines.map((t, i) => ({ text: t, options: { breakLine: i < lines.length - 1, bold: i === lines.length - 1, color: i === lines.length - 1 ? C.accent4 : C.background1 } })), { x: 4.42, y: TOP + 0.12, w: 5.0, h: 2.7, fontFace: "Courier New", fontSize: 10.5, lineSpacingMultiple: 1.25, margin: 0, valign: "top", isTextBox: true, objectName: "Terminal text" });
  note(s, "Output of one run, trimmed. Functional simulator, seed 42.", 3.75);
}

// ---------------------------------------------------------------- 6 Verification
{
  const s = content("Seven models match PyTorch", "Baselines of 2026-11-29 on the integration branch, default configuration, functional simulator d3bff9d, compiler a9f5d529, seed 42. Cosine: 1.0 means identical output direction; relative L2 is the size of the error relative to the output. NumPy fallback nodes: ViT attention and GELU; GPT-2 GELU; opt-in kernels move those onto Atalla. Larger sizes also pass strict: AlexNetSmall at full scale and a GPT-2 block at width 768 (appendix).");
  table(s, ["Model", "Layers on Atalla", "Host fallback", "Output cosine", "Relative error"],
    DATA.models.map((m) => [m.label, m.emulated, m.numpy, m.cos, m.rel_l2]),
    { colW: [2.6, 1.7, 1.7, 1.5, 1.5], rowH: 0.36 });
  note(s, "Functional simulator, seed 42, baseline sizes. Larger sizes also pass: AlexNetSmall at full scale, GPT-2 block at width 768 (appendix).", 4.45);
}

// ---------------------------------------------------------------- 7 Instruction mix
{
  const s = content("Most instructions prepare data, not compute", "Robert, 1 min. Each bar is 100% of the instructions the simulator executed for one model. The gold-brown sliver is the instruction that fires the systolic array. So the array does most of the arithmetic (73 to 97% of floating-point operations are matrix multiply) but only 1 to 3% of instructions; the rest move and prepare its data. That is why we look at scheduling next. Functional-simulator counts, seed 42, default schedule, RTL-legal packets.");
  const labels = DATA.models.map((m) => m.label);
  const series = [
    ["Scalar ALU", "scalar_alu"], ["Scalar memory", "memory_scalar"], ["Branch", "branch"],
    ["Vector", "vector"], ["Systolic array", "gemm"], ["Other", "other"],
  ].map(([name, k]) => ({ name, values: DATA.models.map((m) => m.mix[k]) }));
  hbarStack(s, { x: M, y: TOP + 0.05, w: 5.9, rowH: 0.42, labelW: 1.45, labels, series, colors: [C.text2, C.accent3, C.accent5, C.accent4, C.accent1, C.accent6] });
  stat(s, 6.7, 1.3, 2.8, "1-3%", "of instructions fire the systolic array");
  stat(s, 6.7, 3.0, 2.8, "73-97%", "of the arithmetic is matrix multiply");
  note(s, "Share of executed instructions per model, functional simulator.");
}

// ---------------------------------------------------------------- 8 Tiles worked example
sec("GEMM scheduling");
{
  const s = content("Every matrix multiply is cut into 32x32 tiles", "Worked example. We write a matrix multiply as M x N x K: M input rows, N outputs, K inputs per row. A linear layer on one input is one row and many columns: 1 x 512 x 512 is 16 tiles wide. A convolution is first unrolled (im2col: each output pixel becomes one row of its input patch), so AlexNetSmall conv1 becomes 1024 rows by 27 columns: 32 tiles tall, all multiplied by the same small weight tile. That difference is why different schedules win.");
  // linear: wide and flat
  s.addText("Linear layer", { x: M, y: 1.2, w: 4.2, h: 0.35, fontSize: 15, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Linear head" });
  for (let i = 0; i < 16; i++) s.addShape(pres.ShapeType.rect, { x: M + i * 0.25, y: 1.75, w: 0.25, h: 0.25, fill: { color: i === 0 ? C.accent4 : C.background2 }, line: { color: C.accent3, width: 0.75 }, objectName: `Linear tile ${i}` });
  s.addText("1 row x 512 inputs = 16 tiles wide", { x: M, y: 2.1, w: 4.2, h: 0.3, fontSize: 12, color: C.text1, margin: 0, isTextBox: true, objectName: "Linear caption" });
  s.addText("Each tile needs a different weight tile, so the cost is loading weights.", { x: M, y: 2.5, w: 4.0, h: 0.7, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Linear point" });
  // conv: tall
  const cx = 5.3;
  s.addText("Convolution", { x: cx, y: 1.2, w: 4.2, h: 0.35, fontSize: 15, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Conv head" });
  for (let i = 0; i < 12; i++) s.addShape(pres.ShapeType.rect, { x: cx, y: 1.7 + i * 0.2, w: 0.25, h: 0.2, fill: { color: i === 0 ? C.accent4 : C.background2 }, line: { color: C.accent3, width: 0.75 }, objectName: `Conv tile ${i}` });
  s.addText("...", { x: cx, y: 4.08, w: 0.25, h: 0.2, fontSize: 12, color: HEX.muted, align: "center", margin: 0, isTextBox: true, objectName: "Conv dots" });
  s.addText("Unrolled into rows of patches: 1024 rows x 27 inputs = 32 tiles tall", { x: cx + 0.45, y: 1.7, w: 3.7, h: 0.6, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Conv caption" });
  s.addText("Every tile uses the same weight tile, so the cost is reloading it.", { x: cx + 0.45, y: 2.5, w: 3.6, h: 0.7, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Conv point" });
  s.addText("Shape notation used next: rows x outputs x inputs per row.", { x: M, y: 3.7, w: 4.3, h: 0.5, fontSize: 12, italic: true, color: HEX.muted, margin: 0, isTextBox: true, objectName: "Notation" });
  note(s, "Gold = one 32x32 tile, what the array computes in one go. Convolution drawn shortened.", 4.75);
}

// ---------------------------------------------------------------- 9 Schedules diagram
{
  const s = content("Three ways to schedule the tiles", P.auto_note || "");
  const kinds = { W: ["Weights", C.accent4, C.text1], A: ["Input", C.accent5, C.text1], C: ["Compute", C.text2, C.background1], S: ["Store", C.accent6, C.text1] };
  const bw = 0.56, bh = 0.4, x0 = 2.5;
  const blk = (x, y, k, name) => {
    s.addShape(pres.ShapeType.rect, { x, y, w: bw - 0.04, h: bh, fill: { color: kinds[k][1] }, line: { color: C.background1, width: 0.5 }, objectName: `${name} ${k}` });
    s.addText(k === "C" ? "run" : k === "S" ? "out" : k === "W" ? "wt" : "in", { x, y, w: bw - 0.04, h: bh, fontSize: 11, bold: true, color: kinds[k][2], align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `${name} ${k} label` });
  };
  const rowsDef = [
    ["baseline", "Reload weights and input for every tile.", [["W", "A", "C", "S", "W", "A", "C", "S"]], "Always pays both loads."],
    ["double_buffer", "Load the next tile while this one runs.", [["W", "A", "W", "A"], [null, null, "C", "S", "C", "S"]], "Best for wide shapes (linear layers)."],
    ["weight_stationary", "Load weights once, sweep the inputs.", [["W", "A", "C", "S", "A", "C", "S"]], "Best for tall shapes (convolutions)."],
  ];
  rowsDef.forEach(([name, what, lanes, when], r) => {
    const y = 1.2 + r * 1.08;
    s.addText(name, { x: M, y, w: 2.0, h: 0.32, fontSize: 14, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: `Sched ${name}` });
    s.addText(what, { x: M, y: y + 0.32, w: 1.95, h: 0.55, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `Sched what ${name}` });
    lanes.forEach((lane, li) => lane.forEach((k, i) => { if (k) blk(x0 + i * bw, y + (lanes.length === 1 ? 0.2 : li * (bh + 0.04)), k, `${name} ${li}-${i}`); }));
    s.addText(when, { x: 7.15, y: y + 0.1, w: 2.35, h: 0.7, fontSize: 13, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: `Sched when ${name}` });
  });
  s.addShape(pres.ShapeType.line, { x: x0, y: 4.42, w: 4.5, h: 0, line: { color: C.accent3, width: 1.25, endArrowType: "triangle" }, objectName: "Time axis" });
  s.addText("time, two tiles shown (not to scale). wt = load weights, in = load input, run = array computes, out = store", { x: x0, y: 4.45, w: 6.9, h: 0.25, fontSize: 10, color: HEX.muted, margin: 0, isTextBox: true, objectName: "Time label" });
  s.addText(P.auto_line || "auto picks one from the shape.", { x: M, y: 4.8, w: 8.4, h: 0.3, fontSize: 12, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Auto line" });
}

// ---------------------------------------------------------------- Cycles
{
  const s = content("Result: the right schedule depends on the shape", "Robert, 1.5 min. Each pair of bars is one matrix-multiply program on the cycle simulator, output checked against NumPy; 7 of 46 measured shapes shown, labelled rows x outputs x inputs. Left three are wide or square (linear layers, attention); right four are tall (convolutions). Double buffering helps wide shapes up to 14%; keeping the weights in place helps tall shapes up to 39%. The automatic selector we fitted to these measurements is within 1% of the best schedule on all 46 shapes; the rule it replaced was up to 32% slower on 18 of them. Estimated effect on a whole model: about 34% fewer matrix-multiply cycles for AlexNetSmall, about 3% for the GPT-2 block. atalla-sim a7f2209, unoptimised build.");
  const g = DATA.gemm_cycles;
  vbarGroup(s, { x: M, y: TOP, w: 6.0, h: 3.45, cats: g.cats, series: g.schedules.map((name, i) => ({ name, values: g.values.map((r) => r[i]) })), colors: [C.accent4, C.text2], max: 40, step: 10, unit: "%", labelMin: 8 });
  stat(s, 6.8, 1.15, 2.7, "-39%", "cycles on tall shapes (convolutions) with weight_stationary");
  stat(s, 6.8, 2.95, 2.7, "-14%", "cycles on wide shapes (linear layers) with double_buffer");
  note(s, "Cycles saved vs baseline on the cycle simulator; 7 of 46 measured shapes. Not yet validated on RTL.");
}

// ---------------------------------------------------------------- 11 Whole-model cycles
sec("Whole models");
{
  const s = content("Whole model: the array is not the bottleneck", "Robert, 1.5 min. New this week: all seven models now run as one program each on the cycle simulator (table in appendix); we ported layer norm, softmax, GELU and run-time matmul kernels to the shared path to do it. These three numbers are one model, AlexNetSmall at scale 0.01, from the simulator's per-function profile (atalla-sim 42245aa, 4,772,253 cycles). Unrolling patches into rows is the im2col step that runs before each convolution's matrix multiply. Calibration: on the same program file the integration team's RTL run takes about 30% more cycles than the simulator (6,058,305 vs 4,651,265 with the simulator configured like the RTL); the cause is not yet known and we have not reproduced the RTL run ourselves. Detail in appendix.");
  stat(s, M, 1.2, 2.8, "87%", "of AlexNetSmall cycles are in convolution layers");
  stat(s, M + 3.1, 1.2, 2.8, "68%", "go to unrolling patches into rows before each multiply");
  stat(s, M + 6.2, 1.2, 2.8, "1.2%", "of cycles have the systolic array busy");
  s.addText("Preparing the array's inputs costs far more than the array itself. That is the next thing to schedule.", { x: M, y: 3.25, w: W, h: 0.6, fontSize: 16, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Takeaway" });
  s.addShape(pres.ShapeType.roundRect, { x: M, y: 4.05, w: W, h: 0.55, rectRadius: 0.05, fill: { color: C.background2 }, line: { color: C.background2, width: 0 }, objectName: "RTL strip" });
  s.addText("Check against RTL: the same program takes about 30% more cycles on RTL than on the simulator. Cause not yet known.", { x: M + 0.15, y: 4.05, w: W - 0.3, h: 0.55, fontSize: 12, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: "RTL strip text" });
  note(s, "AlexNetSmall at scale 0.01 on the cycle simulator. RTL count from the integration team.", 4.75);
}

// ---------------------------------------------------------------- 12 RTL cross-check

// ---------------------------------------------------------------- MLIR (Vihaan)
sec("MLIR graph compiler");
{
  const s = content("Why rebuild the graph compiler", "VIHAAN, 1.5 min. Drafted for you from the repo; change anything that is not how you would say it. The current graph compiler works (it produced every result so far) but it is one PyTorch-specific pass: adding a new schedule, like the ones Robert just showed, means editing kernel emitters by hand. MLIR gives us a standard intermediate form (Linalg) that PyTorch, JAX and TensorFlow can all export, and a pass framework where a schedule is one more pass.");
  card(s, M, TOP, 4.35, 2.3, "Today: one-pass FX compiler", "PyTorch only. Lowering, memory layout and scheduling are tangled together, so each new schedule is hand-edited into the kernel emitters.", { headColor: C.text2, bodySize: 14 });
  card(s, M + 4.65, TOP, 4.35, 2.3, "Goal: MLIR compiler", "Any front end that exports Linalg. Small separate passes, so a new schedule or memory plan is one more pass, not a rewrite.", { bodySize: 14 });
  arrow(s, M + 4.38, TOP + 1.15, 0.24);
}
{
  const s = content("MLIR compiler: design", "VIHAAN, 2 min. Walk the pipeline left to right. Linalg in (exported from PyTorch, JAX or TensorFlow; we have test exports from all three). Normalize rewrites operations into the patterns the back end supports; bufferize turns values into memory buffers. Kernel selection maps each operation to a runtime kernel call. The memory planner gives every buffer a fixed address and reuses space once a result is dead. Output is a C schedule of kernel calls, compiled by AtallaCC like everything else. Design decision to stress: the compiler emits calls, not inline loops, so the same schedule can link against scalar kernels or the accelerator kernels.");
  const names = ["PyTorch / JAX / TF", "Linalg IR", "Normalize + bufferize", "Select kernels", "Plan memory", "C schedule"];
  const w = 1.28, gap = 0.264, y = 1.3, h = 0.9;
  names.forEach((n, i) => {
    const x = M + i * (w + gap);
    box(s, x, y, w, h, n, { fill: i === 0 ? C.background2 : C.accent4, line: i === 0 ? C.accent5 : C.accent1, fontSize: 12, bold: i > 0 });
    if (i < names.length - 1) arrow(s, x + w + 0.03, y + h / 2, gap - 0.06);
  });
  const cw = 2.8, ch = 1.75, g = 0.3, cy = 2.65;
  card(s, M, cy, cw, ch, "One input form", "Linalg, so three front ends share one compiler.", { headColor: C.text2, bodySize: 13 });
  card(s, M + cw + g, cy, cw, ch, "Static memory plan", "Every buffer gets a fixed address; space is reused once a result is dead.", { headColor: C.text2, bodySize: 13 });
  card(s, M + 2 * (cw + g), cy, cw, ch, "Kernel calls, not loops", "The same schedule links against scalar or accelerator kernels.", { headColor: C.text2, bodySize: 13 });
}
{
  const s = content("MLIR compiler: status", "VIHAAN, 1.5 min. Numbers measured 2026-11-30 on real compiler output (atalla-graph --emit=c), atalla-sim 42245aa, AtallaCC 4830deaa, atalla-kernels 760e389. The compiler builds natively and in Docker and its 7 test suites pass. An MLP exported from PyTorch runs bit-exact on both simulators: 250,997 cycles with scalar kernels, 30,499 when matmul calls the shared accelerator kernels (branch robert/accel-kernels on top of cleanup/atallac-backend). AlexNet: the schedule (46 kernel calls) validates on the host with 0 mismatches over 61 million elements, but has not run on a simulator. Known defect to fix first: the default runtime (scalar kernels plus the vector add) gives wrong results on atalla-sim (31 of 32 outputs on ReLU plus add) while passing on the functional simulator. 10 of 105 Linalg operations have a lowering route. Backend is not merged to main.");
  stat(s, M, 1.15, 2.8, "8.2x", "fewer cycles on an MLP when matmul calls the accelerator kernels");
  stat(s, M + 3.1, 1.15, 2.8, "bit-exact", "MLP output on both simulators, from real compiler output");
  stat(s, M + 6.2, 1.15, 2.8, "10 of 105", "Linalg operations have a lowering route so far");
  bullets(s, [
    "AlexNet schedule validates on the host; not yet run on a simulator",
    "One runtime defect on the cycle simulator to fix before whole models",
  ], { y: 3.3, h: 1.1, fontSize: 14 });
  note(s, "MLP exported from PyTorch: 250,997 cycles with scalar kernels, 30,499 with accelerator kernels, on the cycle simulator.", 4.6);
}

// ---------------------------------------------------------------- 15 Progress
sec("Wrap-up");
{
  const s = content("Current progress and limits", "Robert, 1 min. Rows are the three threads of our proposal plus its model set and its stated future work. The proposal named cycle-accurate simulation as future integration; we reached it this semester. Status doc: 14 of 24 detailed requirements delivered, 5 partial, 5 not, with the final integration branch merged (11 / 5 / 8 on main today). Limits in more detail: cycle counts come from the simulator and RTL takes about 30% more cycles; large models (full-scale AlexNetSmall, a GPT-2 block at width 768) pass on the functional simulator only; schedule gains are measured per matrix multiply, not yet on whole-model cycles; one attention head, 32x32 images, random weights; no energy or CPU/GPU comparison.");
  const st = (t, good) => ({ text: t, options: { bold: true, color: good ? C.text2 : C.accent1 } });
  table(s, ["What we proposed", "Status", "Main limit"], [
    ["Benchmarking harness with fixed baselines", st("Done", true), "Per-layer counts are simulator counts"],
    ["Model set: AlexNet, ViT Micro, GPT-2 blocks", st("Done: 7 models match PyTorch", true), "Large sizes on one simulator only"],
    ["Scheduling strategies vs the baseline", st("Partial: up to -39% per multiply", false), "Not yet measured on whole models"],
    ["Graph compiler redesigned around MLIR", st("Partial: MLP end to end", false), "10 of 105 operations"],
    ["Cycle-accurate simulation (planned as future)", st("Done early: 7 models", true), "RTL takes about 30% more cycles"],
  ], { colW: [3.6, 2.7, 2.7], rowH: 0.5, fontSize: 13 });
  note(s, "Close-out work is on an integration branch awaiting review.", 4.45);
}


// ---------------------------------------------------------------- 17 Next steps + timeline
{
  const s = content("Next steps and timeline", "Spring plan is a proposal; confirm owners with Vihaan. Exit criteria: RTL gap explained to within 5%; AlexNetSmall whole-model cycles reduced by scheduling the patch unrolling; one whole model compiled by the MLIR path and run on atalla-sim. The first item depends on the RTL team for a Verilator setup or access to their CI logs. December: merge the wrap-up branch and upstream the transformer kernels.");
  const steps = [
    ["Sep-Oct", "Harness, baselines, GEMM schedules (Robert). MLIR backend (Vihaan).", "done"],
    ["Nov", "Cycle study, 7 models with cycles, legal packets, RTL cross-check.", "now"],
    ["Jan-Feb", "Reproduce RTL cycles and explain the 30% gap (Robert).", "next"],
    ["Feb-Mar", "Schedule whole models: cut the im2col cost (Robert).", "next"],
    ["Mar-Apr", "Whole models through the MLIR compiler (Vihaan).", "next"],
  ];
  const w = 1.6, gap = 0.25, y = 1.55;
  s.addShape(pres.ShapeType.line, { x: M, y: y + 0.2, w: W, h: 0, line: { color: C.accent5, width: 2 }, objectName: "Timeline" });
  steps.forEach(([when, what, st], i) => {
    const x = M + i * (w + gap);
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.02, y: y + 0.06, w: 0.28, h: 0.28, fill: { color: st === "next" ? C.background1 : st === "now" ? C.accent4 : C.text2 }, line: { color: st === "next" ? C.text2 : C.background1, width: 1.5 }, objectName: `Marker ${when}` });
    if (st === "now") s.addText("We are here", { x: x - 0.1, y: y - 0.4, w: 1.6, h: 0.3, fontSize: 12, bold: true, color: C.accent1, margin: 0, isTextBox: true, objectName: "Here" });
    s.addText(when, { x, y: y + 0.5, w, h: 0.4, fontSize: 16, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: `When ${when}` });
    s.addText(what, { x, y: y + 0.95, w, h: 1.5, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `What ${when}` });
  });
  note(s, "Filled = done. Open = proposed for spring.", 4.45);
}

// ---------------------------------------------------------------- 18 Questions
{
  const s = pres.addSlide({ masterName: "CLOSING", sectionTitle: section });
  s.addText("Questions?", { placeholder: "title" });
  s.addText("Robert Zhang, Vihaan Chinthakindi", { placeholder: "body" });
}

// ================================================================ APPENDIX
sec("Appendix");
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
