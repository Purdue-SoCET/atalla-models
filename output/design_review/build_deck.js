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
// Corner tag saying where a slide's numbers come from.
function tag(s, kind) {
  const f = { functional: ["Functional simulator: counts", HEX.blue], cycle: ["Cycle simulator: cycles", HEX.orange], rtl: ["RTL and cycle simulator", HEX.pink] }[kind];
  s.addShape(pres.ShapeType.roundRect, { x: 7.0, y: 0.1, w: 2.5, h: 0.28, rectRadius: 0.05, fill: { color: f[1] }, line: { color: HEX.edge, width: 0.5 }, objectName: "Simulator tag" });
  s.addText(f[0], { x: 7.0, y: 0.1, w: 2.5, h: 0.28, fontSize: 10, bold: true, color: HEX.ink, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Simulator tag text" });
}
// Grouped vertical bars with a value formatter (negative values drawn as a sliver at zero).
function vbars(s, o) {
  const { x, y, w, h, cats, series, colors, max, step, unit } = o;
  const fmt = o.fmt || ((v) => `${Math.round(v)}${unit}`);
  const axW = 0.45, plotX = x + axW, plotW = w - axW, plotH = h - 0.5;
  for (let v = 0; v <= max; v += step) {
    const yy = y + plotH - (v / max) * plotH;
    s.addShape(pres.ShapeType.line, { x: plotX, y: yy, w: plotW, h: 0, line: { color: v === 0 ? HEX.edge : HEX.grid, width: v === 0 ? 1 : 0.5 }, objectName: `Grid ${v}` });
    s.addText(`${v}${unit}`, { x, y: yy - 0.1, w: axW - 0.06, h: 0.2, fontSize: 9, color: HEX.muted, align: "right", margin: 0, isTextBox: true, objectName: `Axis ${v}` });
  }
  const gw = plotW / cats.length, bw = (gw * 0.72) / series.length;
  cats.forEach((c, i) => {
    series.forEach((se, k) => {
      const v = se.values[i], bh = Math.max((Math.max(v, 0) / max) * plotH, 0.015);
      const bx = plotX + i * gw + gw * 0.14 + k * bw;
      s.addShape(pres.ShapeType.rect, { x: bx, y: y + plotH - bh, w: bw - 0.02, h: bh, fill: { color: colors[k] }, line: { color: colors[k], width: 0 }, objectName: `Bar ${c[0]} ${c[1]} ${se.name}` });
      if (v >= (o.labelMin ?? -100)) s.addText(fmt(v), { x: bx - 0.17, y: y + plotH - bh - 0.2, w: bw + 0.32, h: 0.2, fontSize: 8.5, color: C.text1, align: "center", margin: 0, isTextBox: true, objectName: `Value ${c[0]} ${se.name}` });
    });
    s.addText([{ text: c[0], options: { bold: true, breakLine: true } }, { text: c[1] }], { x: plotX + i * gw - 0.03, y: y + plotH + 0.05, w: gw + 0.06, h: 0.42, fontSize: 8.5, color: C.text1, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: `Cat ${c[0]} ${c[1]}` });
  });
}
function code(s, lines, x, y, w, h, o = {}) {
  s.addShape(pres.ShapeType.rect, { x, y, w, h, fill: { color: "F3F3F3" }, line: { color: HEX.border, width: 0.75 }, objectName: o.name ?? "Code" });
  s.addText(lines.map((t, i) => ({ text: t, options: { breakLine: i < lines.length - 1 } })), { x: x + 0.1, y: y + 0.08, w: w - 0.2, h: h - 0.16, fontFace: "Courier New", fontSize: o.fontSize ?? 10.5, color: HEX.ink, margin: 0, valign: "top", isTextBox: true, objectName: `${o.name ?? "Code"} text` });
}
const P = DATA.pending || {};

// RTL runs (Verilator 5.028, FA26_integration_memory @ 40b7fcd9) against atalla-sim a7f2209 default.
// sim_rf = atalla-sim plus our opt-in model of the RTL's SRAM register-file read and D$ latency 2 (not upstream).
const RTL = [
  // label, RTL, sim, gap%, sim_rf gap%, correctness on RTL
  ["p1 add", 734, 619, 18.6, 7.8, "golden pass"],
  ["p2 maxpool", 1756, 1433, 22.5, 11.1, "golden pass"],
  ["p3 layernorm", 1607, 1586, 1.3, -1.1, "golden FAIL (sqrt, 1%)"],
  ["p4 conv", 1317, 1113, 18.3, 11.6, "golden pass"],
  ["p5 gemm", 7567, 6302, 20.1, 9.8, "golden pass"],
  ["p6 relu", 839, 709, 18.3, 7.4, "golden pass"],
  ["p7 softmax", 1200, 1193, 0.6, -6.2, "golden pass"],
  ["p8 gelu", 1594, 1358, 17.4, 4.9, "golden pass"],
  ["basic (MLP)", 40823, 35643, 14.5, 3.6, "bit-exact vs functional sim"],
  ["LayerNorm smoke", 14072, 12652, 11.2, 3.6, "PyTorch pass"],
  ["GPT-2 MLP", 113075, 92951, 21.7, 7.0, "PyTorch 7 of 7"],
  ["GPT-2 attention", 80566, 73411, 9.7, -0.5, "PyTorch 13 of 14 (as sim)"],
  ["GPT-2 block", 193684, 166597, 16.3, 3.7, "PyTorch 19 of 21"],
  ["ViT Micro", 163200, 142085, 14.9, 3.0, "PyTorch 23 of 24 (as sim)"],
  ["AlexNetSmall, random", 6058305, 4651265, 30.3, 3.9, "22 of 22 layers"],
  ["AlexNetSmall, trained", 9703180, 7370962, 31.6, 5.1, "bit-exact, predicts triangle"],
];
const n0 = (v) => v.toLocaleString("en-US");
const pct = (v) => `${v > 0 ? "+" : ""}${v.toFixed(1)}%`;

// ================================================================ MAIN DECK
sec("Introduction");
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: section });
  s.addText("Software Benchmarking and Graph Compilation for Models on Atalla", { placeholder: "title" });
  s.addText([
    { text: "AI Hardware Senior Design", options: { breakLine: true } },
    { text: "Robert Zhang, Vihaan Chinthakindi", options: { breakLine: true } },
    { text: "12/1/2026" },
  ], { placeholder: "body" });
  s.addNotes("Tuesday 12/1, 5 pm EST. 22 minutes total including questions. Rubric: 15-17 min talk, then 3-5 min questions. Planned talk: about 16.5 min with two handoffs. Vihaan: slides 2-3 (opening) and 11-17 (MLIR compiler, limitations, future work, conclusion), about 8.5 min. Robert: slides 4-10 (harness, packets, schedules, kernels and cycles, RTL), about 8 min. Read only the SAY lines in the notes; the rest is backup for questions. That leaves about 5 min for questions; either of us takes questions on our own slides. If a rehearsal runs past 17 min, merge slides 12 and 13 into one Linalg-to-C walk-through and merge Limitations with Future Work; that saves about 1.5 min. Keep slide 10: it is the clearest what-we-did slide. Integration and the compiler team also present this week: Integration shows the chip and AlexNet on RTL; the compiler team shows AtallaCC and its packetizer. We are the layer that runs whole models through both and measures them.");
}
{
  const s = content("Introduction and Background", "Vihaan, 45 s. If Integration has already presented, they showed the chip running AlexNetSmall on RTL; we measure what programs cost on it. Terms, once: the systolic array is Atalla's 32x32 grid of multiply-accumulate cells; scratchpads are small on-chip memories that feed it; a tile is one 32x32 block of a matrix. Our proposal had three threads: a benchmarking harness, scheduling strategies, and a graph compiler redesigned around MLIR.");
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
  const s = content("System Overview: Three Paths to Atalla", [
    "Vihaan, 1.25 min. SAY: 'A model reaches Atalla three ways. Top: our graph compiler turns a PyTorch model into one program per layer, and every layer is checked against PyTorch. Middle: the shared path other teams use, one program per model, which runs on the cycle simulator and the RTL. Bottom: my MLIR compiler, which I will show later. Colour shows who owns each box.' Handoff: 'Robert will show what we built and fixed on the top two paths, and what it bought us.' The schedule names in the top row are explained by Robert on slide 6.",
    "BACKUP IF ASKED (do not read):",
    "Graph path (ours, top): model.py is traced by torch.fx into a graph, one node per operation. For each node we pick a kernel and, for matrix multiplies, a tile schedule (auto: weight_stationary when the rows span more than one 32x32 tile, otherwise double_buffer). Our emitters write one AtallaC .c file per layer. The compiler team's AtallaCC turns it into assembly, packs it into VLIW packets and writes a packet image (.in). Check 1: every packet is audited against the RTL packet rules; any violation fails the run. The functional simulator executes it. Check 2: every layer is compared with PyTorch, and the run fails unless the final output has cosine at least 0.999 and relative L2 error at most 0.02. Results go to a JSON summary with seed, settings and commit hashes.",
    "ELF path (shared, middle): atalla-inference (Seth Baird) holds each model as C calls into atalla-kernels; we added the transformer kernels (layer norm, softmax, GELU, run-time matmul). AtallaCC links one .elf per model. That ELF runs on atalla-sim for cycles and stall breakdowns, and, after elf2mem.py adds a 2-packet boot stub and writes a .hex, on the RTL in Verilator, which prints 'Halted and flushed after N cycles' and dumps DRAM for Integration's checkers. The Training team loads ELFs a third way (elf_to_hex.py, meminit.hex, AHB host drivers); not used for our numbers.",
    "MLIR path (Vihaan, bottom): exports from PyTorch, JAX or TensorFlow come in as Linalg IR; atalla-graph normalises, bufferises, selects kernels and plans memory, and emits a C schedule of kernel calls, which AtallaCC compiles like everything else.",
    "Slides 4-9 and 14 carry a corner tag for where the numbers come from: blue is the functional simulator (instruction and packet counts, no time), orange is atalla-sim (cycles), pink is RTL.",
  ].join("\n\n"));
  const w = 1.33, g = 0.2, X = (i) => M + i * (w + g);
  const rowTitle = (t, y) => text(s, t, M, y, W, 0.22, { fontSize: 11, bold: true, color: C.text2, name: `Row ${t}` });
  const cap = (i, y, t, span = 1) => text(s, t, X(i), y, w * span + g * (span - 1), 0.4, { fontSize: 8.5, italic: true, color: HEX.muted, align: "center", name: `Check ${t}` });
  // Row A: graph path
  const yA = 1.3, hA = 0.62;
  rowTitle("Graph path (ours): one program per layer", 1.05);
  [["model.py\n(PyTorch)", HEX.lav], ["FX graph\n(torch.fx)", HEX.green], ["Pick kernel and tile schedule", HEX.green], ["AtallaC .c\none per layer", HEX.green], ["AtallaCC: .s, VLIW packets, .in", HEX.yellow], ["Functional simulator", HEX.pink]]
    .forEach(([t, f], i) => { box(s, X(i), yA, w, hA, t, { fill: f, fontSize: 10 }); if (i < 5) arrow(s, X(i) + w + 0.02, yA + hA / 2, g - 0.04); });
  cap(1, yA + hA + 0.03, "one node per operation");
  cap(2, yA + hA + 0.03, "auto: rows > 1 tile, weight_stationary");
  cap(3, yA + hA + 0.03, "our kernel emitters");
  cap(4, yA + hA + 0.03, "check: packets obey RTL rules");
  cap(5, yA + hA + 0.03, "check: every layer vs PyTorch, strict gate");
  // Row B: ELF path
  const yB = 2.72, hB = 0.62;
  rowTitle("ELF path (shared with other teams): one program per model", 2.47);
  box(s, X(0), yB, 2 * w + g, hB, "atalla-inference + atalla-kernels: model as C calls", { fill: HEX.blue, fontSize: 10 });
  arrow(s, X(1) + w + 0.02, yB + hB / 2, X(3) - (X(1) + w) - 0.04);
  box(s, X(3), yB, w, hB, "AtallaCC: link one .elf", { fill: HEX.yellow, fontSize: 10 });
  box(s, X(4), yB, 2 * w + g, 0.29, "atalla-sim: cycles, stalls", { fill: HEX.pink, fontSize: 10 });
  box(s, X(4), yB + 0.33, 2 * w + g, 0.29, "elf2mem.py .hex, RTL in Verilator", { fill: HEX.pink, fontSize: 10 });
  arrow(s, X(3) + w + 0.02, yB + 0.145, g - 0.04);
  arrow(s, X(3) + w + 0.02, yB + 0.475, g - 0.04);
  cap(0, yB + hB + 0.03, "we added the transformer kernels", 2);
  cap(4, yB + hB + 0.03, "check: 'Halted after N cycles', DRAM dump vs reference", 2);
  // Row C: MLIR path
  const yC = 4.08, hC = 0.55;
  rowTitle("MLIR path (Vihaan, in progress)", 3.83);
  [["PyTorch / JAX / TF export", HEX.lav], ["Linalg IR, atalla-graph passes", HEX.green], ["C schedule of kernel calls", HEX.green]]
    .forEach(([t, f], i) => { box(s, X(i), yC, w, hC, t, { fill: f, fontSize: 10 }); if (i < 2) arrow(s, X(i) + w + 0.02, yC + hC / 2, g - 0.04); });
  s.addShape(pres.ShapeType.line, { x: X(2) + w + 0.03, y: yB + hB + 0.03, w: X(3) + 0.35 - (X(2) + w + 0.03), h: yC + 0.15 - (yB + hB + 0.03), flipV: true, line: { color: HEX.edge, width: 1.25, endArrowType: "triangle" }, objectName: "Arrow MLIR to AtallaCC" });
  legend(s, X(3) + 0.3, 4.1, [["ours", HEX.green], ["compiler team", HEX.yellow]], { itemW: 1.1, fontSize: 10 });
  legend(s, X(3) + 0.3, 4.38, [["simulator and RTL teams", HEX.pink], ["shared", HEX.blue]], { itemW: 1.6, fontSize: 10 });
}
{
  const s = content("Built: Harness Checks 7 Models vs PyTorch", "Robert, 45 s. One command builds a model, runs it and compares every layer with PyTorch; the run fails if the final output misses strict thresholds (cosine at least 0.999, relative error at most 0.02) or any packet breaks the RTL packet rules. Seed, settings and code versions are saved with each result. Fixes: a max-pool stride overflowed a 12-bit immediate and two GEMM layout bugs capped model size; with them fixed, AlexNetSmall passes at full size (scale 0.01 to 1.0). Backup slides: 26 (one run) and 33 (sizes). Table: graph path at baseline sizes (AlexNetSmall at scale 0.01; transformer blocks at 32 tokens, width 32), seed 42, functional simulator. Host fallback: ViT attention and GELU, GPT-2 GELU on the graph path only; on the ELF path GELU runs on Atalla. Larger sizes also pass: AlexNetSmall at full scale and a GPT-2 block at GPT-2 Small width (768); appendix. The same seven models also run as single ELFs on atalla-sim and on RTL (later slides).");
  tag(s, "functional");
  bullets(s, [
    "One command runs a model end to end",
    "Every layer is checked against PyTorch",
    "A run fails if the output misses strict thresholds or any packet breaks RTL rules",
    "Fixed max-pool and GEMM layout bugs: AlexNetSmall passes at full size",
  ], { w: 3.7, fontSize: 15 });
  table(s, ["Model", "Layers on Atalla", "Host", "Output cosine"],
    DATA.models.map((m) => [m.label, m.emulated, m.numpy, m.cos]),
    { x: 4.5, w: 5.0, colW: [1.9, 1.2, 0.7, 1.2], rowH: 0.34, fontSize: 12 });
  note(s, "Graph path, seed 42, baseline sizes. Larger sizes also pass: AlexNetSmall at full scale, GPT-2 block at width 768 (appendix).", 4.6);
}
{
  const s = content("Fixed: Our Packets Now Obey RTL Rules", [
    "Robert, 1.25 min. SAY: 'The RTL can issue only one scalar-ALU instruction per packet. Our old packer broke that rule in about 6% of packets; on the RTL the second instruction is silently dropped and the program hangs. We switched to the compiler team\'s packetizer and now audit every packet: zero violations. Legal programs run 2 to 3 times as many packets, but most of the extra are empty wait packets; removing them saves 12 to 13% of GEMM cycles, which supports the compiler team\'s no-NOP work.'",
    "BACKUP IF ASKED (do not read): A packet is one VLIW bundle: the instructions issued together in one cycle, one per execution slot. The RTL has one scalar ALU, so a packet may hold at most one scalar-ALU instruction. Our graph path used to pack its own programs with a legacy packer that ignored this: 6.0 to 6.6% of its rows held two or more scalar-ALU instructions (95 of 1,531 rows in basic). Those programs ran on the functional simulator, but on the RTL they fail: the execute crossbar sends both to the single EX1 unit, keeps the first and drops the rest, and the dropped instruction\'s destination stays marked busy, so the core hangs (or writes a wrong value if both target one register). We tested this in Verilator on RTL 40b7fcd9: addi.s x5 and addi.s x6 in one packet never halt; split over two packets they halt in 204 cycles. The rule is not stale: one of each scalar unit since the execute stage was written (Feb 2026), the RTL designer\'s packet checker allowed one ALU op per packet (Nov 2025), and the compiler team added the same rule in April. So the packet counts we reported before were too low.",
    "Fix: the graph path now uses the compiler team's packetizer, the same one the ELF path, atalla-sim and the RTL flow use; the legacy packer is opt-in and stamped not RTL-legal. Every image is audited and a violating row fails the strict gate: 0 violations in 33 runs.",
    "Bars: dynamic packets relative to the legacy program (the line at 1x). Legal programs execute 2.3 to 3.2x as many packets, but most of the difference is all-NOP stall rows, packets that only wait for an earlier result. Without them legal is 1.07 to 1.15x legacy, which is the real cost of the packing rule. On six GEMM programs on atalla-sim, removing stall rows cut cycles 11.8 to 13.2% with identical outputs. This is an independent measurement of what the compiler team's open PR #41 (no NOP packets) targets; our patch proposal has not been sent.",
    "The drawing is illustrative: slot names show the rule, not the exact slot layout.",
  ].join("\n\n"));
  tag(s, "functional");
  const sw = 0.78, sh = 0.3;
  const slot = (x, y, t, f, name) => { s.addShape(pres.ShapeType.rect, { x, y, w: sw - 0.04, h: sh, fill: { color: f }, line: { color: HEX.edge, width: 0.5 }, objectName: name }); text(s, t, x, y, sw - 0.04, sh, { fontSize: 9, align: "center", valign: "middle", color: HEX.ink, name: `${name} label` }); };
  text(s, "Old packet: RTL drops one op, then hangs", M, 1.15, 4.2, 0.25, { fontSize: 13, bold: true, color: C.text2, name: "Legacy head" });
  [["scalar ALU", HEX.pink], ["scalar ALU", HEX.pink], ["load/store", HEX.blue], ["vector", HEX.green]].forEach(([t, f], i) => slot(M + i * sw, 1.45, t, f, `Legacy slot ${i}`));
  text(s, "two scalar-ALU (EX1) ops; the RTL has one EX1 unit", M, 1.78, 4.2, 0.22, { fontSize: 9.5, italic: true, color: HEX.muted, name: "Legacy caption" });
  text(s, "Legal: split, plus stall rows", M, 2.1, 4.2, 0.25, { fontSize: 13, bold: true, color: C.text2, name: "Legal head" });
  [["scalar ALU", HEX.pink], ["load/store", HEX.blue], ["vector", HEX.green], ["nop", HEX.grey]].forEach(([t, f], i) => slot(M + i * sw, 2.4, t, f, `Legal A slot ${i}`));
  [["scalar ALU", HEX.pink], ["nop", HEX.grey], ["nop", HEX.grey], ["nop", HEX.grey]].forEach(([t, f], i) => slot(M + i * sw, 2.74, t, f, `Legal B slot ${i}`));
  [0, 1].forEach((r) => [0, 1, 2, 3].forEach((i) => slot(M + i * sw, 3.08 + r * 0.34, "nop", "FFFFFF", `Stall ${r} slot ${i}`)));
  text(s, "stall rows: all NOPs, waiting on a result", M + 4 * sw + 0.05, 3.1, 1.0, 0.6, { fontSize: 9, italic: true, color: HEX.muted, name: "Stall caption" });
  // Right: packets relative to legacy
  const rows = [["basic (MLP)", 1.09, 2.28], ["LayerNorm smoke", 1.07, 2.32], ["AlexNetSmall", 1.15, 3.23], ["ViT Micro", 1.11, 3.01], ["GPT-2 MLP", 1.12, 3.17], ["GPT-2 attention", 1.12, 3.06], ["GPT-2 block", 1.12, 3.12]];
  const rx = 4.85, lw = 1.25, scale = 0.95, ry = 1.45, rh = 0.36;
  text(s, "Packets executed, relative to legacy", rx, 1.15, 4.6, 0.25, { fontSize: 13, bold: true, color: C.text2, name: "Bars head" });
  rows.forEach(([lab, content, total], r) => {
    const yy = ry + r * rh;
    text(s, lab, rx, yy, lw - 0.08, rh * 0.7, { fontSize: 10, align: "right", valign: "middle", name: `Row ${lab}` });
    s.addShape(pres.ShapeType.rect, { x: rx + lw, y: yy, w: content * scale, h: rh * 0.7, fill: { color: HEX.b1 }, line: { color: "FFFFFF", width: 0.5 }, objectName: `${lab} content` });
    s.addShape(pres.ShapeType.rect, { x: rx + lw + content * scale, y: yy, w: (total - content) * scale, h: rh * 0.7, fill: { color: HEX.b6 }, line: { color: "FFFFFF", width: 0.5 }, objectName: `${lab} stall rows` });
    text(s, `${total.toFixed(2)}x`, rx + lw + total * scale + 0.05, yy, 0.5, rh * 0.7, { fontSize: 9.5, bold: true, valign: "middle", name: `Value ${lab}` });
  });
  s.addShape(pres.ShapeType.line, { x: rx + lw + scale, y: ry - 0.08, w: 0, h: rows.length * rh + 0.02, line: { color: HEX.ink, width: 1.25, dashType: "dash" }, objectName: "Legacy marker" });
  text(s, "legacy = 1x", rx + lw + scale - 0.4, ry + rows.length * rh - 0.04, 0.8, 0.2, { fontSize: 9, align: "center", color: HEX.ink, name: "Legacy marker label" });
  legend(s, rx + 0.3, ry + rows.length * rh + 0.2, [["packets with work", HEX.b1], ["all-NOP stall rows", HEX.b6]], { itemW: 1.4 });
  bullets(s, [
    "Graph path now uses the compiler's packetizer; every run audited, 0 violations",
    "Most extra packets are stall rows; removing them saved 12-13% of GEMM cycles",
  ], { x: M, y: 3.95, w: 4.2, h: 0.85, fontSize: 12, gap: 4 });
  note(s, "Dynamic packets on the functional simulator, graph path, seed 42. Stall-row saving measured on six GEMM programs on atalla-sim.", 4.9);
}

sec("Scheduling");
{
  const s = content("Built: Three Tile Schedules for GEMMs", "Robert, 1.25 min. We write a matrix multiply as rows x outputs x inputs. A linear layer on one input is one row and many columns: 1 x 512 x 512 is 16 tiles across, and each tile needs a different weight tile. A convolution is first unrolled so each output pixel is one row of its input patch (im2col): AlexNetSmall's first convolution becomes 1024 rows by 27 inputs, 32 tiles tall, all using the same weight tile. Three schedules: baseline reloads weights and input for every tile; double_buffer loads the next tile while the array computes the current one; weight_stationary loads a weight tile once and sweeps the input rows past it. These are tile-level orderings of DMA and compute across 32x32 tiles, not the compiler team's instruction-level software pipelining inside one kernel.");
  text(s, "Linear 1x512x512: wide, 16 tiles, new weights each", M, 1.1, 4.4, 0.25, { fontSize: 12, bold: true, color: C.text2, name: "Linear head" });
  for (let i = 0; i < 16; i++) s.addShape(pres.ShapeType.rect, { x: M + i * 0.2, y: 1.42, w: 0.2, h: 0.2, fill: { color: i === 0 ? HEX.green : HEX.blue }, line: { color: HEX.edge, width: 0.5 }, objectName: `Linear tile ${i}` });
  const cx = 5.2;
  text(s, "Conv 1024x1x27: tall, 32 tiles, same weights", cx, 1.1, 4.3, 0.25, { fontSize: 12, bold: true, color: C.text2, name: "Conv head" });
  for (let i = 0; i < 4; i++) s.addShape(pres.ShapeType.rect, { x: cx + 0.3 * 0 , y: 1.4 + i * 0.065, w: 0.2, h: 0.065, fill: { color: i === 0 ? HEX.green : HEX.blue }, line: { color: HEX.edge, width: 0.5 }, objectName: `Conv tile ${i}` });
  text(s, "unrolled patches (im2col), one tile column; drawn shortened", cx + 0.3, 1.4, 4.0, 0.26, { fontSize: 10, italic: true, color: HEX.muted, valign: "middle", name: "Conv caption" });
  const kinds = { W: ["wt", HEX.orange], A: ["in", HEX.blue], C: ["run", HEX.green], S: ["out", HEX.grey] };
  const bw = 0.52, bh = 0.3, x0 = 2.55;
  const blk = (x, y, k, name) => {
    s.addShape(pres.ShapeType.rect, { x, y, w: bw - 0.04, h: bh, fill: { color: kinds[k][1] }, line: { color: HEX.edge, width: 0.5 }, objectName: `${name} ${k}` });
    text(s, kinds[k][0], x, y, bw - 0.04, bh, { fontSize: 10, align: "center", valign: "middle", color: HEX.ink, name: `${name} ${k} label` });
  };
  [
    ["baseline", "Reload weights and input for every tile", [["W", "A", "C", "S", "W", "A", "C", "S"]], "Pays both loads every time"],
    ["double_buffer", "Load the next tile while this one runs", [["W", "A", "W", "A"], [null, null, "C", "S", "C", "S"]], "Wins when M is one tile (linear layers)"],
    ["weight_stationary", "Load weights once, sweep the inputs", [["W", "A", "C", "S", "A", "C", "S"]], "Wins when M spans tiles (convolutions)"],
  ].forEach(([name, what, lanes, when], r) => {
    const y = 1.85 + r * 0.85;
    text(s, name, M, y, 2.0, 0.28, { fontSize: 13, bold: true, color: C.text2, name: `Sched ${name}` });
    text(s, what, M, y + 0.28, 2.0, 0.5, { fontSize: 11, name: `Sched what ${name}` });
    lanes.forEach((lane, li) => lane.forEach((k, i) => { if (k) blk(x0 + i * bw, y + (lanes.length === 1 ? 0.15 : li * (bh + 0.04)), k, `${name} ${li}-${i}`); }));
    text(s, when, 6.85, y + 0.05, 2.65, 0.6, { fontSize: 12, valign: "middle", name: `Sched when ${name}` });
  });
  s.addShape(pres.ShapeType.line, { x: x0, y: 4.45, w: 4.2, h: 0, line: { color: HEX.edge, width: 1, endArrowType: "triangle" }, objectName: "Time axis" });
  text(s, "time (two tiles shown, not to scale)", x0, 4.48, 4.2, 0.22, { fontSize: 9.5, color: HEX.muted, name: "Time label" });
  legend(s, M, 4.85, [["load weights", HEX.orange], ["load input", HEX.blue], ["array computes", HEX.green], ["store output", HEX.grey]]);
}
{
  const s = content("Improved: 39% per GEMM, 32% on AlexNet", "Robert, 1.5 min. Each pair of bars is one matrix-multiply program on atalla-sim, output checked against NumPy; 7 of 46 measured shapes, labelled with the model layer they come from (rows x outputs x inputs). Starred shapes are AlexNetSmall at scale 0.125; conv1 is at the baseline scale 0.01; 128x32x32 is from a systematic sweep. Weight_stationary wins whenever the rows span more than one tile (15 to 39%); double_buffer wins on single-row-tile shapes (up to 13.7%). The selector we fitted to these runs is within 1% of the best on all 46 shapes; the rule it replaced (fewest bytes moved) was 8.8 to 31.8% slower on 18 of them. Right panel, whole models: we ran every layer program the graph compiler emits on atalla-sim, with and without the selector, and added the cycles. AlexNetSmall drops from 523,107 to 356,902 cycles (-31.8%), all outputs passing the strict check; the GEMM and convolution layers alone drop 33.6%, matching our earlier per-GEMM estimate. At our default 32 tokens the transformers change by only 0.3 to 2.6%, because every GEMM is one 32-row tile tall, so there is nothing for weight_stationary to reuse. The gain grows with sequence length: the same GPT-2 block at 128 tokens runs 10.7% fewer cycles (its GEMMs 23.7% fewer), and at 256 tokens 12.0% (GEMMs 27.5%); width 32, all strict pass. The non-GEMM layers (adds, layer norm, softmax, GELU) are about 55% of transformer cycles and the schedules do not touch them. Caveats if asked: each layer runs as its own program with data passed through the host; the graph path unrolls convolution patches on the host, so this AlexNetSmall total excludes the unrolling cost on slide 8; GELU and ViT attention run on host and are not counted. atalla-sim a7f2209, default machine config. Backup: slide 29.");
  tag(s, "cycle");
  const g = DATA.gemm_cycles;
  const cats = [["AlexNet fc1*", "1x512x512"], ["GPT-2 c_proj", "32x32x128"], ["GPT-2 attention", "32x32x32"], ["AlexNet conv4*", "64x32x288"], ["Sweep", "128x32x32"], ["AlexNet conv2*", "256x24x72"], ["AlexNet conv1", "1024x1x27"]];
  vbars(s, { x: M, y: TOP - 0.05, w: 5.9, h: 3.2, cats, series: g.schedules.map((name, i) => ({ name, values: g.values.map((r) => r[i]) })), colors: [HEX.b1, HEX.b2], max: 40, step: 10, unit: "%", labelMin: 5 });
  legend(s, M + 0.5, TOP + 3.2, [["double_buffer", HEX.b1], ["weight_stationary", HEX.b2]], { itemW: 1.6 });
  bullets(s, [
    "Tall (convolutions): up to 39% with weight_stationary",
    "Wide (linear): up to 14% with double_buffer",
    "Opt-in selector picks per shape: within 1% of best on 46 shapes",
  ], { x: 6.6, y: TOP - 0.05, w: 2.9, h: 1.9, fontSize: 13, gap: 6 });
  text(s, "Whole models, all layers", 6.6, 3.0, 2.9, 0.25, { fontSize: 12, bold: true, color: C.text2, name: "Whole head" });
  table(s, ["Model", "Cycles, auto", "vs baseline"], [["AlexNetSmall", "356,902", "-31.8%"], ["GPT-2 32 tok", "287,985", "-1.5%"], ["GPT-2 128 tok", "1,488,537", "-10.7%"], ["GPT-2 256 tok", "4,189,537", "-12.0%"]], { x: 6.6, y: 3.28, w: 2.9, colW: [1.2, 0.9, 0.8], rowH: 0.25, fontSize: 9.5 });
  note(s, "Bars: cycles saved vs baseline on atalla-sim; 7 of 46 shapes. * AlexNetSmall at scale 0.125. Whole models: every layer's program run on atalla-sim and summed; graph path (patch unrolling on host), seed 42, strict pass.", 4.78);
}

sec("Whole models");
{
  const s = content("Added Kernels: 7 Models Now Run on Sim", "Robert, 1.25 min. All seven models run as one ELF each on atalla-sim (we ported layer norm, softmax, GELU and run-time matmul kernels to the shared path to do it). Each bar is 100% of one model's cycles, split by operation. Convolution dominates only AlexNetSmall, the only convolutional model: 87% of its cycles are convolution layers, and 68% of all its cycles unroll input patches into rows on the scalar core (im2col) before each multiply. The systolic array is busy 1.2% of the time there. In the transformer models matrix multiply leads at 43 to 54%, then adds (19 to 26%, mostly bias adds), GELU where present (10 to 29%), layer norm (8 to 11%) and softmax (4 to 8%); the array is busy 8 to 9.5%. On the functional simulator the array instruction is only 1 to 3% of instructions while doing 73 to 97% of the arithmetic (appendix). atalla-sim 42245aa, 8 KB cold instruction cache, seed 42; transformer kernels on our branch feat/transformer-blocks.");
  tag(s, "cycle");
  const pm = DATA.per_model;
  hbarStack(s, { x: M, y: TOP, w: 5.9, rowH: 0.4, labelW: 1.45, labels: pm.models.map((m) => m.label), series: pm.kinds.map(([name, k]) => ({ name, values: pm.models.map((m) => m.shares[k] || 0) })), colors: pm.kinds.map((k) => k[2]) });
  legend(s, M + 0.2, TOP + 2.9, pm.kinds.slice(0, 4).map((k) => [k[0], k[2]]), { itemW: 1.15 });
  legend(s, M + 0.2, TOP + 3.15, pm.kinds.slice(4).map((k) => [k[0], k[2]]), { itemW: 1.15 });
  bullets(s, pm.bullets, { x: 6.6, w: 2.9, h: 3.2, fontSize: 14 });
  note(s, pm.note);
}
{
  const s = content("Ran RTL Ourselves; Explained the Sim Gap", [
    "Robert, 1.25 min. SAY: 'We set up RTL runs ourselves and reproduced Integration\'s AlexNet cycle counts exactly. The RTL takes 10 to 30% more cycles than the simulator on every model, about one extra cycle per packet. The cause: the RTL register files moved to SRAM in October, and the simulator still models the old ones. We confirmed it on the RTL itself, and our simulator patch brings the gap to 7% or less.'",
    "BACKUP IF ASKED (do not read): Integration listed 'characterise the cycle discrepancies between the simulator and the RTL' as open; this is that.",
    "How we ran it: the RTL is FA26_integration_memory at 40b7fcd9, the commit behind Integration's AlexNet README; the branch tip 5aa52527 (11/29) only adds include guards and debug hooks and gives identical counts. Flow: ELF, then elf2mem.py (adds the 2-packet boot stub), .hex, then the repo's run_system_verilator.sh builds system_tb in Verilator, which runs to 'Halted and flushed after N cycles' and dumps DRAM. Two notes: the script says Verilator 5.020 but this RTL needs 5.028 or later (default values on input ports); and the committed behavioural DDR model is 64 KB, too small for compiler ELFs, so we built with 4 MB (timing unchanged on the kernels). We reproduced the README counts exactly (6,058,305 and 9,703,180) and ran 14 more programs.",
    "What we found (grey bars): RTL is slower on every program: 10 to 22% on the transformer ELFs, 30% on AlexNetSmall, about one extra cycle per issued packet. Memory traffic matches line for line, so it is core timing.",
    "Cause: since 10/29 the RTL register files are SRAM (USE_SRAM=1 in reggie.sv); each packet that reads registers waits one SRAM read after its operands are ready. atalla-sim still models the old flip-flop register file. Confirmed on RTL: rebuilding with the old register file gives byte-identical outputs and cuts the GPT-2 attention gap from 9.7% to 0.4% and AlexNetSmall's by 68%. Adding the same read to atalla-sim (our patch, not upstream; blue bars) leaves 7% or less on the models (-0.5 to +7.0%; this column also uses the RTL's D$ latency 2 and LSU depth 8). AlexNet is worst because it is 95% scalar work and almost never waits on memory.",
    "Consistency, which Hassan asked about: the RTL-to-sim ratio is 1.17 to 1.23 on six of the eight kernels; softmax and layernorm are near 1.0 because atalla-sim over-charges some vector packets, which offsets the register-file cost. These numbers use near-free memory on both sides, so they are core timing; with the Micron DDR4 model that Integration's Questa runs use, memory dominates kernel cycles (appendix table), and Integration's earlier kernel table recorded end timestamps, not durations. Their 1% layer-norm miss shows up here too: p3_layernorm fails its golden check on RTL and every model with a layer norm stops being bit-exact at that layer.",
  ].join("\n\n"));
  tag(s, "rtl");
  const pick = RTL.filter((r) => ["basic (MLP)", "LayerNorm smoke", "GPT-2 MLP", "GPT-2 attention", "GPT-2 block", "ViT Micro", "AlexNetSmall, random"].includes(r[0]));
  const lab = { "basic (MLP)": ["basic", "MLP"], "LayerNorm smoke": ["LayerNorm", "smoke"], "GPT-2 MLP": ["GPT-2", "MLP"], "GPT-2 attention": ["GPT-2", "attention"], "GPT-2 block": ["GPT-2", "block"], "ViT Micro": ["ViT", "Micro"], "AlexNetSmall, random": ["AlexNet", "Small"] };
  text(s, "Extra RTL cycles over the simulator, same ELF", M, TOP - 0.1, 5.9, 0.25, { fontSize: 12, bold: true, color: C.text2, name: "Gap head" });
  vbars(s, { x: M, y: TOP + 0.2, w: 5.9, h: 3.0, cats: pick.map((r) => lab[r[0]]), series: [{ name: "atalla-sim as is", values: pick.map((r) => r[3]) }, { name: "with register-file read", values: pick.map((r) => r[4]) }], colors: [HEX.b3, HEX.b1], max: 35, step: 10, unit: "%", fmt: pct });
  legend(s, M + 0.4, TOP + 3.2, [["atalla-sim as is", HEX.b3]], { itemW: 1.3 });
  legend(s, M + 2.0, TOP + 3.2, [["atalla-sim + SRAM register-file read (our patch)", HEX.b1]], { itemW: 3.6 });
  bullets(s, [
    "Set up RTL runs: 16 programs, Integration's counts reproduced exactly",
    "Found the cause: RTL register files moved to SRAM, the simulator models the old ones",
    "Confirmed on RTL: old register file, same outputs, gap mostly gone",
    "Our sim patch: gap from 10-30% down to 7% or less",
  ], { x: 6.6, y: TOP - 0.1, w: 2.9, h: 3.5, fontSize: 12.5, gap: 6 });
  note(s, "RTL FA26_integration_memory 40b7fcd9 (tip 5aa52527 identical), Verilator 5.028, 1-cycle behavioural DDR. atalla-sim a7f2209 default. All 16 programs in the appendix.", 4.85);
}
{
  const s = content("What We Fixed and Who It Helps", "Robert, 45 s. SAY: 'Each row is something we changed, what it bought, and where it stands. The packet audit and the selector are in our compiler now; the kernels and the simulator patch go to the other teams next.' Then hand off: 'The selector and these checks live in a one-pass PyTorch compiler. Vihaan will show the MLIR compiler we are moving them into.' BACKUP IF ASKED (do not read): Packets: compiler team's packetizer plus an audit of every packet; 0 violations in 33 runs. Selector: opt-in 'auto' schedule, within 1% of the best on all 46 measured shapes (fitted on those shapes); AlexNetSmall runs 29% fewer packets. Kernels: layer norm, softmax, GELU and run-time matmul for the shared ELF path; they let the five transformer models run as single ELFs on atalla-sim and RTL; on our branch, to be upstreamed to atalla-kernels. Bugs: max-pool stride overflowed a 12-bit immediate; two GEMM layout defects (partial tiles reading past their operand, operands overlapping the vector-spill area); fixed with regression tests, AlexNetSmall passes at full size. Simulator: our register-file patch (plus the RTL's D$ latency and LSU depth) brings atalla-sim from 10-30% to -0.5 to +7.0% of the RTL on the models; we will offer it to the simulator team. reggie.sv grants one read per bank per cycle, which also supports the compiler team's bank-aware register allocation. Stall rows: removing them saved 11.8-13.2% of cycles on six GEMM programs; independent evidence for the compiler team's PR #41, not yet shared. Backup slides: 31 (what verification caught), 29 (whole-model schedules).");
  table(s, ["What we did", "What it bought", "Status"], [
    ["Compiler's packetizer, plus an audit of every packet", "0 RTL-rule violations in 33 runs", "In use"],
    ["Schedule selector: picks per GEMM shape", "Within 1% of best on 46 shapes; AlexNetSmall -32% cycles", "In our compiler (opt-in)"],
    ["Transformer kernels for the shared ELF path", "5 transformer models run on atalla-sim and RTL", "Our branch; to upstream"],
    ["Fixed max-pool and GEMM layout bugs", "AlexNetSmall passes at full size", "Merged, with tests"],
    ["SRAM register-file patch for atalla-sim", "Sim gap to RTL: 10-30% down to 7% or less", "To offer simulator team"],
    ["Measured NOP-only stall rows", "Removing them: 12-13% fewer GEMM cycles", "Evidence for compiler PR #41"],
  ], { colW: [3.4, 3.4, 2.2], rowH: 0.5, fontSize: 12 });
}

sec("MLIR graph compiler");
{
  const s = content("Why Rebuild the Graph Compiler on MLIR", "VIHAAN, 1 min. The current graph compiler works (it produced every result so far) but it is one PyTorch-specific pass: adding a schedule like the ones Robert showed means editing kernel emitters by hand. The Training team built backpropagation on its per-node validation mode, so the MLIR path keeps a per-node check. MLIR gives a standard input form (Linalg) that PyTorch, JAX and TensorFlow can all export, and a pass framework where a schedule is one more pass. Walk the pipeline: Linalg in; normalize rewrites operations into supported patterns and bufferize turns values into memory buffers; kernel selection maps each operation to a runtime kernel call; the memory planner gives every buffer a fixed address and reuses dead space; the output is a C schedule of kernel calls compiled by AtallaCC.");
  const names = [["PyTorch / JAX / TF", HEX.lav], ["Linalg IR", HEX.blue], ["Normalize + bufferize", HEX.green], ["Select kernels", HEX.green], ["Plan memory", HEX.green], ["C schedule", HEX.yellow]];
  const w = 1.28, gap = 0.264, y = 1.2, h = 0.7;
  names.forEach(([n, f], i) => {
    const x = M + i * (w + gap);
    box(s, x, y, w, h, n, { fill: f, fontSize: 12 });
    if (i < names.length - 1) arrow(s, x + w + 0.03, y + h / 2, gap - 0.06);
  });
  text(s, "Today: one-pass FX compiler", M, 2.2, 4.2, 0.3, { fontSize: 16, bold: true, color: C.text2, name: "Today head" });
  bullets(s, ["PyTorch only", "Lowering, layout and scheduling tangled together", "Each new schedule hand-edited into kernel emitters"], { x: M, y: 2.6, w: 4.2, h: 2.0, fontSize: 14, gap: 6 });
  text(s, "MLIR compiler", M + 4.7, 2.2, 4.3, 0.3, { fontSize: 16, bold: true, color: C.text2, name: "Goal head" });
  bullets(s, ["One input form, three front ends", "Small, separate, inspectable passes", "Emits kernel calls: links scalar or accelerator kernels", "Keeps a per-node check (Training relies on it)"], { x: M + 4.7, y: 2.6, w: 4.3, h: 2.0, fontSize: 14, gap: 6 });
}
{
  const s = content("Linalg IR", "VIHAAN, 1 min. Linalg is MLIR's structured form for tensor computation. Named operations like matmul keep the high-level structure; tensor types carry shapes and element precision; generic operations keep explicit indexing and the scalar arithmetic. Each Linalg operation maps one to one onto a kernel we call.");
  bullets(s, ["MLIR's structured IR for tensor computation"], { y: 1.15, h: 0.4, fontSize: 16 });
  text(s, "Example: first MLP layer", M, 1.65, 4.6, 0.3, { fontSize: 15, bold: true, color: C.text2, name: "Example head" });
  text(s, "H = ReLU(XW + b)    X: 2x4   W: 4x8   b: 8   H: 2x8", M, 1.98, 4.8, 0.3, { fontSize: 12, name: "Example shapes" });
  code(s, ["%mm = linalg.matmul", "  ins(%x, %w : tensor<2x4xbf16>,", "               tensor<4x8xbf16>)", "  outs(%zero : tensor<2x8xbf16>)", "  -> tensor<2x8xbf16>"], M, 2.35, 4.7, 1.6, { name: "Linalg code", fontSize: 11 });
  text(s, "Why Linalg", 5.6, 1.65, 3.9, 0.3, { fontSize: 15, bold: true, color: C.text2, name: "Why head" });
  bullets(s, ["Named ops (e.g. matmul) keep high-level structure", "Types encode tensor shapes and element precision", "Generic ops keep explicit indexing and scalar arithmetic", "Each Linalg operation maps 1-to-1 to a kernel"], { x: 5.6, y: 2.0, w: 3.9, h: 2.8, fontSize: 14, gap: 8 });
}
{
  const s = content("How Tensor Operations Become C", "VIHAAN, 1 min. Same example. Normalize transposes fixed weights before execution and reads bias values directly instead of creating repeated copies, which reduces execution work. Bufferize represents inputs and results as arrays in memory, sharing arrays to avoid unnecessary copies, using existing MLIR tools. Then we choose the kernel for each operation and assign memory so temporary results reuse space. Emit C generates the call sequence plus the headers and memory image needed to compile and run the model.");
  const steps = [
    ["Normalize", "Transpose fixed weights ahead of time; read bias directly instead of copying it"],
    ["Bufferize", "Inputs and results become arrays in memory, shared to avoid copies (standard MLIR passes)"],
    ["Select kernels, plan storage", "Pick the kernel for each operation; temporaries reuse space"],
    ["Emit C", "Kernel calls in order, plus headers and the memory image"],
  ];
  steps.forEach(([h, b], i) => {
    const y = 1.15 + i * 0.88;
    text(s, h, M, y, 4.9, 0.28, { fontSize: 14, bold: true, color: C.text2, name: `Step ${h}` });
    text(s, b, M, y + 0.3, 4.9, 0.5, { fontSize: 12, name: `Step body ${h}` });
  });
  text(s, "Generated C for H = ReLU(XW + b)", 5.7, 1.15, 3.8, 0.3, { fontSize: 14, bold: true, color: C.text2, name: "C head" });
  code(s, ["atalla_matmul(", "    arena, &x, &w, &h);", "atalla_bias_add(", "    arena, &h, &b, &h);", "atalla_relu(arena, &h, &h,", "    ATALLA_RELU_SELECT);"], 5.7, 1.5, 3.8, 2.0, { name: "C code", fontSize: 11 });
}
{
  const s = content("Built: MLIR Compiler Runs Small Models", "VIHAAN, 1.25 min. All rows are real compiler output (atalla-graph --emit=c) linked into one program and run on atalla-sim, measured 2026-11-30: atalla-sim 42245aa, AtallaCC 4830deaa, atalla-kernels 760e389, one run each. Scalar kernels are the runtime's plain C loops (the 'naive kernels'); accelerator kernels means matmul calls the shared atalla-kernels, which use the systolic array (branch robert/accel-kernels on top of cleanup/atallac-backend). Outputs are bit-exact against the compiler's golden values for the two small MLPs and within tolerance of PyTorch for the 32-wide one. AlexNet: the generated schedule (46 kernel calls) compiles to Atalla assembly and the full binary matches the reference after every kernel call on the host (0 mismatches over 61 million elements); not yet run on a simulator. Known defect: the default runtime (scalar kernels plus the vector add) gives wrong results on atalla-sim (31 of 32 outputs on ReLU plus add) while passing on the functional simulator. 10 of 105 Linalg operations have a lowering route. Final kernels are to come from the compiler and kernel teams.");
  tag(s, "cycle");
  table(s, ["Model", "Exported from", "Scalar kernels", "Accelerator kernels", "Fewer cycles"], [
    ["MLP, 4-8-3", "PyTorch (Linalg)", "250,997", "30,499", { text: "8.2x", options: { bold: true } }],
    ["MLP, 4-8-3", "JAX (StableHLO)", "252,245", "30,497", { text: "8.3x", options: { bold: true } }],
    ["ReLU + add, 32 wide", "StableHLO", "111,766", "5,103", { text: "21.9x", options: { bold: true } }],
    ["MLP, three 32x32 layers", "StableHLO", "5,101,821", "53,766", { text: "94.9x", options: { bold: true } }],
  ], { colW: [2.4, 1.9, 1.5, 1.9, 1.3], rowH: 0.38, fontSize: 13 });
  bullets(s, [
    "Compiler output runs end to end and matches the reference",
    "AlexNet: generated schedule compiles and matches after every kernel call (host); not yet on a simulator",
    "10 of 105 Linalg operations lowered so far",
  ], { y: 3.35, h: 1.35, fontSize: 14, gap: 6 });
  note(s, "Cycles on atalla-sim, real compiler output, one run each.");
}

sec("Wrap-up");
{
  const s = content("Current Limitations", "Vihaan, 45 s. Be direct; Robert takes follow-up questions on the cycle and RTL lines. Cycles: atalla-sim undercounts the RTL by 10 to 30%; we found the cause and have a patch, but it is not upstream, and up to 7% remains on the models (store transfers and end-of-program flush on RTL); one line: the RTL register files moved to SRAM and the simulator models the old ones. Our RTL numbers use a 1-cycle DDR model; with real DDR4 timing, memory dominates kernel cycles (appendix). Sizes: full-scale AlexNetSmall and a GPT-2 block at width 768 pass on the functional simulator only. Schedules: model cycles are the sum of every layer program on atalla-sim (AlexNetSmall -31.8%); not yet one program per model, and the graph path unrolls convolution patches on the host, so the patch-unrolling cost on slide 8 is not in that total. Configurations: one attention head, 32x32 images, random weights except the trained AlexNetSmall. MLIR: 10 of 105 operations lowered; the default runtime is correct on the functional simulator but not yet on atalla-sim (Vihaan).");
  bullets(s, [
    "Simulator undercounts RTL by 10-30%: cause found, fix not yet upstream",
    "RTL runs use a 1-cycle memory model; real DDR not modelled",
    "Large models verified on the functional simulator only",
    "Model cycles are per-layer programs summed; patch unrolling on host",
    "Small configurations: one attention head, 32x32 images, mostly random weights",
    "MLIR compiler: small models end to end; 10 of 105 operations lowered",
  ], { fontSize: 17, gap: 8 });
}
{
  const s = content("Future Work and Timeline", "Vihaan, 45 s. Spring plan is a proposal; owners are on the slide. Exit criteria: atalla-sim within 5% of RTL on the seven model ELFs; AlexNetSmall whole-model cycles reduced by scheduling the patch unrolling; one whole model compiled by the MLIR path and run on atalla-sim. December: upstream the transformer kernels and offer the register-file patch to the simulator team. Terms: re-rank schedules means re-run the schedule comparison on the corrected simulator; patch unrolling (im2col) is 68% of AlexNetSmall cycles.");
  const steps = [
    ["Sep-Oct", "Harness, baselines, schedules (Robert). MLIR backend (Vihaan).", "done"],
    ["Nov-Dec", "Cycles for 7 models; RTL runs and gap cause; MLIR compiles models.", "now"],
    ["Jan-Feb", "Simulator within 5% of RTL; re-rank schedules on it (Robert).", "next"],
    ["Feb-Mar", "Schedule whole models: cut the patch-unrolling cost (Robert).", "next"],
    ["Mar-Apr", "More models through the MLIR compiler (Vihaan).", "next"],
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
  const s = content("Conclusion: Proposal vs Delivered", "Vihaan, 45 s. Read the status column. Harness and model set are done; scheduling is partly done (per multiply, with the selector in the compiler, not yet whole-model cycles); the MLIR redesign runs its first models, and its accelerator kernels cut cycles 8 to 95x over scalar code; cycle-accurate simulation was listed as future work in the proposal and is done for all seven models, and we now run the RTL too. Say 'listed as future work in our proposal; we did it this semester.' Close: time on Atalla goes to preparing data, not to the array (68% of AlexNetSmall cycles unroll patches; the array is busy 1-9% of cycles), so that is where the spring work goes.");
  const bold = (t) => ({ text: t, options: { bold: true } });
  table(s, ["We proposed", "Delivered", "Status"], [
    ["Benchmarking harness with fixed baselines", "One command, 7 models checked against PyTorch, every packet audited", bold("Done")],
    ["Model set: AlexNet, ViT, GPT-2 blocks", "7 models pass; full-scale AlexNetSmall, GPT-2 width 768 (functional sim)", bold("Done")],
    ["Scheduling strategies vs baseline", "Up to 39% per GEMM; AlexNetSmall -32%, GPT-2 at 256 tokens -12%", bold("Partial")],
    ["Graph compiler redesigned on MLIR", "Small models end to end; accelerator kernels 8-95x fewer cycles than scalar", bold("Partial")],
    ["Cycle-accurate runs (proposal: future work)", "7 models on atalla-sim and RTL; main gap cause confirmed", bold("Done early")],
  ], { colW: [3.0, 4.6, 1.4], rowH: 0.55, fontSize: 13 });
  note(s, "Main lesson: time goes to preparing data for the array, not to the array itself.", 4.6);
}
{
  const s = pres.addSlide({ masterName: "CLOSING", sectionTitle: section });
  s.addText("Questions?", { placeholder: "title" });
  s.addNotes("Robert answers questions on slides 4-10 and the cycle and RTL lines of Limitations; Vihaan answers MLIR questions. Backup slides: 19-21 RTL, 27-29 schedules, 31 verification, 32 packets, 33 sizes, 25 progress.");
  s.addText("Robert Zhang, Vihaan Chinthakindi", { placeholder: "body" });
}

// ================================================================ APPENDIX
sec("Appendix");
{
  const s = content("RTL vs simulator, all 16 programs (appendix)", "RTL: FA26_integration_memory 40b7fcd9, Verilator 5.028 in Docker, behavioural DDR resized to 4 MB, +axi_lat=1. Sim: atalla-sim a7f2209 default (16 KB I$, per-row scratchpad order, fixed 6-cycle DRAM). 'With RF read' adds our opt-in model of the SRAM register-file read plus D$ read latency 2 and LSU depth 8. Kernels keep +5 to +12% after it: the RTL moves one whole 64-byte line per scratchpad row and waits for each write, and its end-of-program flush is about 65 cycles longer, which matters only on short programs. p7 softmax looked close only because two errors cancel: the sim over-charges vector reductions. Logs and scripts: sem-close/rtl-run.");
  tag(s, "rtl");
  table(s, ["Program", "RTL cycles", "atalla-sim", "RTL over sim", "Over sim with RF read", "Correct on RTL"],
    RTL.map((r) => [r[0], n0(r[1]), n0(r[2]), pct(r[3]), pct(r[4]), r[5]]),
    { y: 1.05, colW: [1.9, 1.15, 1.15, 1.05, 1.45, 2.3], rowH: 0.215, fontSize: 8.5 });
}
{
  const s = content("How we ran the RTL (appendix)", "Commands are in sem-close/rtl-run/run_rtl.sh. The tip's new SYSTEM_TB_DEBUG trace include does not compile on Verilator 5.028 or 5.040, so the tip runs were built without it. The unmerged FA26_icache_sram branch (e3f83310) also gives identical counts on the kernels and small ELFs. The old-register-file rebuild needed only reg_file #(.USE_SRAM(0)) on the scalar file; the all-legacy variant is not a supported configuration and hangs on four programs, so only its finished runs are used.");
  bullets(s, [
    "RTL: SoCET atalla, FA26_integration_memory @ 40b7fcd9 (commit behind the AlexNet README); tip 5aa52527 and the icache-SRAM branch give identical counts",
    "Flow: ELF, elf2mem.py (2-packet boot stub), .hex, run_system_verilator.sh, system_tb to 'Halted and flushed after N cycles', DRAM dump, Integration's checkers",
    "Verilator 5.028 in Docker: the script says 5.020, but 5.020-5.026 reject default values on input ports",
    "Behavioural DDR model resized 64 KB to 4 MB for compiler ELFs; kernel cycle counts unchanged",
    "Wall time: about 2 s per kernel, 12-54 s per small model, 18-27 min per AlexNet",
  ], { fontSize: 14, gap: 8 });
}
{
  const s = content("Kernel cycles by memory model (appendix)", "Robert, if asked. Kernel cycle counts depend mostly on the DRAM model. Our RTL column is Verilator with the behavioural DDR model at 1-cycle latency, so it isolates core timing; compare it with atalla-sim at fixed latency. Integration's Questa runs use the Micron DDR4 model; compare those with atalla-sim's ramulator configs. ddr_cntrl DDR4-1333 is the command the simulator team posted (tCK 1500 ps, clock ratio 4/3, 8 KB I$, pad order). Integration's earlier kernel table recorded end timestamps rather than durations (Integration, Discord 11/30), so we do not compare against it. All runs use the committed kernel images in the RTL repo (tb/unit/memory/axi_adapters/system_prog/kernels/images), which may predate the newer linalg kernels.");
  tag(s, "cycle");
  const MEM = [["Add", 734, 619, 1583, 4824], ["Maxpool", 1756, 1433, 3579, 10246], ["Layernorm", 1607, 1586, 5333, 17606], ["Conv", 1317, 1113, 2875, 8549], ["GEMM", 7567, 6302, 9447, 19853], ["ReLU", 839, 709, 1711, 4674], ["Softmax", 1200, 1193, 2616, 6936], ["GELU", 1594, 1358, 3470, 9738]];
  table(s, ["Kernel", "RTL, 1-cycle DDR", "sim, fixed 6-cycle", "sim, DDR4-1600", "sim, DDR4-1333 ctrl"], MEM.map((r) => [r[0], n0(r[1]), n0(r[2]), n0(r[3]), n0(r[4])]), { colW: [1.6, 1.85, 1.85, 1.85, 1.85], rowH: 0.34, fontSize: 12 });
  note(s, "atalla-sim a7f2209 (1.4.0), ramulator 2 with --axi. RTL FA26_integration_memory 40b7fcd9, Verilator 5.028.", 4.85);
}
{
  const s = content("Three places to run a program (appendix)", "The functional simulator executes instructions with no notion of time; the cycle simulator (atalla-sim, from the simulator team) models the pipeline, caches and memory latency; RTL is the hardware design itself, simulated in Verilator.");
  const b = (t) => ({ text: t, options: { bold: true } });
  table(s, ["", "Functional simulator", "atalla-sim", "RTL (Verilator)"], [
    [b("Models"), "What each instruction does; no timing", "Pipeline, caches, memory latency", "The hardware design"],
    [b("Gives"), "Correctness, packet counts, bytes", "Cycles, stalls, unit busy time", "Cycles, DRAM dump"],
    [b("Speed"), "Seconds to minutes per model", "Minutes to hours", "Seconds to 27 min"],
    [b("We use it for"), "Checking every layer of 7 models", "Schedules, whole-model cycles", "Ground truth for the simulator"],
  ], { colW: [1.5, 2.6, 2.4, 2.5], rowH: 0.55, fontSize: 12 });
}
{
  const s = content("What a model looks like to Atalla (appendix)", "Each box is one operation in the PyTorch graph; the compiler maps each to a kernel. Green runs on Atalla, orange falls back to host NumPy on the graph path (GELU by default), grey is layout only.");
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
  legend(s, 6.55, 1.5, [["on Atalla", G]], { fontSize: 10 });
  legend(s, 6.55, 1.8, [["host fallback (graph path)", O]], { itemW: 2.0, fontSize: 10 });
}
{
  const s = content("Where the instructions go (appendix)", "Each bar is 100% of the instructions the functional simulator executed for one model. The systolic array does most of the arithmetic (73 to 97% of floating-point operations are matrix multiply) with only 1 to 3% of the instructions.");
  tag(s, "functional");
  const labels = DATA.models.map((m) => m.label);
  const defs = [["Scalar ALU", "scalar_alu", HEX.b1], ["Scalar memory", "memory_scalar", HEX.b2], ["Branch", "branch", HEX.b3], ["Vector", "vector", HEX.b5], ["Systolic array", "gemm", HEX.b4], ["Other", "other", HEX.b6]];
  hbarStack(s, { x: M, y: TOP, w: 5.8, rowH: 0.4, labelW: 1.45, labels, series: defs.map(([name, k]) => ({ name, values: DATA.models.map((m) => m.mix[k]) })), colors: defs.map((d) => d[2]) });
  legend(s, M + 0.3, TOP + 2.9, defs.slice(0, 3).map((d) => [d[0], d[2]]), { itemW: 1.3 });
  legend(s, M + 0.3, TOP + 3.15, defs.slice(3).map((d) => [d[0], d[2]]), { itemW: 1.3 });
  bullets(s, ["The systolic array is 1-3% of instructions", "It does 73-97% of the arithmetic", "So we optimise data movement, not the array"], { x: 6.6, w: 2.9, h: 2.8, fontSize: 16 });
  note(s, "Share of executed instructions per model, functional simulator, graph path.");
}
{
  const s = content("Progress against our proposal (appendix)", "Status doc: 14 of 24 detailed requirements delivered, 5 partial, 5 not, with the final integration branch merged.");
  table(s, ["What we proposed", "Status", "Main limit"], [
    ["Benchmarking harness with fixed baselines", "Done", "Per-layer numbers are simulator counts"],
    ["Model set: AlexNet, ViT Micro, GPT-2 blocks", "Done: 7 models match PyTorch", "Large sizes on one simulator only"],
    ["Scheduling strategies vs the baseline", "Partial: up to 39% fewer cycles per multiply", "Not yet whole-model cycles"],
    ["Graph compiler redesigned around MLIR", "Partial: small models end to end", "10 of 105 operations"],
    ["Cycle-accurate simulation (listed as future work)", "Done early: 7 models, plus RTL runs", "Sim 10-30% under RTL; cause found"],
  ], { colW: [3.6, 2.8, 2.6], rowH: 0.5, fontSize: 13 });
}
{
  const s = content("Harness: output of one run (appendix)", "Real output from one run of the GPT-2 block, trimmed. Strict thresholds: cosine at least 0.999, relative error at most 0.02 on the final output, and zero packets that break the RTL packet rules.");
  bullets(s, ["One command runs a model end to end", "Every layer is checked against PyTorch", "A run fails if the output misses strict accuracy thresholds", "Seed, settings and code versions are saved with each result"], { w: 3.9, fontSize: 16 });
  code(s, ["$ run_benchmark.py --model gpt2_block", " [matmul_7] -> emulator  cos=0.999977", " [gelu]     -> NumPy     cos=0.999984", " [add_2]    -> emulator  cos=0.999996", " Nodes: 21 emulated, 1 numpy", " Packets: 6524 rows, 0 violate RTL rules", " cos=0.999996  rel_l2=0.002945", " PASS (strict, legal packets)"], 4.6, TOP, 4.9, 2.3, { name: "Terminal" });
}
if (P.how_measured) {
  const s = content("How we measured GEMMs (appendix)", P.how_measured.notes || "");
  bullets(s, P.how_measured.bullets, { fontSize: 15 });
}
if (P.shape_map) {
  const s = content("Where each GEMM shape appears (appendix)", P.shape_map.notes || "");
  table(s, P.shape_map.header, P.shape_map.rows, { colW: P.shape_map.colW, rowH: 0.36, fontSize: 12 });
  if (P.shape_map.note) note(s, P.shape_map.note, 4.85);
}
{
  const s = content("Schedule results on whole models (appendix)", "Every layer program the graph compiler emits, run on atalla-sim a7f2209 (default config) with the baseline schedule and with auto, cycles summed. All 14 runs pass the strict gate with compiler-packetized, audited packets; seed 42, AlexNetSmall at scale 0.01. A verifier re-ran all 42 AlexNetSmall layer programs and matched every count. Executed packets are from the functional simulator. Non-GEMM layers are byte-identical between schedules. Not counted: work done on the host (patch unrolling for convolutions, GELU, ViT attention) and data movement between layers.");
  tag(s, "cycle");
  const WM = [["AlexNetSmall", 523107, 356902, "-29.2%"], ["GPT-2 block, 256 tokens", 4762851, 4189537, ""], ["GPT-2 block, 128 tokens", 1666567, 1488537, ""], ["GPT-2 MLP", 141696, 137945, ""], ["basic (MLP)", 20979, 20487, "-2.7%"], ["LayerNorm smoke", 8440, 8276, ""], ["GPT-2 block", 292240, 287985, "-0.7%"], ["ViT Micro", 220815, 219036, ""], ["GPT-2 attention", 150544, 150040, "-0.4%"]];
  table(s, ["Model", "Cycles, baseline", "Cycles, auto", "Cycles", "Executed packets"],
    WM.map((r) => [r[0], n0(r[1]), n0(r[2]), { text: pct(100 * (r[2] - r[1]) / r[1]), options: { bold: true } }, r[3] || "-"]),
    { colW: [2.2, 1.8, 1.8, 1.5, 1.7], rowH: 0.32, fontSize: 11 });
  note(s, "Default sizes are 32 tokens; the 128- and 256-token GPT-2 blocks (width 32) show the gain growing with sequence length. Sum of per-layer programs on atalla-sim (cold caches per layer). Graph path: convolution patches are unrolled on the host, so AlexNetSmall here excludes that cost (slide 8).", 4.7);
}
{
  const s = content("Cycles for all seven models (appendix)", "All built as one ELF per model through atalla-inference with atalla-kernels. The three attention models miss one intermediate layer, the raw attention scores, by 21 to 32 of 1,024 elements; the kernel is exact given the simulator's own inputs. Thresholds unchanged.");
  tag(s, "cycle");
  table(s, ["Model", "Cycles", "Layers in tolerance"], DATA.elf_cycles, { colW: [2.4, 1.6, 1.8], w: 5.8, rowH: 0.36, fontSize: 12 });
  stat(s, 6.7, 1.15, 2.8, "7 of 7", "final outputs match PyTorch");
  note(s, "atalla-sim 42245aa, 8 KB cold icache, fixed 6-cycle DRAM, -O2, seed 42. AlexNetSmall at scale 0.01. Transformer kernels are on our branch.", 4.55);
}
{
  const s = content("What verification caught (appendix)", "Max-pool: the stride 2048 was emitted as a signed 12-bit immediate and executed as -2048.");
  table(s, ["Finding", "Effect", "State"], [...DATA.findings, ["RTL register files run in SRAM; sim models the old ones", "Sim 10-30% under RTL", "Cause confirmed on RTL; sim patch drafted"], ["RTL testbench DDR model is 64 KB", "Compiler ELFs wrap memory", "Built with 4 MB; to report to Integration"]], { colW: [3.1, 3.0, 2.9], rowH: 0.5, fontSize: 11 });
}
if (P.packets) {
  const s = content("RTL-legal packets, all models (appendix)", P.packets.notes || "");
  tag(s, "functional");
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
    ["Robert Zhang", "Benchmark harness, baselines, workbench UI, GEMM schedule study, GPT-2 blocks, transformer kernels on the ELF path, RTL runs and gap diagnosis"],
    ["Vihaan Chinthakindi", "MLIR graph compiler (ITaP atalla-graph): Linalg lowering, kernel selection, memory planner"],
    ["Other teams", "Rafael Pinheiro: linalg kernels. Peter KG: backprop in the graph compiler. Seth Baird: atalla-inference"],
  ], { colW: [2.3, 6.7], rowH: 0.7, fontSize: 13 });
}
{
  const s = content("Verified compatible set (appendix)", "Checked 2026-11-29/30. The AlexNetSmall ELF checked into the RTL branch is byte-identical to a fresh atalla-inference build. The compiler's atalla-arch has since moved to 6606aaf8 (port-limit and scheduling changes); our ELFs predate it.");
  table(s, ["Repository", "Branch", "Commit"], [
    ["atalla-inference", "main", "0707ac4"],
    ["atalla-kernels", "main", "760e389"],
    ["aihw-ppci-compiler", "atalla-arch", "4830deaa"],
    ["atalla-functional-sim", "main", "d3bff9d"],
    ["atalla-sim", "master", "42245aa / a7f2209"],
    ["atalla (RTL)", "FA26_integration_memory", "40b7fcd9 (tip 5aa52527 same counts)"],
  ], { colW: [3.0, 3.0, 3.0], rowH: 0.38, fontSize: 13 });
  note(s, "Full repository, team and branch map: docs/atalla_repo_map_2026-11-29.md", 4.45);
}

(async () => {
  const out = path.join(__dirname, "SB_Design_Review_FA26.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
