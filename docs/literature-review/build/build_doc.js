const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  HeadingLevel, AlignmentType, LevelFormat, WidthType, ShadingType, BorderStyle,
  Footer, PageNumber, ExternalHyperlink, TableOfContents, PageBreak, VerticalAlign,
} = require("docx");

const OUT_DIR = path.join(__dirname, "..");  // docs/literature-review
const CH = path.join(OUT_DIR, "charts");

// ---------- design tokens ----------
const FONT = "Arial";
const INK = "191919", INK2 = "555555", BLUE = "1B64BE", BLUE_BG = "EAF3FD",
  ORANGE_BG = "FFF1E8", RED = "B42318", GREEN = "0A7A1E", AMBER = "9A6200",
  GRID = "D0D0D0", HEAD_BG = "F2F2F2";
const CONTENT_W = 9638; // A4 with 1134 margins

// ---------- helpers ----------
const t = (text, o = {}) => new TextRun({ text, font: FONT, ...o });
const b = (text, o = {}) => t(text, { bold: true, ...o });
const TK = (runs) => new Paragraph({ children: runs, keepNext: true, spacing: { after: 120, line: 300 } });
const P = (runs, o = {}) =>
  new Paragraph({ children: Array.isArray(runs) ? runs : [t(runs)], spacing: { after: 120, line: 300 }, ...o });
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [t(text)] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [t(text)] });
const bullet = (runs, level = 0) =>
  new Paragraph({ numbering: { reference: "bullets", level }, children: Array.isArray(runs) ? runs : [t(runs)], spacing: { after: 60, line: 290 } });
const num = (runs, ref = "steps") =>
  new Paragraph({ numbering: { reference: ref, level: 0 }, children: Array.isArray(runs) ? runs : [t(runs)], spacing: { after: 60, line: 290 } });
const link = (label, url) =>
  new ExternalHyperlink({ link: url, children: [t(label, { color: BLUE, underline: {} })] });
const small = (text, o = {}) => t(text, { size: 18, color: INK2, ...o });

const border = { style: BorderStyle.SINGLE, size: 4, color: GRID };
const borders = { top: border, bottom: border, left: border, right: border };
const noBorder = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };

function cell(content, width, o = {}) {
  const paras = (Array.isArray(content) ? content : [content]).map((c) =>
    c instanceof Paragraph ? c : new Paragraph({ children: Array.isArray(c) ? c : [typeof c === "string" ? t(c, { size: o.size || 20 }) : c], spacing: { after: 40, line: 264 } })
  );
  return new TableCell({
    children: paras,
    width: { size: width, type: WidthType.DXA },
    borders: o.borders || borders,
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 80, bottom: 80, left: 110, right: 110 },
    verticalAlign: o.vAlign || VerticalAlign.TOP,
    columnSpan: o.span,
  });
}

function table(widths, header, rows, o = {}) {
  const size = o.size || 20;
  const hdr = new TableRow({
    tableHeader: true,
    children: header.map((h, i) => cell([[b(h, { size })]], widths[i], { fill: HEAD_BG })),
  });
  const body = rows.map((r, ri) =>
    new TableRow({
      cantSplit: true,
      children: r.map((c, i) => {
        let runs;
        if (typeof c === "string") runs = [[t(c, { size })]];
        else if (c instanceof Paragraph) runs = [c];
        else if (Array.isArray(c)) runs = [c];
        else runs = [[c]];
        return cell(runs, widths[i], { fill: o.zebra && ri % 2 ? "FAFAFA" : undefined });
      }),
    })
  );
  return new Table({ width: { size: widths.reduce((a, x) => a + x, 0), type: WidthType.DXA }, columnWidths: widths, rows: [hdr, ...body] });
}

// callout box: single-cell shaded table with left accent bar
function callout(title, paras, fill = BLUE_BG, accent = BLUE) {
  const left = { style: BorderStyle.SINGLE, size: 36, color: accent };
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: [CONTENT_W],
    rows: [new TableRow({ children: [new TableCell({
      width: { size: CONTENT_W, type: WidthType.DXA },
      borders: { top: noBorder, bottom: noBorder, right: noBorder, left },
      shading: { fill, type: ShadingType.CLEAR, color: "auto" },
      margins: { top: 140, bottom: 140, left: 220, right: 220 },
      children: [new Paragraph({ children: [b(title, { size: 24, color: accent })], spacing: { after: 100 } }), ...paras],
    })] })],
  });
}

const spacer = (pts = 6) => new Paragraph({ children: [], spacing: { after: pts * 20 } });

function image(file, wIn, caption) {
  const data = fs.readFileSync(path.join(CH, file));
  // read PNG size
  const w = data.readUInt32BE(16), h = data.readUInt32BE(20);
  const widthPx = Math.round(wIn * 96), heightPx = Math.round(widthPx * h / w);
  const out = [new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
    children: [new ImageRun({ type: "png", data, transformation: { width: widthPx, height: heightPx },
      altText: { title: caption, description: caption, name: file } })] })];
  out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [small(caption, { italics: true })] }));
  return out;
}

const pri = (level) => {
  const map = { HIGH: RED, MEDIUM: AMBER, LOW: GREEN };
  return b(level, { color: map[level], size: 20 });
};

// ---------- content ----------
const children = [];

// Title block
children.push(
  new Paragraph({ children: [t("Neuron Merging for Model Compression", { size: 48, bold: true, color: INK })], spacing: { after: 80 } }),
  new Paragraph({ children: [t("What we know, what is missing, what to do next", { size: 28, color: INK2 })], spacing: { after: 80 } }),
  new Paragraph({
    border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: BLUE, space: 6 } },
    spacing: { after: 240 },
    children: [small("Literature review  |  4 December 2026  |  35 papers  |  About 10 minutes to read")],
  })
);

children.push(callout("In 30 seconds", [
  bullet([b("Real, but small: "), t("35 papers. Pruning has thousands.")]),
  bullet([b("Idea: "), t("join similar units into one, then fix the next layer.")]),
  bullet([b("Works: "), t("50–70% of a layer can be merged, often with no retraining.")]),
  bullet([b("Gaps: "), t("YOLO has no papers. Single neurons across layers have no papers.")]),
  bullet([b("Next step: "), t("test merging on a small YOLO model. This is new work.")]),
]));
children.push(spacer(8));

// ---------- Section 1 ----------
children.push(H1("1. Short answers"));
const sure = (s) => b(s, { size: 20, color: s === "High" ? GREEN : AMBER });
children.push(table([3000, 5338, 1300], ["Question", "Answer", "How sure"], [
  ["A known method?", [b("Yes, but niche. ", { size: 20 }), t("Top venues since 2015.", { size: 20 })], [sure("High")]],
  ["A normal (orthodox) method?", [b("No. ", { size: 20 }), t("Most people prune, quantize or distill.", { size: 20 })], [sure("High")]],
  ["Merge 10, 20+ units per layer?", [b("Yes. ", { size: 20 }), t("But nobody tests how many units go into one.", { size: 20 })], [sure("Medium")]],
  ["Object detectors?", [b("Very little. ", { size: 20 }), t("3 papers, mostly backbone only.", { size: 20 })], [sure("Medium")]],
  ["YOLO?", [b("None found.", { size: 20 })], [sure("Medium")]],
  ["Across layers?", [b("Whole layers: 3 papers. ", { size: 20 }), t("Single neurons: none.", { size: 20 })], [sure("Medium")]],
]));
children.push(P([small("“Medium”: we could not search IEEE Xplore or Google Scholar directly.")], { spacing: { before: 80, after: 160 } }));

// ---------- Section 2 ----------
children.push(H1("2. How merging works"));
children.push(
  num([b("Find "), t("similar units (cosine similarity or k-means).")]),
  num([b("Join "), t("them: average the incoming weights.")]),
  num([b("Fix the next layer: "), t("add the outgoing weights.")]),
  num([b("Repair BatchNorm, "), t("or values shrink.")]),
);
children.push(P([b("Why not prune? "), t("Pruning throws a unit away. Merging keeps its job. At 70% removed, merged ResNet18 kept over 80% accuracy. Pruned was near random (model folding, ICLR 2025).")], { spacing: { before: 100, after: 160 } }));

// ---------- Section 3: Actions ----------
children.push(H1("3. What to do next"));
children.push(table([450, 3400, 3588, 1300, 900], ["#", "Action", "Why", "Priority", "Effort"], [
  ["1", [b("Search IEEE Xplore and Scholar for YOLO merging", { size: 20 })], "Our search could not reach them.", [pri("HIGH")], "Hours"],
  ["2", [b("Baseline: model folding on ResNet18 / CIFAR10", { size: 20 })], "Check you get over 80% at 70%.", [pri("HIGH")], "Days"],
  ["3", [b("Merge a small YOLO model (e.g. YOLOv8n)", { size: 20 })], "Main open gap. Plan below.", [pri("HIGH")], "Weeks"],
  ["4", [b("Test group size: 2, 5, 10, 20, 50 → 1", { size: 20 })], "Nobody has measured the accuracy drop.", [pri("HIGH")], "Days"],
  ["5", [b("Add INT8 and distillation", { size: 20 })], "Rarely tested together.", [pri("MEDIUM")], "Weeks"],
  ["6", [b("Measure speed on a real device", { size: 20 })], "Fewer weights ≠ always faster.", [pri("MEDIUM")], "Days"],
  ["7", [b("Merge neurons across layers", { size: 20 })], "No papers for single neurons. May fail: layers see different inputs.", [pri("LOW")], "?"],
]));
children.push(spacer(4));

children.push(H2("YOLO plan"));
children.push(
  num([b("Fold BatchNorm "), t("into each convolution.")], "yolo"),
  num([b("Backbone first. "), t("Then neck. Head last.")], "yolo"),
  num([b("Merge coupled channels together "), t("(concat, C2f).")], "yolo"),
  num([b("k-means on weights, "), t("then repair statistics.")], "yolo"),
  num([b("Report mAP50-95 "), t("at 10/30/50/70%, with and without short fine-tuning. Compare with BN pruning, Neuron Merging, LBYL.")], "yolo"),
);
children.push(spacer(4));

children.push(callout("Watch out", [
  bullet([b("ReLU: "), t("merging is only close, not exact.")]),
  bullet([b("Concat layers: "), t("merge their channels as one group.")]),
  bullet([b("Narrow layers: "), t("little to merge. Merge less there.")]),
  bullet([b("“Across layers” in model folding "), t("really means inside each layer.")]),
], "FDECEC", RED));
children.push(spacer(6));

// ---------- Section 4: evidence ----------
children.push(H1("4. The evidence"));
children.push(TK([b("Detection is rare. YOLO is missing.")]));
children.push(...image("fig2_tasks_tested.png", 4.9, "Figure 1. What the 35 papers test on. A paper can count twice."));
children.push(TK([b("Merging single neurons across layers: no papers.")]));
children.push(...image("fig3_merge_types.png", 4.9, "Figure 2. Where the merge happens."));
children.push(TK([b("Few papers ask for detection or cross-layer work. That is your space.")]));
children.push(...image("fig4_future_work.png", 4.9, "Figure 3. Themes in papers’ future-work text. Orange = your focus."));
children.push(P([b("Papers agree: "), t("ReLU limits merging. Gains depend on redundancy.")], { spacing: { after: 60 } }));
children.push(P([b("Papers disagree: "), t("weights or activations to pick units? Data or no data?")]));

// ---------- Section 5: read first ----------
children.push(H1("5. Read these first"));
children.push(table([3300, 4138, 2200], ["Paper", "Why", "Link"], [
  [[b("Model folding", { size: 20 }), t(" (ICLR 2025)", { size: 20 })], "Best data-free baseline.", [link("arXiv 2502.10216", "https://arxiv.org/abs/2502.10216")]],
  [[b("Neuron Merging", { size: 20 }), t(" (NeurIPS 2020)", { size: 20 })], "The classic. Simple.", [link("arXiv 2010.13160", "https://arxiv.org/abs/2010.13160")]],
  [[b("LBYL", { size: 20 }), t(" (preprint 2025)", { size: 20 })], "Tests an SSD detector.", [link("arXiv 2502.08474", "https://arxiv.org/abs/2502.08474")]],
  [[b("Layer Fusion", { size: 20 }), t(" (ACML 2021)", { size: 20 })], "Only CNN whole-layer merging.", [link("arXiv 2007.14917", "https://arxiv.org/abs/2007.14917")]],
]));

// ---------- Appendix A ----------
children.push(new Paragraph({ children: [new PageBreak()] }));
children.push(H1("Appendix A. All 35 papers (for lookup)"));
children.push(P([small("PR = peer-reviewed. Det = tests detection. ? = not checked. Kind: In = inside one layer, Train = train units to match, Fold = fold layers, Whole = whole layers, Model = two models.")]));
const papers = [
  ["1", "Data-free Parameter Pruning (Srinivas, Babu)", "2015", "BMVC", "yes", "In", "no", "https://arxiv.org/abs/1507.06149"],
  ["2", "Diversity Networks (Mariet, Sra)", "2016", "ICLR", "yes", "In", "no", "https://arxiv.org/abs/1511.05077"],
  ["3", "Merging Neurons for Structure Compression (Zhong et al.)", "2018", "ICPR", "yes", "In", "?", "https://doi.org/10.1109/ICPR.2018.8545107"],
  ["4", "Multi-Task Zipping (He, Zhou, Thiele)", "2018", "NeurIPS", "yes", "Model", "no", "https://arxiv.org/abs/1805.09791"],
  ["5", "Centripetal SGD (Ding et al.)", "2019", "CVPR", "yes", "Train", "no", "https://arxiv.org/abs/1904.03837"],
  ["6", "Online Filter Clustering and Pruning (Zhou et al.)", "2019", "ICIP?", "likely", "Train", "no", "https://arxiv.org/abs/1905.11787"],
  ["7", "Merging Similar Neurons (Zhong et al.)", "2020", "Cogn. Comput.", "yes", "In", "?", "https://doi.org/10.1007/s12559-019-09703-6"],
  ["8", "Neuron Agglomerative Clustering (Wang et al.)", "2020", "Sensors", "yes", "In", "no", "https://doi.org/10.3390/s20216033"],
  ["9", "Neuron Merging (Kim et al.)", "2020", "NeurIPS", "yes", "In", "no", "https://arxiv.org/abs/2010.13160"],
  ["10", "Layer Fusion (O’Neill et al.)", "2021", "ACML", "yes", "Whole", "no", "https://arxiv.org/abs/2007.14917"],
  ["11", "RED (Yvinec et al.)", "2021", "NeurIPS", "yes", "In", "no", "https://arxiv.org/abs/2105.14797"],
  ["12", "Central Filter (Duan et al.)", "2021", "arXiv", "?", "In", "no", "https://arxiv.org/abs/2112.05493"],
  ["13", "Layer Folding (Ben Dror et al.)", "2022", "BMVC", "yes", "Fold", "no", "https://arxiv.org/abs/2106.09309"],
  ["14", "DepthShrinker (Fu et al.)", "2022", "ICML", "yes", "Fold", "no", "https://arxiv.org/abs/2206.00843"],
  ["15", "RED++ (Yvinec et al.)", "2022", "TPAMI", "yes", "In", "no", "https://doi.org/10.1109/TPAMI.2022.3179616"],
  ["16", "C-SGD extension (Ding et al.)", "2023", "TNNLS", "yes", "Train", "yes", "https://arxiv.org/abs/2107.14444"],
  ["17", "Two-Stage DP Depth Compression (Kim et al.)", "2023", "ICML", "yes", "Fold", "no", "https://arxiv.org/abs/2301.12187"],
  ["18", "UDFC (Bai et al.)", "2023", "ICCV", "yes", "In", "no", "https://arxiv.org/abs/2308.07209"],
  ["19", "LayerCollapse (Shabgahi et al.)", "2023", "arXiv", "?", "Fold", "no", "https://arxiv.org/abs/2311.17943"],
  ["20", "ZipIt! (Stoica et al.)", "2024", "ICLR", "yes", "Model", "no", "https://arxiv.org/abs/2305.03053"],
  ["21", "Intra-Fusion (Theus et al.)", "2024", "ICLR", "yes", "In", "no", "https://arxiv.org/abs/2402.07839"],
  ["22", "LaCo (Yang et al.)", "2024", "EMNLP-F", "yes", "Whole", "no", "https://arxiv.org/abs/2402.11187"],
  ["23", "AutoDFP (Li et al.)", "2024", "arXiv?", "?", "In", "yes", "https://arxiv.org/abs/2403.08204"],
  ["24", "Condensation reduction (Chen, Xu)", "2024", "arXiv", "no", "In", "no", "https://arxiv.org/abs/2405.01041"],
  ["25", "LayerMerge (Kim et al.)", "2024", "ICML", "yes", "Fold", "no", "https://arxiv.org/abs/2406.12837"],
  ["26", "MKA: Pruning via Merging (Liu et al.)", "2024", "EMNLP", "yes", "Whole", "no", "https://doi.org/10.18653/v1/2024.emnlp-main.987"],
  ["27", "LBYL (Lee, Kim, Choi)", "2025", "arXiv", "no", "In", "yes", "https://arxiv.org/abs/2502.08474"],
  ["28", "Model Folding (Wang et al.)", "2025", "ICLR", "yes", "In", "no", "https://arxiv.org/abs/2502.10216"],
  ["29", "DOTResize (Verma et al.)", "2026", "ICML", "yes", "In", "no", "https://arxiv.org/abs/2507.04517"],
  ["30", "DERN (Zhou et al.)", "2025", "EMNLP", "yes", "In", "no", "https://arxiv.org/abs/2509.10377"],
  ["31", "Cut Less, Fold More (Saukh et al.)", "2026", "ICLR", "yes", "In", "no", "https://arxiv.org/abs/2602.18116"],
  ["32", "From Deep to Shallow (Shulzhenko et al.)", "2026", "ECML wksp", "yes", "Fold", "no", "https://arxiv.org/abs/2609.04881"],
  ["33", "Inverse-activation neuron merging (Kuniya, Ohkubo)", "2026", "arXiv", "no", "In", "no", "https://arxiv.org/abs/2610.02559"],
  ["34", "GSRM (Dhiman)", "2026", "arXiv", "no", "In", "no", "https://arxiv.org/abs/2612.03236"],
  ["35", "Filter Clustering, Feature Diversity (Wang et al.)", "2022", "TCSVT", "yes", "Train", "?", "https://doi.org/10.1109/TCSVT.2022.3216101"],
];
const S = 17;
children.push(table([420, 3700, 620, 1250, 700, 760, 560, 1628],
  ["#", "Paper", "Year", "Venue", "PR", "Kind", "Det", "Link"],
  papers.map((r) => [
    [t(r[0], { size: S })], [t(r[1], { size: S })], [t(r[2], { size: S })], [t(r[3], { size: S })],
    [t(r[4], { size: S })], [t(r[5], { size: S })],
    [t(r[6], { size: S, bold: r[6] === "yes", color: r[6] === "yes" ? GREEN : INK })],
    [new ExternalHyperlink({ link: r[7], children: [t(r[7].includes("arxiv.org") ? "arXiv " + r[7].split("/").pop() : "DOI link", { size: S, color: BLUE, underline: {} })] })],
  ]), { size: S }));

// ---------- Appendix B: key quotes ----------
children.push(H1("Appendix B. Key future-work quotes"));
children.push(P([small("Exact words from the arXiv PDFs. “…” = text left out.")]));
const quotes = [
  ["#11 RED (NeurIPS 2021)", "Sec. 6, p.10", "RED could quite straightforwardly be applied to any existing off-the-shelf computer vision model where runtime optimization is a concern, such as, for instance, object detection or semantic segmentation architectures."],
  ["#28 Model Folding (ICLR 2025)", "Sec. 5, p.13", "its effectiveness may be limited in networks with low redundancy. Additionally, it does not optimize sparsity levels per layer, leaving this for future work."],
  ["#31 Cut Less, Fold More (ICLR 2026)", "Sec. 5, p.9", "Interactions with quantization, distillation, and unstructured sparsity are not considered. … We plan to extend folding to pruning / folding attention blocks"],
  ["#9 Neuron Merging (NeurIPS 2020)", "Sec. 5, p.9", "we plan to generalize the neuron merging formulation to more diverse activation functions and model architectures."],
  ["#10 Layer Fusion (ACML 2021)", "Conclusion, p.7", "a compression inflection point was observed in both tasks where the performance rapidly decreases, found for all compression methods and models."],
  ["#22 LaCo (EMNLP Findings 2024)", "Limitations, p.9", "We will continue to search for improved layer merging methods in the future."],
];
for (const [who, where, q] of quotes) {
  children.push(new Paragraph({ keepNext: true, spacing: { before: 80, after: 20 }, children: [b(who, { size: 20 }), small("   " + where)] }));
  children.push(new Paragraph({
    indent: { left: 360 }, spacing: { after: 60, line: 276 },
    border: { left: { style: BorderStyle.SINGLE, size: 12, color: GRID, space: 8 } },
    children: [t("“" + q + "”", { size: 19, italics: true, color: "333333" })],
  }));
}

// ---------- Appendix C ----------
children.push(H1("Appendix C. Method and limits"));
children.push(
  bullet("32 full papers read. 3 behind paywalls (#3, #7, #35)."),
  bullet("No direct search of IEEE Xplore, Google Scholar or Semantic Scholar."),
  bullet("Charts made in base R. Script: charts.R, next to this file."),
);

// ---------- document ----------
const doc = new Document({
  creator: "Literature review",
  title: "Neuron Merging for Model Compression",
  styles: {
    default: { document: { run: { font: FONT, size: 22, color: INK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true, color: INK },
        paragraph: { spacing: { before: 300, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 25, bold: true, color: BLUE },
        paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] },
      { reference: "steps", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 400, hanging: 300 } }, run: { bold: true, color: BLUE } } }] },
      { reference: "yolo", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 400, hanging: 300 } }, run: { bold: true, color: BLUE } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [small("Neuron Merging — literature review, Dec 2026   |   page "), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18, color: INK2 })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(OUT_DIR, "Neuron_Merging_Literature_Review.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
