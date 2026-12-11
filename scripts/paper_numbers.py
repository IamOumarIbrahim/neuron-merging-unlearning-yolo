"""Write the paper's generated numbers from the result CSV files (M11a).

Usage:
  pixi run python scripts/paper_numbers.py [--results results] [--out paper/generated]

Reads only CSV files in --results (never the data root) and writes:
  numbers.tex          one macro per number, \\newcommand{\\nmu<Name>}{<value>}
  table_headline.tex   the spec Section 11 table for both models, built from those macros

Rules:
  - Macro names are letters only (LaTeX cannot have digits in a macro name).
  - A missing file, column, row or empty cell gives \\nmuMissing{<Name>}, which prints a
    bold [?]. A missing value never becomes 0 or an empty string.
  - Rounding: one decimal for points (columns ending in _pts), two for ratios, AUC,
    agreement and Spearman rho. Parameters in millions (two decimals), GFLOPs, size in MB
    and latency in ms with one decimal. p-values with three decimals, or "<0.001".
  - The output is deterministic (no date), so an unchanged input gives unchanged files.

Exit codes: 0 written, 1 bad input (for example two numbers with the same macro name).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

MODELS = {"yolov8n": "YoloVEight", "yolo11n": "YoloEleven"}
MODEL_LABEL = {"yolov8n": "YOLOv8n", "yolo11n": "YOLO11n"}
METHODS = {"ft": "FT", "neggrad_plus": "NegGrad", "scrub": "SCRUB", "ssd": "SSD"}

# Headline rows in spec Section 11 order: CSV label -> label printed in the table.
HEADLINE_ROWS = [
    ("Original model", "Original"),
    ("Retraining", "Retraining"),
    ("FT", "FT"),
    ("NegGrad+", "NegGrad+"),
    ("SCRUB", "SCRUB"),
    ("SSD", "SSD"),
    ("Fold-AR mild", "Fold-AR mild"),
    ("Fold-AR strong", "Fold-AR strong"),
    ("NM-SiLU mild", "NM-SiLU mild"),
    ("NM-SiLU strong", "NM-SiLU strong"),
    ("BN-pruning mild", "BN-scale mild"),
    ("BN-pruning strong", "BN-scale strong"),
    ("INT8", "INT8"),
    ("INT4", "INT4"),
]
# Row groups in the table, separated by a rule: references, unlearning, compression.
HEADLINE_GROUPS = [2, 4, 8]

# Headline metric column prefix -> (macro part, kind).
HEADLINE_METRICS = {
    "test_map_pts": ("Map", "pts"),
    "test_map50_pts": ("MapFifty", "pts"),
    "forget_blp_pts": ("Blp", "pts"),
    "test_tcr_pair_pts": ("Tcr", "pts"),
    "mem_auc": ("Auc", "ratio"),
    "agree_f1_raw": ("Agree", "ratio"),
    "params": ("Params", "params"),
    "gflops": ("Gflops", "one"),
    "onnx_mb": ("Size", "one"),
    "lat_gpu_ms": ("LatGpu", "one"),
    "lat_cpu_ms": ("LatCpu", "one"),
    "time_ratio": ("TimeRatio", "ratio"),
}
# Table columns per model: (macro part, header). Points columns also show the half-width
# of their 95% interval.
TABLE_COLUMNS = [
    ("Map", "mAP"),
    ("Blp", "BLP"),
    ("TimeRatio", "Time"),
]
WITH_HALF = {"Map", "Blp"}

DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
PERCENT_WORDS = {
    5: "Five", 10: "Ten", 20: "Twenty", 30: "Thirty", 40: "Forty", 50: "Fifty",
    60: "Sixty", 70: "Seventy", 80: "Eighty", 90: "Ninety",
}  # fmt: skip


def letters(text: str) -> str:
    """CamelCase letters-only key: 'Fold-AR mild' -> 'FoldARMild', 'INT8' -> 'INTEight'."""
    parts = re.findall(r"[A-Za-z]+|\d", text)
    out = []
    for part in parts:
        if part.isdigit():
            out.append(DIGITS[int(part)])
        else:
            out.append(part[0].upper() + part[1:])
    return "".join(out)


def hyp_key(hyp: str) -> str:
    """'H1.1' -> 'HOneOne', 'H2' -> 'HTwo'."""
    return "H" + "".join(DIGITS[int(d)] for d in re.findall(r"\d", hyp))


def is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == "" or value.strip().lower() == "nan"
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def latex_text(text: str) -> str:
    repl = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}  # fmt: skip
    return "".join(repl.get(ch, ch) for ch in text)


def fmt(value, kind: str) -> str:
    """Rounded LaTeX text of one number. kind: pts, ratio, one, params, count, p, text."""
    if kind == "text":
        return latex_text(str(value).strip())
    v = float(value)
    if kind == "p":
        return r"\textless{}0.001" if v < 0.001 else f"{v:.3f}"
    if kind == "count":
        return f"{round(v):,}"
    if kind == "params":
        v = v / 1e6
        kind = "ratio"
    decimals = {"pts": 1, "one": 1, "ratio": 2}[kind]
    s = f"{v:.{decimals}f}"
    if s.startswith("-"):
        if float(s) == 0:
            s = s[1:]  # "-0.0" is printed as "0.0"
        else:
            s = r"\textminus{}" + s[1:]
    return s


class Numbers:
    """Ordered macro registry. Names must be unique and letters only."""

    def __init__(self) -> None:
        self.items: dict[str, str] = {}
        self.missing: list[str] = []

    def add(self, name: str, value, kind: str) -> None:
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"macro name {name!r} is not letters only")
        if name in self.items:
            raise ValueError(f"two numbers share the macro name nmu{name}")
        if is_missing(value):
            self.items[name] = rf"\nmuMissing{{{name}}}"
            self.missing.append(name)
        else:
            self.items[name] = fmt(value, kind)

    def tex(self) -> str:
        lines = [
            "% Generated by scripts/paper_numbers.py from results/*.csv. Do not edit.",
            r"% \nmuMissing{<name>} marks a number whose result does not exist yet.",
        ]
        lines += [rf"\newcommand{{\nmu{name}}}{{{body}}}" for name, body in self.items.items()]
        return "\n".join(lines) + "\n"


def read_csv(path: Path, log: list[str]) -> pd.DataFrame | None:
    if not path.exists():
        log.append(f"missing file: {path.name}")
        return None
    return pd.read_csv(path)


def cell(df: pd.DataFrame | None, mask, column: str):
    """The single value of column under mask, or None when absent."""
    if df is None or column not in df.columns:
        return None
    rows = df.loc[mask(df), column] if mask is not None else df[column]
    if len(rows) == 0:
        return None
    if len(rows) > 1:
        raise ValueError(f"{len(rows)} rows for one number in column {column}")
    return rows.iloc[0]


def add_headline(nums: Numbers, results: Path, log: list[str]) -> None:
    for model, mkey in MODELS.items():
        df = read_csv(results / f"headline_{model}.csv", log)
        for csv_label, _ in HEADLINE_ROWS:
            rkey = mkey + letters(csv_label)

            def row(d, label=csv_label):
                return d["method"] == label

            nums.add(rkey + "Seeds", cell(df, row, "n_seeds"), "count")
            for col, (part, kind) in HEADLINE_METRICS.items():
                mean = cell(df, row, f"{col}_mean")
                low = cell(df, row, f"{col}_low")
                high = cell(df, row, f"{col}_high")
                nums.add(rkey + part, mean, kind)
                nums.add(rkey + part + "Low", low, kind)
                nums.add(rkey + part + "High", high, kind)
                if part in WITH_HALF:
                    half = None
                    if not (is_missing(low) or is_missing(high)):
                        half = (float(high) - float(low)) / 2
                    nums.add(rkey + part + "Half", half, kind)


def component_key(row: pd.Series) -> str:
    """Short letters-only key of a hypothesis component (model plus method or setting)."""
    key = MODELS.get(str(row["model"]), letters(str(row["model"])))
    method = row.get("method")
    if not is_missing(method):
        return key + METHODS.get(str(method), letters(str(method)))
    setting = str(row.get("setting", "")).lower()
    m = re.match(r"p=(\d*\.\d+)", setting)
    if m:
        return key + "P" + PERCENT_WORDS[round(float(m.group(1)) * 100)]
    for ratio in ("mild", "strong"):
        if setting.startswith(ratio):
            rec = "Rec" if "recovery fine-tune" in setting and "no " not in setting else ""
            return key + ratio.capitalize() + rec
    if "over p" in setting:
        return key + "OverP"
    if "over g" in setting:
        return key + "OverG"
    for q in ("int8", "int4"):
        if setting.startswith(q):
            return key + letters(q.upper())
    return key


def add_hypotheses(nums: Numbers, results: Path, log: list[str]) -> None:
    df = read_csv(results / "hypotheses.csv", log)
    hyps = ["H1.1", "H1.2", "H1.3", "H1.4", "H2", "H3.1", "H3.2", "H3.3", "H3.4"]
    for hyp in hyps:
        hk = hyp_key(hyp)

        def top(d, h=hyp):
            return (d["hypothesis"] == h) & (d["level"] == "hypothesis")

        nums.add(hk + "Decision", cell(df, top, "decision"), "text")
        nums.add(hk + "PHolm", cell(df, top, "p_holm"), "p")
    if df is None:
        return
    comps = df[df["level"] == "component"]
    for _, row in comps.iterrows():
        hk = hyp_key(str(row["hypothesis"])) + component_key(row)
        kind = "pts" if str(row["metric"]).endswith("_pts") else "ratio"
        nums.add(hk + "Estimate", row.get("estimate"), kind)
        nums.add(hk + "Low", row.get("ci_low"), kind)
        nums.add(hk + "High", row.get("ci_high"), kind)
        nums.add(hk + "P", row.get("p_value"), "p")
        nums.add(hk + "PHolm", row.get("p_holm"), "p")
        nums.add(hk + "Decision", row.get("decision"), "text")


def add_setup(nums: Numbers, results: Path, log: list[str]) -> None:
    df = read_csv(results / "data_counts.csv", log)
    for split in ("train", "val", "test"):
        for col in ("images", "boxes"):
            nums.add(letters(split) + letters(col), cell(df, lambda d, s=split: d["split"] == s, col), "count")  # fmt: skip
    n_train = cell(df, lambda d: d["split"] == "train", "images")
    for rate in (5, 10, 20):
        value = None if is_missing(n_train) else round(rate / 100 * float(n_train))
        nums.add("ForgetImages" + PERCENT_WORDS[rate], value, "count")

    tidy = read_csv(results / "tidy_runs.csv", log)
    for model, mkey in MODELS.items():
        hours = energy = None
        if tidy is not None:
            rows = tidy[(tidy["block"] == "T") & (tidy["role"] == "retrain")
                        & (tidy["model"] == model) & tidy["id"].str.endswith("-e100")]  # fmt: skip
            if len(rows):
                hours = rows["wall_s"].mean() / 3600
                energy = rows["energy_kwh"].mean()
        nums.add("RetrainHours" + mkey, hours, "one")
        nums.add("RetrainEnergy" + mkey, energy, "ratio")


def add_relapse(nums: Numbers, results: Path, log: list[str]) -> None:
    """Mean relapse per model and method at the strong ratio, Fold-AR, class confusion 10%."""
    df = read_csv(results / "curves_relapse_p.csv", log)
    for model, mkey in MODELS.items():
        for method, meth in METHODS.items():
            def mask(d, mo=model, me=method):
                labels = d["ratio_label"].fillna("").astype(str).str.split(",")
                return ((d["model"] == mo) & (d["method"] == me) & (d["variant"] == "fold-ar")
                        & (d["flip_type"] == "confusion") & (d["rate"] == 10)
                        & (d["metric"] == "relapse") & labels.apply(lambda x: "strong" in x))  # fmt: skip

            key = "Relapse" + mkey + meth + "Strong"
            nums.add(key, cell(df, mask, "mean"), "pts")
            nums.add(key + "Low", cell(df, mask, "ci_low"), "pts")
            nums.add(key + "High", cell(df, mask, "ci_high"), "pts")


def headline_table(nums: Numbers) -> str:
    """The tabular of the spec Section 11 table, both models, every cell a macro."""
    ncol = len(TABLE_COLUMNS)
    head_models = " & ".join(
        rf"\multicolumn{{{ncol}}}{{c}}{{{MODEL_LABEL[m]}}}" for m in MODELS
    )
    rules = "".join(
        rf"\cmidrule(lr){{{2 + i * ncol}-{1 + (i + 1) * ncol}}}" for i in range(len(MODELS))
    )
    heads = " & ".join(h for _ in MODELS for _, h in TABLE_COLUMNS)
    lines = [
        "% Generated by scripts/paper_numbers.py. Do not edit. Every cell is a macro of",
        "% generated/numbers.tex.",
        rf"\begin{{tabular}}{{@{{}}l*{{{ncol * len(MODELS)}}}{{c}}@{{}}}}",
        r"\toprule",
        rf" & {head_models} \\",
        rules,
        rf"Method & {heads} \\",
        r"\midrule",
    ]
    for i, (csv_label, shown) in enumerate(HEADLINE_ROWS):
        if i in HEADLINE_GROUPS:
            lines.append(r"\midrule")
        cells = [latex_text(shown)]
        for mkey in MODELS.values():
            for part, _ in TABLE_COLUMNS:
                name = mkey + letters(csv_label) + part
                if name not in nums.items:
                    raise ValueError(f"table cell nmu{name} has no number")
                text = rf"\nmu{name}"
                if part in WITH_HALF:
                    text += rf"{{\tiny$\pm$\nmu{name}Half}}"
                cells.append(text)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def shown(path: Path) -> str:
    """The path relative to the repository when it is inside it, so logs show no home folder."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results", help="result CSV folder")
    p.add_argument("--out", type=Path, default=ROOT / "paper" / "generated", help="output folder")
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    log: list[str] = []
    nums = Numbers()
    try:
        add_setup(nums, args.results, log)
        add_headline(nums, args.results, log)
        add_hypotheses(nums, args.results, log)
        add_relapse(nums, args.results, log)
        table = headline_table(nums)
    except (ValueError, KeyError) as err:
        print(f"paper_numbers: {err}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "numbers.tex").write_text(nums.tex())
    (args.out / "table_headline.tex").write_text(table)
    for line in log:
        print(f"paper_numbers: {line}")
    print(f"paper_numbers: {len(nums.items)} numbers, {len(nums.missing)} missing "
          f"(printed as [?]), written to {shown(args.out)}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
