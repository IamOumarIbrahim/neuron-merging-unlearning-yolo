"""Writing checks of the paper (M11a). Exit 1 on any failure.

Usage:
  pixi run python scripts/paper_check.py [--paper paper] [--pdf paper/main.pdf]
                                         [--final] [--no-pdf]

Source checks run on the .tex files after \\begin{document}, in \\input order (abstract,
then the sections), with comments, maths, \\cite, \\ref, labels and the generated files
stripped. Figure and table captions are checked where they stand in the source.

  semicolons       none in the text
  sentence length  mean at most 20 words, none over 35 (a report of the 10 longest)
  abbreviations    every all-capital token of 2 or more letters (with optional digits or a
                   plural s) is in acronyms.yaml. Its first use (abstract and body each
                   count on their own) is "long form (SHORT)". After that, only the short
                   form. The PDF check repeats the first-use rule on the PDF text, so a
                   float that lands before its definition is caught.
  title            no colon, 8 to 13 words, no maths, no footnote
  abstract         no maths, no footnote, no citation, 150 to 250 words
  typed numbers    no digit in the Results, Discussion and Conclusion files, except in a
                   generated macro, \\ref, \\cite or a name such as YOLOv8n, RQ1 or H1.1
  pages            at most 6, A4                             (PDF)
  fonts            every font embedded                       (PDF)
  latex log        no undefined reference or citation, no overfull box over 1 pt (PDF)
  placeholders     --final only: no \\nmuMissing, \\nmuTodo or pending figure in the source
                   or the PDF

--no-pdf skips the PDF checks (for source-only runs).
"""

from __future__ import annotations

import argparse
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

RESULT_FILES = {"results.tex", "discussion.tex", "conclusion.tex"}
MAX_PAGES = 6
A4_PTS = (595.276, 841.89)
MEAN_WORDS = 20
MAX_WORDS = 35
TITLE_WORDS = (8, 13)
ABSTRACT_WORDS = (150, 250)
OVERFULL_PT = 1.0

HARD = "\x1e"  # sentence break marker (paragraph, heading, caption, item, float)
HEAD = "\x1d"  # heading text follows, up to the next HARD (not counted as a sentence)

# Commands removed together with their arguments: name -> number of {} arguments.
DROP_ARGS = {
    "cite": 1, "citep": 1, "citet": 1, "ref": 1, "eqref": 1, "autoref": 1, "cref": 1,
    "label": 1, "input": 1, "include": 1, "includegraphics": 1, "nmuGraphic": 3,
    "vspace": 1, "hspace": 1, "setlength": 2, "addtolength": 2, "bibliography": 1,
    "bibliographystyle": 1, "url": 1, "pagestyle": 1, "thispagestyle": 1,
    "IEEEoverridecommandlockouts": 0, "nmuMissing": 1, "linewidth": 0,
}  # fmt: skip
HEADINGS = ("section", "subsection", "subsubsection", "paragraph")
BREAK_ENVS = {"figure", "figure*", "table", "table*", "itemize", "enumerate", "abstract",
              "description", "center"}  # fmt: skip
MATH_ENVS = ("equation", "equation*", "align", "align*", "gather", "gather*", "multline",
             "multline*", "eqnarray", "eqnarray*")  # fmt: skip
TABULAR_ENVS = ("tabular", "tabular*", "tabularx")
PROTECT = ["e.g.", "i.e.", "et al.", "Fig.", "Figs.", "Eq.", "Eqs.", "Sec.", "vs.", "cf.",
           "approx.", "Ref.", "No."]  # fmt: skip
CAPS_TOKEN = re.compile(r"(?<![A-Za-z0-9])([A-Z0-9]*[A-Z][A-Z0-9]*[A-Z][A-Z0-9]*)(s?)(?![A-Za-z0-9])")  # fmt: skip
HYPOTHESIS = re.compile(r"H\d(\.\d)?")


# --- LaTeX cleaning ---------------------------------------------------------------------


def _keep_lines(removed: str, replacement: str = " ") -> str:
    """Replacement that keeps the number of newlines of the removed text."""
    extra = removed.count("\n") - replacement.count("\n")
    return replacement + "\n" * max(extra, 0)


def _group_end(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Index after the balanced group that starts at text[start] == open_ch."""
    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(text)


def _parse_args(text: str, pos: int, nargs: int) -> tuple[list[str], int]:
    """Skip optional [..] arguments, then read up to nargs {..} arguments from pos."""
    args = []
    i = pos
    while True:
        j = i
        while j < len(text) and text[j] in " \t":
            j += 1
        if j < len(text) and text[j] == "[":
            i = _group_end(text, j, "[", "]")
            continue
        break
    for _ in range(nargs):
        j = i
        while j < len(text) and text[j] in " \t\n" and text[j:j + 2] != "\n\n":
            j += 1
        if j < len(text) and text[j] == "{":
            end = _group_end(text, j, "{", "}")
            args.append(text[j + 1:end - 1])
            i = end
        else:
            break
    return args, i


def _sub_command(text: str, name: str, nargs: int, repl) -> str:
    """Replace every \\name[opt]{arg}... by repl(args, removed_text)."""
    pattern = re.compile(r"\\" + re.escape(name) + r"\*?(?![A-Za-z])")
    out = []
    pos = 0
    for m in pattern.finditer(text):
        if m.start() < pos:
            continue
        args, end = _parse_args(text, m.end(), nargs)
        removed = text[m.start():end]
        out.append(text[pos:m.start()])
        out.append(_keep_lines(removed, repl(args)))
        pos = end
    out.append(text[pos:])
    return "".join(out)


def strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%[^\n]*", "", text)


def strip_math(text: str) -> str:
    for env in MATH_ENVS:
        e = re.escape(env)
        text = re.sub(r"\\begin\{" + e + r"\}.*?\\end\{" + e + r"\}",
                      lambda m: _keep_lines(m.group(0)), text, flags=re.DOTALL)  # fmt: skip
    text = re.sub(r"\\\[.*?\\\]", lambda m: _keep_lines(m.group(0)), text, flags=re.DOTALL)
    text = re.sub(r"\$\$.*?\$\$", lambda m: _keep_lines(m.group(0)), text, flags=re.DOTALL)
    text = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", lambda m: _keep_lines(m.group(0)), text, flags=re.DOTALL)
    text = re.sub(r"\\\(.*?\\\)", lambda m: _keep_lines(m.group(0)), text, flags=re.DOTALL)
    return text


def clean(raw: str, keep_math: bool = False) -> str:
    """Plain text of a .tex file. Newlines are kept, so line numbers stay right."""
    text = strip_comments(raw)
    for env in TABULAR_ENVS:
        e = re.escape(env)
        text = re.sub(r"\\begin\{" + e + r"\}.*?\\end\{" + e + r"\}",
                      lambda m: _keep_lines(m.group(0), HARD), text, flags=re.DOTALL)  # fmt: skip
    if not keep_math:
        text = strip_math(text)
    for name, nargs in DROP_ARGS.items():
        text = _sub_command(text, name, nargs, lambda args: " ")
    for name in HEADINGS:
        text = _sub_command(text, name, 1,
                            lambda args: HARD + HEAD + (args[0] if args else "") + HARD)  # fmt: skip
    text = _sub_command(text, "caption", 1, lambda args: HARD + (args[0] if args else "") + HARD)

    def env_repl(m):
        return HARD if m.group(2) in BREAK_ENVS else " "

    text = re.sub(r"\\(begin|end)\{([^}]*)\}(\[[^\]]*\])?", env_repl, text)
    text = re.sub(r"\\item(\[[^\]]*\])?", HARD, text)
    text = re.sub(r"\\\\(\[[^\]]*\])?", " ", text)
    text = re.sub(r"\\[A-Za-z@]+\*?(\[[^\]\n]*\])?", "", text)  # other commands, keep args
    text = text.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
    text = text.replace("\\#", "#").replace("\\$", "$")
    text = re.sub(r"\\[,;:!> -]", " ", text)
    text = text.replace("~", " ").replace("{", "").replace("}", "")
    text = text.replace("``", '"').replace("''", '"').replace("---", "-").replace("--", "-")
    text = re.sub(r"\n[ \t]*\n", lambda m: _keep_lines(m.group(0), HARD), text)
    return text


# --- loading the paper ------------------------------------------------------------------


@dataclass
class Doc:
    rel: str
    raw: str
    scope: str  # "abstract" or "body"
    text: str = ""  # cleaned

    def line_at(self, offset: int) -> int:
        return self.text.count("\n", 0, offset) + 1


@dataclass
class Paper:
    root: Path
    main: str
    title: str
    docs: list[Doc]
    acronyms: dict[str, str]
    names: list[str]
    numbers: dict[str, str] = field(default_factory=dict)
    generated_inputs: list[str] = field(default_factory=list)


def _inputs(text: str) -> list[str]:
    return re.findall(r"\\input\{([^}]+)\}", strip_comments(text))


def _tex_path(root: Path, name: str) -> Path:
    path = root / name
    return path if path.suffix == ".tex" else path.with_suffix(".tex")


def load_paper(root: Path) -> Paper:
    root = Path(root)
    main = (root / "main.tex").read_text()
    m = re.search(r"\\title\{", main)
    title = ""
    if m:
        end = _group_end(main, m.end() - 1, "{", "}")
        title = main[m.end():end - 1]
    body = main.split("\\begin{document}", 1)[-1]
    docs: list[Doc] = []
    generated: list[str] = []

    def follow(text: str) -> None:
        for name in _inputs(text):
            if name.startswith("generated/"):
                generated.append(name)
                continue
            path = _tex_path(root, name)
            raw = path.read_text()
            scope = "abstract" if "\\begin{abstract}" in raw else "body"
            doc = Doc(rel=str(path.relative_to(root)), raw=raw, scope=scope)
            doc.text = clean(raw)
            docs.append(doc)
            follow(raw)

    follow(body)
    acr_file = yaml.safe_load((root / "acronyms.yaml").read_text()) or {}
    acronyms = {str(k): str(v) for k, v in (acr_file.get("acronyms") or {}).items()}
    names = [str(n) for n in (acr_file.get("names") or [])]
    numbers = {}
    num_file = root / "generated" / "numbers.tex"
    if num_file.exists():
        for mm in re.finditer(r"^\\newcommand\{\\nmu(\w+)\}\{(.*)\}$", num_file.read_text(), re.MULTILINE):
            numbers[mm.group(1)] = mm.group(2)
    return Paper(root, main, title, docs, acronyms, names, numbers, generated)


def where(doc: Doc, offset: int) -> str:
    return f"{doc.rel}:{doc.line_at(offset)}"


# --- source checks ----------------------------------------------------------------------


def check_semicolons(paper: Paper) -> list[str]:
    fails = []
    for doc in paper.docs:
        for m in re.finditer(";", doc.text):
            fails.append(f"{where(doc, m.start())}: semicolon")
    return fails


@dataclass
class Sentence:
    doc: Doc
    offset: int
    words: int
    text: str


def sentences(paper: Paper) -> list[Sentence]:
    out = []
    for doc in paper.docs:
        text = doc.text
        for abbr in PROTECT:
            text = text.replace(abbr, abbr.replace(".", "\x01"))
        pos = 0
        for chunk in re.split(r"(" + HARD + r")", text):
            if chunk == HARD:
                pos += 1
                continue
            if chunk.lstrip().startswith(HEAD):
                pos += len(chunk)
                continue
            for m in re.finditer(r"[^.!?]+(?:[.!?]+|$)", chunk):
                part = m.group(0)
                words = [w for w in part.split() if re.search(r"[A-Za-z0-9]", w)]
                if words:
                    lead = len(part) - len(part.lstrip())
                    plain = " ".join(part.split()).replace("\x01", ".")
                    out.append(Sentence(doc, pos + m.start() + lead, len(words), plain))
            pos += len(chunk)
    return out


def check_sentences(paper: Paper) -> list[str]:
    sents = sentences(paper)
    if not sents:
        return ["no sentence found"]
    fails = []
    mean = statistics.mean(s.words for s in sents)
    if mean > MEAN_WORDS:
        fails.append(f"mean sentence length {mean:.1f} words, the limit is {MEAN_WORDS}")
    for s in sents:
        if s.words > MAX_WORDS:
            fails.append(f"{where(s.doc, s.offset)}: {s.words} words, over {MAX_WORDS} words: "
                         f"{s.text[:80]}...")  # fmt: skip
    return fails


def sentence_report(paper: Paper) -> str:
    sents = sentences(paper)
    if not sents:
        return "sentence length: no sentence found"
    mean = statistics.mean(s.words for s in sents)
    head = (f"sentence length: {len(sents)} sentences, mean {mean:.1f} words, "
            f"longest {max(s.words for s in sents)} words. The 10 longest:")  # fmt: skip
    lines = [head]
    for s in sorted(sents, key=lambda s: -s.words)[:10]:
        lines.append(f"  {s.words:3d}  {where(s.doc, s.offset)}  {s.text[:70]}")
    return "\n".join(lines)


def _blank_names(text: str, names: list[str]) -> str:
    """Replace every name (YOLOv8n, NM-SiLU, ...) by spaces of the same length."""
    for name in sorted(names, key=len, reverse=True):
        pat = r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])"
        text = re.sub(pat, lambda m: " " * len(m.group(0)), text)
    return text


def _long_regex(long: str) -> str:
    words = re.split(r"[\s-]+", long.strip())
    return r"[\s-]+".join(re.escape(w) for w in words) + r"s?"


def _short_regex(short: str) -> str:
    return r"(?<![A-Za-z0-9])" + re.escape(short) + r"(?:s|\d+)?(?![A-Za-z])"


def _resolve(token: str, acronyms: dict, names: set) -> tuple[str | None, bool]:
    """(acronym key, is_name) for an all-capital token, or (None, False) if unknown."""
    cands = [token, re.sub(r"\d+$", "", token)]
    for c in cands:
        if c in names:
            return None, True
    for c in cands:
        if c in acronyms:
            return c, False
    return None, False


def check_abbreviations(paper: Paper) -> list[str]:
    fails = []
    names = set(paper.names)
    for scope in ("abstract", "body"):
        docs = [d for d in paper.docs if d.scope == scope]
        texts = [_blank_names(d.text.replace(HEAD, " "), paper.names) for d in docs]
        # unknown all-capital tokens
        for doc, text in zip(docs, texts):
            for m in CAPS_TOKEN.finditer(text):
                key, is_name = _resolve(m.group(1), paper.acronyms, names)
                if key is None and not is_name:
                    fails.append(f"{where(doc, m.start())}: {m.group(0)} is not in "
                                 f"acronyms.yaml (acronyms or names)")  # fmt: skip
        # first use and later long forms, in reading order
        for short, long in paper.acronyms.items():
            first = None
            for doc, text in zip(docs, texts):
                m = re.search(_short_regex(short), text)
                if m:
                    first = (doc, text, m)
                    break
            if first is None:
                continue
            doc, text, m = first
            before = " ".join(text[max(0, m.start() - 300):m.start()].split())
            after = text[m.end():m.end() + 1]
            ok = re.search(r"(?i)" + _long_regex(long) + r"\s*\($", before) and after == ")"
            if not ok:
                fails.append(f"{where(doc, m.start())}: first use of {short} ({scope}) must "
                             f"read '{long} ({short})'")  # fmt: skip
                continue
            idx = docs.index(doc)
            for j in range(idx, len(docs)):
                start = m.end() if j == idx else 0
                lm = re.search(r"(?i)(?<![A-Za-z])" + _long_regex(long) + r"(?![A-Za-z])",
                               texts[j][start:])  # fmt: skip
                if lm:
                    fails.append(f"{where(docs[j], start + lm.start())}: long form "
                                 f"'{long}' after {short} was defined, use {short}")  # fmt: skip
                    break
    return fails


def _title_words(title: str) -> list[str]:
    text = clean(title).replace(HARD, " ")
    return [w for w in text.split() if re.search(r"[A-Za-z0-9]", w)]


def check_title(paper: Paper) -> list[str]:
    fails = []
    t = paper.title
    if ":" in clean(t):
        fails.append("title has a colon")
    if re.search(r"\$|\\\(|\\\[|\\ensuremath", t):
        fails.append("title has maths")
    if re.search(r"\\(thanks|footnote)\b", t):
        fails.append("title has a footnote")
    n = len(_title_words(re.sub(r"\\(thanks|footnote)\{[^}]*\}", "", t)))
    if not TITLE_WORDS[0] <= n <= TITLE_WORDS[1]:
        fails.append(f"title has {n} words, it needs {TITLE_WORDS[0]} to {TITLE_WORDS[1]}")
    return fails


def abstract_source(paper: Paper) -> tuple[Doc | None, str]:
    for doc in paper.docs:
        m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", strip_comments(doc.raw), re.DOTALL)
        if m:
            return doc, m.group(1)
    return None, ""


def check_abstract(paper: Paper) -> list[str]:
    doc, raw = abstract_source(paper)
    if doc is None:
        return ["no abstract environment found"]
    fails = []
    if re.search(r"(?<!\\)\$|\\\(|\\\[|\\begin\{(equation|align)", raw):
        fails.append(f"{doc.rel}: abstract has maths")
    if re.search(r"\\(footnote|thanks)\b", raw):
        fails.append(f"{doc.rel}: abstract has a footnote")
    if re.search(r"\\cite[pt]?\b", raw):
        fails.append(f"{doc.rel}: abstract has a citation")
    words = [w for w in clean(raw).replace(HARD, " ").split() if re.search(r"[A-Za-z0-9]", w)]
    if not ABSTRACT_WORDS[0] <= len(words) <= ABSTRACT_WORDS[1]:
        fails.append(f"{doc.rel}: abstract has {len(words)} words, it needs "
                     f"{ABSTRACT_WORDS[0]} to {ABSTRACT_WORDS[1]}")  # fmt: skip
    return fails


def _allowed_word(word: str, paper: Paper) -> bool:
    word = word.strip(".,:()[]")
    if HYPOTHESIS.fullmatch(word):
        return True
    names = set(paper.names)
    if word in names or word in paper.acronyms:
        return True
    base = re.sub(r"\d+$", "", word)
    if base and base != word and (base in paper.acronyms or base in names):
        return True
    # a short form with a numeric suffix, such as mAP50-95
    return any(re.fullmatch(re.escape(k) + r"\d+(-\d+)?", word) for k in paper.acronyms)


def check_typed_numbers(paper: Paper) -> list[str]:
    fails = []
    for doc in paper.docs:
        if Path(doc.rel).name not in RESULT_FILES:
            continue
        text = clean(doc.raw, keep_math=True)
        for m in re.finditer(r"\S*\d\S*", text):
            word = m.group(0)
            if re.fullmatch(r"[A-Za-z][\w.+\-]*", word.strip(".,:;()[]")) and _allowed_word(word, paper):  # fmt: skip
                continue
            fails.append(f"{where(Doc(doc.rel, doc.raw, doc.scope, text), m.start())}: typed "
                         f"number '{word}', use a generated macro")  # fmt: skip
    return fails


def _used_macros(text: str) -> set[str]:
    return set(re.findall(r"\\nmu([A-Za-z]+)", strip_comments(text)))


def check_placeholders(paper: Paper) -> list[str]:
    fails = []
    figures = paper.root.parent / "figures"
    for doc in paper.docs:
        raw = strip_comments(doc.raw)
        for m in re.finditer(r"\\nmuTodo\b", raw):
            fails.append(f"{doc.rel}:{raw.count(chr(10), 0, m.start()) + 1}: \\nmuTodo")
        for m in re.finditer(r"\\nmuMissing\{([^}]*)\}", raw):
            fails.append(f"{doc.rel}: \\nmuMissing{{{m.group(1)}}}")
        used = _used_macros(raw)
        for name in sorted(used):
            if "nmuMissing" in paper.numbers.get(name, ""):
                fails.append(f"{doc.rel}: \\nmu{name} is missing (prints [?])")
        for m in re.finditer(r"\\nmuGraphic\{([^}]*)\}", raw):
            if not (figures / f"{m.group(1)}.pdf").exists():
                fails.append(f"{doc.rel}: figure pending: {m.group(1)}")
        for name in _inputs(raw):
            if name.startswith("generated/"):
                path = _tex_path(paper.root, name)
                if not path.exists():
                    fails.append(f"{doc.rel}: {name} does not exist")
                    continue
                gen = path.read_text()
                missing = sorted(n for n in _used_macros(gen)
                                 if "nmuMissing" in paper.numbers.get(n, ""))  # fmt: skip
                if missing or "\\nmuMissing{" in strip_comments(gen):
                    fails.append(f"{name}: {len(missing)} missing numbers (prints [?]), "
                                 f"first: {', '.join(missing[:3])}")  # fmt: skip
    return fails


def source_checks(paper: Paper, final: bool = False) -> dict[str, list[str]]:
    res = {
        "semicolons": check_semicolons(paper),
        "sentence length": check_sentences(paper),
        "abbreviations": check_abbreviations(paper),
        "title": check_title(paper),
        "abstract": check_abstract(paper),
        "typed numbers": check_typed_numbers(paper),
    }
    if final:
        res["placeholders"] = check_placeholders(paper)
    return res


# --- PDF checks -------------------------------------------------------------------------


def run_tool(tool: str, pdf: Path, *args: str) -> str:
    r = subprocess.run([tool, *args, str(pdf)], capture_output=True, text=True, timeout=120,
                       check=True)  # fmt: skip
    return r.stdout


def pdf_text(pdf: Path) -> str:
    """PDF text in content-stream order (-raw), which follows the TeX output order of the
    columns. The default layout mode can reorder lines across the two columns."""
    r = subprocess.run(["pdftotext", "-raw", "-enc", "UTF-8", str(pdf), "-"], capture_output=True,
                       text=True, timeout=120, check=True)  # fmt: skip
    return r.stdout


def check_pages(pdfinfo: str) -> list[str]:
    fails = []
    m = re.search(r"^Pages:\s+(\d+)", pdfinfo, re.MULTILINE)
    if not m:
        return ["pdfinfo shows no page count"]
    if int(m.group(1)) > MAX_PAGES:
        fails.append(f"{m.group(1)} pages, the limit is {MAX_PAGES}")
    s = re.search(r"^Page size:\s+([\d.]+) x ([\d.]+)", pdfinfo, re.MULTILINE)
    if not s or abs(float(s.group(1)) - A4_PTS[0]) > 1 or abs(float(s.group(2)) - A4_PTS[1]) > 1:
        fails.append("page size is not A4")
    return fails


def check_fonts(pdffonts: str) -> list[str]:
    fails = []
    for line in pdffonts.splitlines()[2:]:
        parts = line.split()
        if len(parts) >= 6 and parts[-5] != "yes":
            fails.append(f"font not embedded: {parts[0]}")
    return fails


def _spaced(word: str) -> str:
    """Regex for a small-caps heading as pdftotext prints it ('R EFERENCES')."""
    return r"\s*".join(re.escape(ch) for ch in word)


def check_pdf_abbreviations(text: str, acronyms: dict, names) -> list[str]:
    """First use of each short form in the PDF text is the one in brackets."""
    text = text.replace("-\n", "-")
    a = text.find("Abstract")
    text = text[a:] if a >= 0 else text
    intro = re.search(_spaced("NTRODUCTION"), text)
    refs = re.search(_spaced("EFERENCES") + r"\s*\n", text)
    parts = {
        "abstract": text[:intro.start()] if intro else "",
        "body": text[intro.end() if intro else 0:refs.start() if refs else len(text)],
    }
    fails = []
    for scope, part in parts.items():
        part = " ".join(_blank_names(part, list(names)).split())
        for short in acronyms:
            m = re.search(_short_regex(short), part)
            if m and not part[:m.start()].rstrip().endswith("("):
                ctx = part[max(0, m.start() - 40):m.end() + 20]
                fails.append(f"PDF {scope}: {short} first appears as '...{ctx}...', not in "
                             f"brackets after its long form (a float or caption before "
                             f"the definition?)")  # fmt: skip
    return fails


def check_pdf_placeholders(text: str) -> list[str]:
    fails = []
    if "[?]" in text:
        fails.append("PDF shows [?] (a missing number)")
    if "figure pending" in text:
        fails.append("PDF shows a pending figure")
    if "[TODO]" in text:
        fails.append("PDF shows a [TODO] box")
    return fails


def check_log(log: Path) -> list[str]:
    if not log.exists():
        return [f"{log} does not exist"]
    text = log.read_text(errors="replace")
    fails = []
    for m in re.finditer(r"Overfull \\[hv]box \(([\d.]+)pt too \w+\)[^\n]*", text):
        if float(m.group(1)) > OVERFULL_PT:
            fails.append(m.group(0))
    for m in re.finditer(r"LaTeX Warning: (Citation|Reference) [^\n]* undefined[^\n]*", text):
        fails.append(m.group(0))
    return fails


def pdf_checks(paper: Paper, pdf: Path, final: bool) -> dict[str, list[str]]:
    if not pdf.exists():
        return {"pdf": [f"{pdf} does not exist, build it first"]}
    text = pdf_text(pdf)
    res = {
        "pages": check_pages(run_tool("pdfinfo", pdf)),
        "fonts": check_fonts(run_tool("pdffonts", pdf)),
        "abbreviations (PDF)": check_pdf_abbreviations(text, paper.acronyms, paper.names),
        "latex log": check_log(pdf.with_suffix(".log")),
    }
    if final:
        res["placeholders (PDF)"] = check_pdf_placeholders(text)
    return res


# --- main -------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--paper", type=Path, default=ROOT / "paper", help="paper folder")
    p.add_argument("--pdf", type=Path, default=None, help="PDF (default <paper>/main.pdf)")
    p.add_argument("--final", action="store_true", help="also fail on any placeholder")
    p.add_argument("--no-pdf", action="store_true", help="skip the PDF checks")
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    paper = load_paper(args.paper)
    results = source_checks(paper, final=args.final)
    if not args.no_pdf:
        results.update(pdf_checks(paper, args.pdf or args.paper / "main.pdf", args.final))
    print(sentence_report(paper))
    bad = 0
    for name, fails in results.items():
        if fails:
            bad += 1
            print(f"FAIL {name}")
            for f in fails[:25]:
                print(f"     {f}")
            if len(fails) > 25:
                print(f"     ... and {len(fails) - 25} more")
        else:
            print(f"PASS {name}")
    mode = "final" if args.final else "draft"
    print(f"paper_check ({mode}): {len(results) - bad} passed, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
