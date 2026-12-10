"""scripts/paper_check.py: the writing checks of the paper (M11a).

Each check passes on the clean fixture paper (tests/fixtures/paper/clean) and fails on a
copy that breaks it. PDF checks run on small PDFs built with pdflatex, or on fake
pdfinfo and pdffonts output.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from nmu import paths

REPO = paths.repo_root()
SCRIPT = REPO / "scripts" / "paper_check.py"
CLEAN = REPO / "tests" / "fixtures" / "paper" / "clean"

spec = importlib.util.spec_from_file_location("paper_check", SCRIPT)
pc = importlib.util.module_from_spec(spec)
sys.modules["paper_check"] = pc
spec.loader.exec_module(pc)

needs_latex = pytest.mark.skipif(shutil.which("pdflatex") is None, reason="no pdflatex")


@pytest.fixture
def paper(tmp_path):
    dst = tmp_path / "paper"
    shutil.copytree(CLEAN, dst)
    return dst


def edit(paper, rel, old, new):
    f = paper / rel
    text = f.read_text()
    assert old in text, f"{old!r} not in {rel}"
    f.write_text(text.replace(old, new, 1))


def source_failures(paper, final=False):
    p = pc.load_paper(paper)
    return pc.source_checks(p, final=final)


def failed(results):
    return {name for name, fails in results.items() if fails}


# --- source checks on the clean fixture ------------------------------------------------


def test_clean_fixture_passes(paper):
    res = source_failures(paper)
    assert failed(res) == set(), res


def test_reading_order(paper):
    p = pc.load_paper(paper)
    assert [d.rel for d in p.docs] == [
        "sections/abstract.tex", "sections/introduction.tex", "sections/results.tex"]  # fmt: skip
    assert p.docs[0].scope == "abstract" and p.docs[1].scope == "body"


def test_clean_strips_latex():
    raw = (
        "Text with a reference \\cite{a,b} and a figure Fig.~\\ref{fig:x}. % comment; here\n"
        "Math $x_1 = 2; y$ and \\textbf{bold} words.\n"
        "\\begin{equation}\n a = 1 \\label{eq:a}\n\\end{equation}\n"
    )
    out = pc.clean(raw)
    assert out.count("\n") == raw.count("\n")  # line numbers stay right
    assert "a,b" not in out and "fig:x" not in out and "comment" not in out
    assert ";" not in out and "=" not in out and "bold words" in out
    kept = pc.clean(raw, keep_math=True)
    assert "2" in kept and "fig:x" not in kept


# --- each check fails on a broken copy --------------------------------------------------


def test_semicolon_fails(paper):
    edit(paper, "sections/introduction.tex", "the order of the study.", "the order; of the study.")
    res = source_failures(paper)
    assert failed(res) == {"semicolons"}
    assert "sections/introduction.tex:4" in res["semicolons"][0]


def test_semicolon_in_math_or_comment_is_ignored(paper):
    edit(paper, "sections/introduction.tex", "of the study.", "of the study $a;b$. % x; y")
    assert failed(source_failures(paper)) == set()


def test_long_sentence_fails(paper):
    long = " ".join(["word"] * 40)
    edit(paper, "sections/introduction.tex", "Detectors learn", f"The {long} detectors learn")
    res = source_failures(paper)
    assert failed(res) == {"sentence length"}
    assert "over 35 words" in res["sentence length"][0]


def test_mean_sentence_length_fails(paper):
    text = " ".join(["Word"] + ["word"] * 26) + ".\n"
    (paper / "sections" / "introduction.tex").write_text(
        "\\section{Introduction}\nWe measure the bad-label preference (BLP).\n"
        "Our research questions (RQs) and RQ1 are listed.\n" + text * 60
    )  # fmt: skip
    res = source_failures(paper)
    assert "sentence length" in failed(res)
    assert any("mean" in f for f in res["sentence length"])


def test_sentence_report(paper):
    p = pc.load_paper(paper)
    report = pc.sentence_report(p)
    assert "mean" in report and "sections/abstract.tex:" in report


def test_unknown_abbreviation_fails(paper):
    edit(paper, "sections/introduction.tex", "of each model.", "of each model on the GPU.")
    res = source_failures(paper)
    assert failed(res) == {"abbreviations"}
    assert "GPU" in res["abbreviations"][0] and "acronyms.yaml" in res["abbreviations"][0]


def test_short_form_before_long_form_fails(paper):
    edit(paper, "sections/introduction.tex", "wrong labels \\cite", "wrong labels and a high BLP \\cite")
    res = source_failures(paper)
    assert failed(res) == {"abbreviations"}
    assert "first use" in res["abbreviations"][0]


def test_long_form_after_definition_fails(paper):
    edit(paper, "sections/introduction.tex", "A low BLP means", "A low bad-label preference means")
    res = source_failures(paper)
    assert failed(res) == {"abbreviations"}
    assert "long form" in res["abbreviations"][0]


def test_abstract_and_body_define_their_own(paper):
    # the abstract defines BLP, so the body must define it again
    edit(paper, "sections/introduction.tex", "the bad-label preference (BLP)", "the BLP")
    res = source_failures(paper)
    assert failed(res) == {"abbreviations"}


def test_caption_counts_in_reading_order(paper):
    # a caption that uses a short form before the text defines it fails
    edit(paper, "sections/introduction.tex",
         "\\caption{Gap in BLP", "\\caption{Gap in TCR")  # fmt: skip
    edit(paper, "acronyms.yaml", "  SSD:", "  TCR: test confusion rate\n  SSD:")
    res = source_failures(paper)
    assert failed(res) == {"abbreviations"}
    assert "TCR" in res["abbreviations"][0]


def test_title_rules(paper):
    edit(paper, "main.tex", "Residue of Bad Labels", "Residue: Bad Labels")
    assert failed(source_failures(paper)) == {"title"}


def test_title_too_short(paper):
    edit(paper, "main.tex", "Residue of Bad Labels After Unlearning and Neuron Merging in YOLO Detectors", "Bad Labels in YOLO")  # fmt: skip
    assert failed(source_failures(paper)) == {"title"}


def test_title_maths_and_footnote(paper):
    edit(paper, "main.tex", "in YOLO Detectors}", "in YOLO Detectors $x$\\thanks{x}}")
    res = source_failures(paper)
    assert failed(res) == {"title"} and len(res["title"]) == 2


def test_abstract_rules(paper):
    edit(paper, "sections/abstract.tex", "at fixed rates.", "at rates $r$ \\cite{x}.")
    res = source_failures(paper)
    assert failed(res) == {"abstract"} and len(res["abstract"]) == 2


def test_abstract_length(paper):
    f = paper / "sections" / "abstract.tex"
    lines = f.read_text().splitlines()
    f.write_text("\n".join(lines[:6] + lines[-3:]) + "\n")
    res = source_failures(paper)
    assert "abstract" in failed(res) and "words" in res["abstract"][0]


def test_typed_number_in_results_fails(paper):
    edit(paper, "sections/results.tex", "of \\nmuYoloVEightFTBlp{} points", "of 2.5 points")
    res = source_failures(paper)
    assert failed(res) == {"typed numbers"}
    assert "sections/results.tex:3" in res["typed numbers"][0]


def test_typed_number_in_math_fails(paper):
    edit(paper, "sections/results.tex", "of \\nmuYoloVEightFTBlp{} points", "of $2.5$ points")
    assert failed(source_failures(paper)) == {"typed numbers"}


def test_numbers_allowed_in_names_refs_and_setup(paper):
    # H1.2, RQ1, YOLOv8n and Fig.~\ref are in results.tex already. The introduction may
    # type setup numbers ("5 seeds").
    assert "5 seeds" in (paper / "sections" / "introduction.tex").read_text()
    assert failed(source_failures(paper)) == set()


def test_final_fails_on_placeholders(paper):
    res = source_failures(paper, final=True)
    msgs = " ".join(res["placeholders"])
    assert "YoloVEightSSDBlp" in msgs  # a used macro that is still missing
    assert "fig_side_by_side" in msgs  # a pending figure


def test_final_fails_on_todo(paper):
    edit(paper, "sections/results.tex", "\\subsection", "\\nmuTodo{Write RQ1.}\n\\subsection")
    res = source_failures(paper, final=True)
    assert any("nmuTodo" in f for f in res["placeholders"])
    assert "placeholders" not in failed(source_failures(paper, final=False))


def test_final_passes_without_placeholders(paper):
    edit(paper, "generated/numbers.tex", "\\nmuMissing{YoloVEightSSDBlp}", "3.1")
    figs = paper.parent / "figures"
    figs.mkdir()
    (figs / "fig_side_by_side.pdf").write_bytes(b"%PDF-1.4\n")
    assert failed(source_failures(paper, final=True)) == set()


# --- PDF checks -----------------------------------------------------------------------

PDFINFO = """Title:           x
Pages:           7
Page size:       595.276 x 841.89 pts (A4)
"""
PDFFONTS = """name                                 type              encoding         emb sub uni object ID
------------------------------------ ----------------- ---------------- --- --- --- ---------
ABCDEF+NimbusRomNo9L-Regu            Type 1            Custom           yes yes no       4  0
Helvetica                            Type 1            Standard         no  no  no       9  0
"""


def test_pages_rule():
    assert pc.check_pages(PDFINFO) == ["7 pages, the limit is 6"]
    assert pc.check_pages(PDFINFO.replace("7", "6")) == []
    assert pc.check_pages(PDFINFO.replace("6", "6").replace("(A4)", "(letter)").replace(
        "595.276 x 841.89", "612 x 792")) != []  # fmt: skip


def test_fonts_rule():
    assert pc.check_fonts(PDFFONTS) == ["font not embedded: Helvetica"]
    assert pc.check_fonts(PDFFONTS.replace("Standard         no ", "Standard         yes")) == []


def test_pdf_abbreviation_order():
    acr = {"BLP": "bad-label preference"}
    names = {"YOLO"}
    ok = "Title YOLO\nAbstract—We use the bad-label preference (BLP). BLP is low.\nI. I NTRODUCTION\nThe bad-label preference (BLP) and BLP.\nR EFERENCES\n[1] BLP"
    assert pc.check_pdf_abbreviations(ok, acr, names) == []
    bad = ok.replace("I. I NTRODUCTION\n", "I. I NTRODUCTION\nFig. 1. BLP gap.\n")
    fails = pc.check_pdf_abbreviations(bad, acr, names)
    assert len(fails) == 1 and "BLP" in fails[0] and "body" in fails[0]


def test_pdf_placeholders():
    assert pc.check_pdf_placeholders("a [?] b figure pending: fig_x [TODO] c") == [
        "PDF shows [?] (a missing number)", "PDF shows a pending figure",
        "PDF shows a [TODO] box"]  # fmt: skip
    assert pc.check_pdf_placeholders("clean text") == []


def latex(tmp_path, body, name="doc"):
    tex = tmp_path / f"{name}.tex"
    tex.write_text("\\documentclass[a4paper]{article}\n\\begin{document}\n" + body
                   + "\n\\end{document}\n")  # fmt: skip
    subprocess.run(["pdflatex", "-interaction=nonstopmode", tex.name], cwd=tmp_path,
                   capture_output=True, check=True, timeout=120)  # fmt: skip
    return tmp_path / f"{name}.pdf"


@pytest.fixture
def latex_dir():
    """A build folder under the repository's ignored .pytest_cache.

    On this PC pdflatex fails in any folder below a mode-700 folder in /tmp (such as
    pytest's own tmp_path), because a stale FUSE mount in /tmp makes its getcwd fallback
    fail. A folder in the repository avoids that.
    """
    base = REPO / ".pytest_cache"
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix="paper-check-") as d:
        yield Path(d)


@needs_latex
def test_pdf_tools_on_real_pdfs(latex_dir):
    tmp_path = latex_dir
    short = latex(tmp_path, "Hello.", "short")
    long = latex(tmp_path, "\n\\newpage\n".join(["Page."] * 7), "long")
    assert pc.check_pages(pc.run_tool("pdfinfo", short)) == []
    assert pc.check_pages(pc.run_tool("pdfinfo", long)) == ["7 pages, the limit is 6"]
    assert pc.check_fonts(pc.run_tool("pdffonts", short)) == []
    assert "Hello" in pc.pdf_text(short)


def test_latex_log_rules(tmp_path):
    log = tmp_path / "main.log"
    log.write_text("Overfull \\hbox (12.5pt too wide) in paragraph at lines 3--4\n"
                   "Overfull \\hbox (0.4pt too wide) in paragraph at lines 9--9\n"
                   "LaTeX Warning: Citation `x' on page 1 undefined on input line 5.\n")  # fmt: skip
    fails = pc.check_log(log)
    assert len(fails) == 2
    assert any("12.5pt" in f for f in fails) and any("undefined" in f for f in fails)
    log.write_text("Overfull \\hbox (0.4pt too wide) in paragraph at lines 9--9\n")
    assert pc.check_log(log) == []


def test_script_exit_codes(paper, tmp_path):
    def run(*extra):
        return subprocess.run([sys.executable, str(SCRIPT), "--paper", str(paper),
                               "--no-pdf", *extra], capture_output=True, text=True,
                              timeout=120, check=False)  # fmt: skip

    ok = run()
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "PASS" in ok.stdout and "mean" in ok.stdout
    assert run("--final").returncode == 1
    edit(paper, "sections/introduction.tex", "of the study.", "of the; study.")
    bad = run()
    assert bad.returncode == 1 and "FAIL semicolons" in bad.stdout
