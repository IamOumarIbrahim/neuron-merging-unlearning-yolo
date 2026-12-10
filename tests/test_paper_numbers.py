"""scripts/paper_numbers.py: generated macros and the headline table (M11a)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import pytest

from nmu import paths

REPO = paths.repo_root()
SCRIPT = REPO / "scripts" / "paper_numbers.py"
FIXTURE = REPO / "tests" / "fixtures" / "paper" / "results"


def run(results, out, env_extra=None):
    env = dict(os.environ, **(env_extra or {}))
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--results", str(results), "--out", str(out)],
        cwd=REPO, capture_output=True, text=True, timeout=120, check=False, env=env,
    )  # fmt: skip


def macros(text: str) -> dict[str, str]:
    """name -> body of every \\newcommand in a generated file."""
    found = {}
    for m in re.finditer(r"^\\newcommand\{\\(\w+)\}\{(.*)\}$", text, flags=re.MULTILINE):
        found[m.group(1)] = m.group(2)
    return found


@pytest.fixture
def built(tmp_path):
    res = tmp_path / "results"
    shutil.copytree(FIXTURE, res)
    out = tmp_path / "generated"
    r = run(res, out)
    assert r.returncode == 0, r.stderr[-2000:]
    return res, out, macros((out / "numbers.tex").read_text())


def test_values_rounded(built):
    _, _, m = built
    assert m["nmuYoloVEightFTMap"] == "45.7"  # points: one decimal
    assert m["nmuYoloVEightFTMapLow"] == "45.0"
    assert m["nmuYoloVEightFTAuc"] == "0.50"  # AUC: two decimals
    assert m["nmuYoloVEightFTTimeRatio"] == "0.08"  # ratio: two decimals
    assert m["nmuYoloVEightRetrainingTimeRatio"] == "1.00"
    assert m["nmuYoloVEightFTParams"] == "3.01"  # millions
    assert m["nmuYoloVEightFTSeeds"] == "5"


def test_negative_numbers_use_a_minus_sign(built):
    _, _, m = built
    assert m["nmuYoloVEightFTBlp"] == r"\textminus{}0.5"  # -0.45 is stored just below -0.45
    assert m["nmuYoloVEightFTBlpLow"] == r"\textminus{}1.2"


def test_missing_value_prints_missing(built):
    _, _, m = built
    assert m["nmuYoloVEightSSDMap"] == r"\nmuMissing{YoloVEightSSDMap}"
    assert m["nmuYoloElevenFTMap"] == r"\nmuMissing{YoloElevenFTMap}"
    # an empty cell never becomes 0 or an empty string
    assert all(body not in ("", "0", "0.0", "nan") for body in m.values())


def test_missing_file_prints_missing(tmp_path):
    res = tmp_path / "results"
    shutil.copytree(FIXTURE, res)
    (res / "headline_yolo11n.csv").unlink()
    (res / "hypotheses.csv").unlink()
    out = tmp_path / "generated"
    r = run(res, out)
    assert r.returncode == 0, r.stderr[-2000:]
    m = macros((out / "numbers.tex").read_text())
    assert m["nmuYoloElevenFTMap"] == r"\nmuMissing{YoloElevenFTMap}"
    assert m["nmuHOneOneDecision"] == r"\nmuMissing{HOneOneDecision}"
    assert "missing file" in r.stdout


def test_names_are_letters_only(built):
    _, out, m = built
    assert all(re.fullmatch(r"nmu[A-Za-z]+", name) for name in m)
    text = (out / "numbers.tex").read_text()
    assert len(m) == text.count("\\newcommand")  # every definition was parsed


def test_hypotheses(built):
    _, _, m = built
    assert m["nmuHOneOneDecision"] == "supported"
    assert m["nmuHOneOnePHolm"] == r"\textless{}0.001"
    assert m["nmuHOneOneYoloVEightFTEstimate"] == r"\textminus{}0.3"
    assert m["nmuHOneOneYoloVEightFTPHolm"] == "0.037"
    assert m["nmuHOneThreeYoloVEightPTwentyEstimate"] == "12.3"
    assert m["nmuHOneThreeYoloVEightStrongRecEstimate"] == r"\nmuMissing{HOneThreeYoloVEightStrongRecEstimate}"
    assert m["nmuHThreeThreeYoloVEightEstimate"] == "0.41"  # Spearman rho: two decimals
    assert m["nmuHThreeThreeDecision"] == "inconclusive"


def test_setup_numbers(built):
    _, _, m = built
    assert m["nmuTrainImages"] == "14,896"
    assert m["nmuTestBoxes"] == "12,032"
    assert m["nmuForgetImagesTen"] == "1,490"
    assert m["nmuForgetImagesFive"] == "745"
    assert m["nmuForgetImagesTwenty"] == "2,979"
    assert m["nmuRetrainHoursYoloVEight"] == "1.8"  # mean of 6300 s and 6500 s
    assert m["nmuRetrainHoursYoloEleven"] == r"\nmuMissing{RetrainHoursYoloEleven}"


def test_relapse_strong(built):
    _, _, m = built
    assert m["nmuRelapseYoloVEightFTStrong"] == "2.3"
    assert m["nmuRelapseYoloVEightFTStrongHigh"] == "4.2"
    # uniform flips are not the headline setting
    assert m["nmuRelapseYoloVEightSCRUBStrong"] == r"\nmuMissing{RelapseYoloVEightSCRUBStrong}"


def test_table_uses_macros_only(built):
    _, out, m = built
    table = (out / "table_headline.tex").read_text()
    body = table.split("\\midrule", 1)[1]
    used = set(re.findall(r"\\(nmu[A-Za-z]+)", body))
    assert "nmuYoloVEightFTMap" in used and "nmuYoloElevenINTFourTimeRatio" in used
    assert used <= set(m)  # every macro in the table is defined
    # no typed number in a data cell (the first cell is the row label, such as INT8)
    rows = [line for line in body.splitlines() if line.endswith("\\\\")]
    assert len(rows) == 14
    for line in rows:
        data = line.split("&", 1)[1]
        assert not re.search(r"\d", re.sub(r"\\[A-Za-z]+", "", data)), line
    assert table.count("\\\\") >= 15  # header plus 14 rows


def test_deterministic(tmp_path, built):
    res, out, _ = built
    out2 = tmp_path / "again"
    assert run(res, out2).returncode == 0
    for name in ("numbers.tex", "table_headline.tex"):
        assert (out / name).read_bytes() == (out2 / name).read_bytes()


def test_never_reads_the_data_root(tmp_path, built):
    res, _, _ = built
    out = tmp_path / "noroot"
    r = run(res, out, {"NM_DATA_ROOT": str(tmp_path / "does-not-exist")})
    assert r.returncode == 0
    assert not (tmp_path / "does-not-exist").exists()
    source = SCRIPT.read_text()
    assert "NM_DATA_ROOT" not in source and "nmu.paths" not in source
