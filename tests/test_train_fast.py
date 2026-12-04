"""Fast checks of the training wrapper helpers (no GPU, no data)."""

import pytest

from nmu import train as nt


def test_trim_results_drops_rows_after_checkpoint(tmp_path):
    csv = tmp_path / "results.csv"
    csv.write_text("epoch,loss\n1,5\n2,4\n3,3\n")
    nt._trim_results(csv, keep_rows=2)
    assert csv.read_text() == "epoch,loss\n1,5\n2,4\n"
    nt._trim_results(csv, keep_rows=5)  # nothing to drop
    assert csv.read_text() == "epoch,loss\n1,5\n2,4\n"


def test_last_row_metrics_are_numbers(tmp_path):
    csv = tmp_path / "results.csv"
    csv.write_text("                  epoch,      train/box_loss,  metrics/mAP50(B)\n1,2.5,0.1\n2,2.0,0.25\n")
    assert nt._last_row_metrics(csv) == {
        "epoch": 2.0, "train/box_loss": 2.0, "metrics/mAP50(B)": 0.25,
    }  # fmt: skip


def test_cli_values_are_typed():
    assert nt.parse_overrides(["--cache", "false", "--imgsz", "320", "--lr0", "0.02"]) == {
        "cache": False, "imgsz": 320, "lr0": 0.02,
    }  # fmt: skip
    with pytest.raises(ValueError):
        nt.parse_overrides(["--cache"])


def test_run_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("NM_DATA_ROOT", str(tmp_path))
    assert nt.run_dir("T", "x") == tmp_path / "runs" / "T" / "x"
