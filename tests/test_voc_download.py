import csv
import re
import zipfile

import pytest

from nmu.data import voc

EXPECTED_BYTES = {
    "VOCtrainval_06-Nov-2007.tar": 460_032_000,
    "VOCtest_06-Nov-2007.tar": 451_020_800,
    "VOCtrainval_11-May-2012.tar": 1_999_639_040,
}


def _tiny_archives(monkeypatch, sizes=None):
    """Replace the three real archives by tiny fake ones (sizes in bytes)."""
    sizes = sizes or {"a.tar": 10, "b.tar": 20, "c.tar": 30}
    table = {
        name: {"bytes": n, "url": f"https://primary.invalid/{name}", "fallback": None}
        for name, n in sizes.items()
    }
    monkeypatch.setattr(voc, "ARCHIVES", table)
    return table


def test_expected_table():
    assert {k: v["bytes"] for k, v in voc.ARCHIVES.items()} == EXPECTED_BYTES
    for name, spec in voc.ARCHIVES.items():
        assert spec["url"].startswith("https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/")
        assert spec["url"].endswith(name)
        assert spec["fallback"].startswith("https://github.com/ultralytics/assets/releases/")
        assert spec["fallback"].endswith(name.replace(".tar", ".zip"))


def test_sizes_checked(tmp_path, monkeypatch):
    table = _tiny_archives(monkeypatch)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.tar").write_bytes(b"x" * 4)  # truncated final file
    (raw / "b.tar.part").write_bytes(b"y" * 7)  # half-finished download
    calls = []

    def fake_fetch(url, part, expected):
        calls.append(url)
        part.write_bytes(b"z" * expected)

    monkeypatch.setattr(voc, "_fetch", fake_fetch)
    paths = voc.download(raw_dir=raw, csv_path=tmp_path / "src.csv")
    assert set(paths) == set(table)
    for name, spec in table.items():
        assert paths[name].stat().st_size == spec["bytes"]
    assert len(calls) == 3  # the truncated file was not accepted
    assert not list(raw.glob("*.part"))

    # second run: all good, nothing downloaded
    calls.clear()
    voc.download(raw_dir=raw, csv_path=tmp_path / "src.csv")
    assert calls == []


def test_wrong_size_after_download_is_error(tmp_path, monkeypatch):
    _tiny_archives(monkeypatch, {"a.tar": 10})

    def bad_fetch(url, part, expected):
        part.write_bytes(b"z" * (expected - 1))  # always truncated

    monkeypatch.setattr(voc, "_fetch", bad_fetch)
    with pytest.raises(RuntimeError, match="a.tar"):
        voc.download(raw_dir=tmp_path, csv_path=tmp_path / "src.csv")
    assert not (tmp_path / "a.tar").exists()  # a bad file is never kept as final


def test_fallback_used_and_logged(tmp_path, monkeypatch):
    table = _tiny_archives(monkeypatch, {"a.tar": 10})
    table["a.tar"]["fallback"] = "https://fallback.invalid/a.zip"
    tried = []

    def fetch(url, part, expected):
        tried.append(url)
        if "primary" in url:
            raise OSError("network down")
        with zipfile.ZipFile(part, "w") as z:  # the mirror serves a real zip
            z.writestr("x.txt", "hello")

    monkeypatch.setattr(voc, "_fetch", fetch)
    monkeypatch.setattr(voc, "_RETRIES", 1)
    csv_path = tmp_path / "src.csv"
    voc.download(raw_dir=tmp_path, csv_path=csv_path)
    assert tried[-1] == "https://fallback.invalid/a.zip"
    rows = list(csv.DictReader(csv_path.open()))
    assert rows[0]["url_used"] == "https://fallback.invalid/a.zip"


@pytest.mark.slow
def test_sources_csv():
    from nmu.paths import release_dir

    voc.download()
    rows = list(csv.DictReader((release_dir() / "voc_sources.csv").open()))
    assert [r["archive"] for r in rows] == sorted(EXPECTED_BYTES)
    assert len(rows) == 3
    for r in rows:
        assert int(r["bytes"]) == EXPECTED_BYTES[r["archive"]]
        assert re.fullmatch(r"[0-9a-f]{64}", r["sha256"])
        assert r["url_used"].startswith("https://")
