import os
from pathlib import Path

import pytest

from nmu import paths


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """A fake repository root, so tests control which .env is read."""
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    monkeypatch.delenv("NM_DATA_ROOT", raising=False)
    return repo


def test_env_var_wins(fake_repo, tmp_path, monkeypatch):
    a = tmp_path / "A"
    b = tmp_path / "B"
    a.mkdir()
    b.mkdir()
    (fake_repo / ".env").write_text(f"NM_DATA_ROOT={b}\n")
    monkeypatch.setenv("NM_DATA_ROOT", str(a))
    assert paths.data_root() == a


@pytest.mark.parametrize("fmt", ['NM_DATA_ROOT = "{p}"', "NM_DATA_ROOT='{p}'", "NM_DATA_ROOT={p}"])
def test_dotenv_fallback(fake_repo, tmp_path, fmt):
    b = tmp_path / "B"
    b.mkdir()
    (fake_repo / ".env").write_text("# a comment\n\n" + fmt.format(p=b) + "\n")
    assert paths.data_root() == b


def test_empty_env_var_falls_back_to_dotenv(fake_repo, tmp_path, monkeypatch):
    b = tmp_path / "B"
    b.mkdir()
    (fake_repo / ".env").write_text(f"NM_DATA_ROOT={b}\n")
    monkeypatch.setenv("NM_DATA_ROOT", "")
    assert paths.data_root() == b


def test_missing_root_raises(fake_repo, tmp_path, monkeypatch):
    gone = tmp_path / "not_mounted"
    monkeypatch.setenv("NM_DATA_ROOT", str(gone))
    with pytest.raises(RuntimeError, match="NM_DATA_ROOT"):
        paths.data_root()
    assert not gone.exists()


def test_subdirs_do_not_create_missing_root(fake_repo, tmp_path, monkeypatch):
    gone = tmp_path / "not_mounted"
    monkeypatch.setenv("NM_DATA_ROOT", str(gone))
    for fn in (paths.voc_dir, paths.runs_dir, paths.ckpt_dir, paths.weights_dir):
        with pytest.raises(RuntimeError):
            fn()
    assert not gone.exists()


def test_unset_raises(fake_repo):
    with pytest.raises(RuntimeError, match="NM_DATA_ROOT"):
        paths.data_root()


def test_subdirs_under_root(fake_repo, tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("NM_DATA_ROOT", str(root))
    for d in (paths.voc_dir(), paths.runs_dir(), paths.ckpt_dir(), paths.weights_dir()):
        assert d.is_dir()
        assert d.is_relative_to(root)
    assert paths.voc_dir() == root / "datasets" / "voc"
    assert paths.views_dir() == root / "datasets" / "voc" / "views"
    assert paths.release_dir() == fake_repo / "release"


def test_repo_root_independent_of_cwd(tmp_path, monkeypatch):
    before = paths.repo_root()
    monkeypatch.chdir(tmp_path)
    assert paths.repo_root() == before
    assert (before / "pixi.toml").is_file()


def test_real_data_root_writable():
    root = paths.data_root()
    assert root.is_dir()
    probe = root / ".nmu_write_probe"
    probe.write_text("ok")
    assert probe.read_text() == "ok"
    probe.unlink()


def test_ultralytics_isolated():
    from ultralytics.utils import SETTINGS

    home_file = Path.home() / ".config" / "Ultralytics" / "settings.json"
    before = home_file.read_bytes() if home_file.exists() else None
    paths.setup_ultralytics()
    assert Path(SETTINGS["weights_dir"]).is_relative_to(paths.data_root())
    assert Path(SETTINGS["runs_dir"]) == paths.runs_dir()
    assert Path(SETTINGS["datasets_dir"]) == paths.voc_dir().parent
    assert Path(SETTINGS.file).is_relative_to(paths.repo_root() / ".ultralytics")
    after = home_file.read_bytes() if home_file.exists() else None
    assert before == after


@pytest.mark.slow
def test_pretrained_download():
    p = paths.pretrained("yolov8n.pt")
    assert p.is_file()
    assert p.is_relative_to(paths.weights_dir())
    assert os.path.getsize(p) > 1_000_000
