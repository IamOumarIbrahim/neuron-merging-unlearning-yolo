"""The only place that knows where data lives.

Heavy files live under the data root. The data root comes from the
``NM_DATA_ROOT`` environment variable, or from the ``.env`` file at the
repository root. The environment variable wins. The data root is never created
here: if the data disk is not mounted, we stop with a clear error.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "NM_DATA_ROOT"


def repo_root() -> Path:
    """Folder that holds ``pixi.toml``, found from this file (not from the cwd)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pixi.toml").is_file():
            return parent
    raise RuntimeError("Cannot find the repository root: no pixi.toml above " + __file__)


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _read_dotenv(path: Path) -> dict[str, str]:
    """Parse a simple ``KEY=value`` file: comments, blank lines, spaces, quotes."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = _strip_quotes(value.strip())
    return values


def data_root() -> Path:
    """Data root from ``NM_DATA_ROOT``, else from ``.env``. Never creates it."""
    raw = os.environ.get(ENV_VAR, "").strip()
    if not raw:
        raw = _read_dotenv(repo_root() / ".env").get(ENV_VAR, "").strip()
    if not raw:
        raise RuntimeError(
            f"{ENV_VAR} is not set. Set it as an environment variable, or put the line "
            f"{ENV_VAR}=<path> in the .env file at the repository root."
        )
    root = Path(raw).expanduser()
    if not root.is_dir():
        raise RuntimeError(
            f"{ENV_VAR} points to {root}, but this folder does not exist. "
            "Is the data disk mounted? The folder is not created automatically."
        )
    return root


def _sub(*parts: str) -> Path:
    path = data_root().joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def voc_dir() -> Path:
    return _sub("datasets", "voc")


def views_dir() -> Path:
    path = voc_dir() / "views"
    path.mkdir(parents=True, exist_ok=True)
    return path


def runs_dir() -> Path:
    return _sub("runs")


def ckpt_dir() -> Path:
    return _sub("checkpoints")


def weights_dir() -> Path:
    return _sub("weights")


def release_dir() -> Path:
    path = repo_root() / "release"
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_ultralytics() -> None:
    """Point Ultralytics at project-local settings and at the data root.

    The global settings in the home folder are never touched. Ultralytics reads
    ``YOLO_CONFIG_DIR`` when it is first imported, so if it was imported before
    with another folder, we stop instead of writing to the global file.
    """
    local = repo_root() / ".ultralytics"
    os.environ["YOLO_CONFIG_DIR"] = str(local)
    from ultralytics.utils import SETTINGS

    settings_file = Path(SETTINGS.file).resolve()
    if not settings_file.is_relative_to(local.resolve()):
        raise RuntimeError(
            f"Ultralytics already loaded settings from {settings_file}. "
            f"Set YOLO_CONFIG_DIR={local} before the first import (pixi does this), "
            "or call nmu.paths.setup_ultralytics() before importing ultralytics."
        )
    SETTINGS.update(
        datasets_dir=str(voc_dir().parent),
        weights_dir=str(weights_dir()),
        runs_dir=str(runs_dir()),
    )


def pretrained(name: str) -> Path:
    """Official Ultralytics weight under the data root. Downloads it if missing."""
    path = weights_dir() / name
    if not path.is_file():
        setup_ultralytics()
        from ultralytics.utils.downloads import attempt_download_asset

        attempt_download_asset(path)
        if not path.is_file():
            raise RuntimeError(f"Could not download the pretrained weight {name} to {path}.")
    return path
