"""M10: the R figure environment lives in its own pixi workspace (``figures/pixi.toml``).

The root manifest must stay untouched: every queue job starts with ``pixi run`` from the
repository root, and a changed root manifest could make pixi re-solve the main environment.
"""

import shutil
import subprocess

import pytest

from figures_helpers import MANIFEST, ROOT, run_figures_env

PACKAGES = ("ggplot2", "ggrepel", "readr", "dplyr", "tidyr", "scales")

pytestmark = pytest.mark.skipif(shutil.which("pixi") is None, reason="pixi is not on PATH")


def test_manifest_is_separate_and_pinned():
    text = MANIFEST.read_text()
    assert "conda-forge" in text and "linux-64" in text
    assert (ROOT / "figures" / "pixi.lock").is_file()
    for pkg in ("r-base", *(f"r-{p}" for p in PACKAGES)):
        line = next((ln for ln in text.splitlines() if ln.startswith(f"{pkg} ")), None)
        assert line is not None, f"{pkg} is not in figures/pixi.toml"
        version = line.split("=", 1)[1].strip().strip('"')
        assert version.startswith("==") and "*" not in version, f"{pkg} is not pinned: {line}"


def test_r_packages_load():
    r = run_figures_env("Rscript", "-e", "; ".join(f"library({p})" for p in PACKAGES))
    assert r.returncode == 0, r.stderr


def test_r_is_not_system_r():
    r = run_figures_env("Rscript", "-e", "cat(R.home())")
    assert r.returncode == 0, r.stderr
    assert str(ROOT / "figures" / ".pixi") in r.stdout


def test_root_manifest_unchanged():
    r = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "pixi.toml", "pixi.lock"],
                       cwd=ROOT, check=False)  # fmt: skip
    assert r.returncode == 0, "the root pixi.toml or pixi.lock differs from HEAD"
