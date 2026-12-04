import subprocess
import sys

import pytest

from nmu import paths

REPO = paths.repo_root()
SCRIPTS = sorted((REPO / "scripts").glob("*.py"))


def test_no_script_shadows_stdlib():
    """Python puts scripts/ first on the import path, so a clash would break libraries."""
    clashes = [s.name for s in SCRIPTS if s.stem in sys.stdlib_module_names]
    assert clashes == []


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda s: s.name)
def test_scripts_help(script):
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=REPO, capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr[-500:]
