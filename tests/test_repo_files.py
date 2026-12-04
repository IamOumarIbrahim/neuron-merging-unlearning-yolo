import subprocess

import yaml

from nmu.paths import repo_root

ROOT = repo_root()


def test_license_is_agpl3():
    head = "\n".join((ROOT / "LICENSE").read_text().splitlines()[:6])
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in head
    assert "Version 3, 19 November 2007" in head


def test_citation_cff():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    for key in ("cff-version", "message", "title", "authors"):
        assert key in cff
    assert cff["authors"][0] == {"name": "neuron-merging-unlearning-yolo contributors"}
    assert cff["license"] == "AGPL-3.0-only"


def test_readme_sections():
    text = (ROOT / "README.md").read_text()
    positions = [text.find(h) for h in ("## Install", "## Reproduce", "## Results", "## Licence")]
    assert all(p >= 0 for p in positions)
    assert positions == sorted(positions)


def _grep(pattern, *excludes):
    cmd = ["git", "grep", "-n", "-I", "-e", pattern, "--", "."]
    cmd += [f":!{e}" for e in excludes]
    result = subprocess.run(cmd, check=False, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode in (0, 1), result.stderr  # 1 means no match
    return result.stdout


def test_no_private_paths_tracked():
    media = "/run" + "/media"
    private = "private" + "/"
    assert _grep(media, "docs/modules/") == ""
    assert _grep(private, ".gitignore", "docs/", "tests/test_repo_files.py") == ""
