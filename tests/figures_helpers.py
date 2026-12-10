"""Helpers for the M10 figure tests: run R from the separate pixi workspace ``figures/``."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "figures" / "pixi.toml"
FIXTURES = ROOT / "tests" / "fixtures" / "figures"


def figures_env(**extra: str) -> dict:
    """The current environment without the root pixi activation (it would leak into R)."""
    drop = ("PIXI_", "CONDA_", "R_HOME", "R_LIBS", "NMU_RESULTS_DIR", "NMU_FIGURES_OUT")
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    env.update(extra)
    return env


def run_figures_env(*args: str, env: dict | None = None,
                    timeout: int = 900) -> subprocess.CompletedProcess:  # fmt: skip
    """``pixi run --manifest-path figures/pixi.toml <args>`` from the repository root."""
    return subprocess.run(
        ["pixi", "run", "--manifest-path", str(MANIFEST), *args],
        cwd=ROOT, env=env or figures_env(), capture_output=True, text=True, timeout=timeout,
        check=False,
    )  # fmt: skip


def run_script(name: str, results: Path, out: Path) -> subprocess.CompletedProcess:
    """Run ``figures/fig_<name>.R`` on ``results`` and write into ``out``."""
    env = figures_env(NMU_RESULTS_DIR=str(results), NMU_FIGURES_OUT=str(out))
    return run_figures_env("Rscript", f"figures/fig_{name}.R", env=env)


def page_sizes(pdf: Path) -> list[tuple[float, float]]:
    """Every page size of ``pdf`` in inches (``pdfinfo``)."""
    r = subprocess.run(["pdfinfo", "-f", "1", "-l", "999", str(pdf)], capture_output=True,
                       text=True, check=True)  # fmt: skip
    sizes = re.findall(r"Page\s+\d+ size:\s+([\d.]+) x ([\d.]+) pts", r.stdout)
    return [(float(w) / 72, float(h) / 72) for w, h in sizes]


def fonts(pdf: Path) -> list[dict]:
    """``pdffonts`` rows as dicts (columns cut at the dashed rule, since types hold spaces)."""
    lines = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True,
                           check=True).stdout.splitlines()  # fmt: skip
    head, rule, rows = lines[0], lines[1], lines[2:]
    spans = [(m.start(), m.end()) for m in re.finditer(r"-+", rule)]
    names = [head[a:b].strip() for a, b in spans]
    out = []
    for row in rows:
        cells = [row[a:b + 1].strip() for a, b in spans]
        out.append(dict(zip(names, cells, strict=True)))
    return out
