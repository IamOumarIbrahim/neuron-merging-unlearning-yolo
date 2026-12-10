"""The mild and strong merge ratios (spec Section 9.7): the rule and the ratios file.

``configs/experiments/ratios.yaml`` (tracked) holds one entry per model, written by
the ratio-rule jobs of block B. Every job that needs mild or strong reads it at run
time. Tests point ``NMU_RATIOS_FILE`` at a temporary file.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

ENV = "NMU_RATIOS_FILE"
HEADER = (
    "# Mild and strong merge ratios per model (spec Section 9.7), written by the block B\n"
    "# ratio-rule jobs (scripts/pipeline_ratio_rule.py). Do not edit by hand.\n"
)


def path() -> Path:
    raw = os.environ.get(ENV, "").strip()
    if raw:
        return Path(raw)
    from nmu import paths

    return paths.repo_root() / "configs" / "experiments" / "ratios.yaml"


def read_all() -> dict:
    file = path()
    if not file.is_file():
        return {}
    return yaml.safe_load(file.read_text()) or {}


def entry(model: str) -> dict:
    """The decided entry of ``model``. Error if the ratio rule has not run yet."""
    data = read_all().get(model)
    if not data or "mild" not in data or "strong" not in data:
        raise RuntimeError(
            f"No mild and strong ratio for {model} in {path().name}: the ratio-rule job "
            f"B-{model}-ratio-rule must finish first."
        )
    return data


def value(model: str, text: str | float) -> float:
    """A ratio as given (``0.3``) or the decided ``mild`` or ``strong`` of ``model``."""
    if isinstance(text, (int, float)):
        return float(text)
    if text in ("mild", "strong"):
        return float(entry(model)[text])
    return float(text)


def mild_strong(model: str) -> tuple[float, float]:
    data = entry(model)
    return float(data["mild"]), float(data["strong"])


def write_entry(model: str, data: dict) -> None:
    """Set the entry of ``model`` (other models are kept). Written to a temporary file,
    then renamed."""
    file = path()
    file.parent.mkdir(parents=True, exist_ok=True)
    allv = read_all()
    allv[model] = data
    tmp = file.with_name(file.name + ".tmp")
    tmp.write_text(HEADER + yaml.safe_dump(allv, sort_keys=False))
    tmp.replace(file)


def decide(
    retrain_map: float, val_maps: dict[float, float], mild_drop: float, strong_drop: float
) -> tuple[float, float, dict[float, float]]:
    """The rule. ``val_maps`` maps p to the validation mAP50-95 (0 to 1) of R→M with
    recovery. The drop is in points: ``100 * (retrain_map - map)``.

    Mild = the largest p with a drop of at most ``mild_drop``, strong = the largest p
    with a drop of at most ``strong_drop``. If no p qualifies, 0.1. Strong is never
    below mild. Returns (mild, strong, drops).
    """
    drops = {float(p): 100.0 * (float(retrain_map) - float(m)) for p, m in val_maps.items()}
    eps = 1e-9

    def largest(limit: float) -> float:
        ok = [p for p, d in drops.items() if d <= limit + eps]
        return max(ok) if ok else 0.1

    mild = largest(mild_drop)
    strong = max(largest(strong_drop), mild)
    return mild, strong, drops
