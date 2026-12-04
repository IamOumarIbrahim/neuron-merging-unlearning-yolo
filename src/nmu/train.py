"""Training wrapper: shared recipe, resume, run log, in-memory model training."""

from __future__ import annotations

from pathlib import Path

import yaml

from nmu import paths


def load_recipe(path: Path | None = None) -> dict:
    """The shared training recipe (``configs/recipe.yaml`` unless ``path`` is given)."""
    path = Path(path) if path else paths.repo_root() / "configs" / "recipe.yaml"
    return yaml.safe_load(path.read_text())
