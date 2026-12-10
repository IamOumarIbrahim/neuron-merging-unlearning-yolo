"""Model IDs of blocks B, C, D and L, and the small parsers they need.

Every model is named by an ID, never by a path (the running queue runner fills in
only ``{views_dir}``). The scripts turn IDs into paths with ``nmu.paths``.

==========================  ===================================================
``T-<m>-<view>-e<E>``       block T training run, ``runs_dir()/T/<id>/weights/last.pt``
``A-<m>-<flip>-<u>-sel``    block A unlearned model, ``ckpt_dir()/A/<id>/model.pt``
``K-<source>-...``          compressed model (``k_id``), ``ckpt_dir()/K/<id>/``
``U-<u>-<K id>``            a compressed model unlearned with method ``u`` (``M→U``),
                            ``ckpt_dir()/U/<id>/model.pt``
==========================  ===================================================

A compressed-model ID is canonical: one ID per (source model, compression
setting), so every block reuses the same folder for the same model::

    K-<source>-<method>-<repair>-p<PP>[-G1g5][-<region>][-rec-<view>]
    K-<source>-int8        K-<source>-int4

This module imports nothing heavy, so the job generators stay fast.
"""

from __future__ import annotations

import math
import re

QUANT = ("int8", "int4")
REGIONS = ("all", "backbone", "neck", "head")
SYMBOLIC = ("mild", "strong")
PIPELINES = ("RM", "UM", "MU", "OM")
_FLIP = re.compile(r"([a-z]+)_r(\d{2})_s(\d+)")
_DESIGN = re.compile(r"(G1|G2):(\d+)")


def parse_flip(flip: str) -> tuple[str, int, int]:
    """``confusion_r10_s3`` -> ("confusion", 10, 3). Kept local: no import of nmu.flips."""
    m = _FLIP.fullmatch(flip)
    if not m:
        raise ValueError(f"{flip!r} is not a flip-set ID such as confusion_r10_s0.")
    return m[1], int(m[2]), int(m[3])


def flip_id(flip_type: str, rate: int, seed: int) -> str:
    return f"{flip_type}_r{int(rate):02d}_s{int(seed)}"


def retain_view(flip: str) -> str:
    """The retain view (retraining data) of a flip set: ``retain_r<rate>_s<seed>``."""
    _, rate, seed = parse_flip(flip)
    return f"retain_r{rate:02d}_s{seed}"


def train_id(model: str, view: str, epochs: int = 100) -> str:
    """Block T run ID (equal to its job ID)."""
    return f"T-{model}-{view}-e{int(epochs)}"


def unlearned_id(model: str, flip: str, method: str) -> str:
    """Block A unlearned model with the tuned setting (equal to its job ID)."""
    return f"A-{model}-{flip}-{method}-sel"


def tune_job_id(model: str, flip_type: str, method: str) -> str:
    """Block A tuning job of a model, flip type and method."""
    return f"A-{model}-{flip_type}-tune-{method}"


def ratio_rule_id(model: str) -> str:
    """The ratio-rule job of a model (block B, priority 10)."""
    return f"B-{model}-ratio-rule"


def model_of(model_id: str) -> str:
    """``yolov8n`` or ``yolo11n`` from any model ID (T, A, K or U)."""
    if model_id.startswith("K-"):
        return model_of(model_id[2:])
    if model_id.startswith("U-"):
        return model_of(model_id.split("-", 2)[2])
    kind, _, rest = model_id.partition("-")
    if kind not in ("T", "A") or not rest:
        raise ValueError(f"{model_id!r} is not a model ID (T-, A-, K- or U-).")
    return rest.split("-", 1)[0]


def p_tag(p: float) -> str:
    """0.3 -> ``p30``, 0.05 -> ``p05``."""
    value = round(float(p) * 100)
    if not 0 <= value < 100 or not math.isclose(value, float(p) * 100, abs_tol=1e-6):
        raise ValueError(f"Ratio {p} is not a whole percentage in [0, 100).")
    return f"p{value:02d}"


def parse_variant(variant: str) -> tuple[str, str]:
    """``fold-ar`` -> ("fold", "ar"), ``int8`` -> ("int8", "none")."""
    if variant in QUANT:
        return variant, "none"
    method, sep, repair = variant.partition("-")
    if not sep or not method or not repair:
        raise ValueError(f"{variant!r} is not a variant such as fold-ar or int8.")
    return method, repair


def variant_of(method: str, repair: str) -> str:
    return method if method in QUANT else f"{method}-{repair}"


def parse_design(text: str | None) -> dict | None:
    """``G1:5`` -> {"type": "G1", "g": 5}. ``None`` stays ``None``."""
    if text is None:
        return None
    m = _DESIGN.fullmatch(text)
    if not m:
        raise ValueError(f"{text!r} is not a group-size design such as G1:5 or G2:10.")
    return {"type": m[1], "g": int(m[2])}


def design_text(design: dict | None) -> str | None:
    return None if design is None else f"{design['type']}:{int(design['g'])}"


def k_id(
    source: str,
    method: str,
    repair: str,
    p: float | None,
    *,
    design: dict | None = None,
    region: str = "all",
    rec: str | None = None,
) -> str:
    """The canonical compressed-model ID (see the module docstring)."""
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}, got {region!r}.")
    if method in QUANT:
        if design is not None or region != "all" or repair != "none":
            raise ValueError(f"{method} has no design, region or repair.")
        out = f"K-{source}-{method}"
    else:
        if p is None:
            raise ValueError(f"{method} needs a ratio p.")
        out = f"K-{source}-{method}-{repair}-{p_tag(p)}"
        if design is not None:
            out += f"-{design['type']}g{int(design['g'])}"
        if region != "all":
            out += f"-{region}"
    if rec is not None:
        out += f"-rec-{rec}"
    return out


def unit_id(model: str, flip: str) -> str:
    """A block C and D unit: one model and one flip set, ``yolov8n-confusion_r10_s0``."""
    parse_flip(flip)
    return f"{model}-{flip}"


def parse_unit(unit: str) -> tuple[str, str]:
    """``yolov8n-confusion_r10_s0`` -> ("yolov8n", "confusion_r10_s0")."""
    model, sep, flip = unit.partition("-")
    if not sep:
        raise ValueError(f"{unit!r} is not a unit such as yolov8n-confusion_r10_s0.")
    parse_flip(flip)
    return model, flip


def mu_id(method: str, k: str) -> str:
    """The ``M→U`` model: compressed model ``k`` unlearned with ``method``."""
    return f"U-{method}-{k}"
