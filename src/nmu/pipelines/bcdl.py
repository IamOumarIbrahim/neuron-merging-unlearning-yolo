"""Job generators of blocks B, C, D and L (spec Sections 9.7, 9.8, 10.2, 13 and 14).

Each generator reads its block YAML file (``configs/experiments/<B|C|D|L>.yaml``)
and returns queue jobs. Every command names models by ID (``nmu.pipelines.ids``)
and holds no path: the running queue runner fills in only ``{views_dir}``.

Job kinds and their IDs:

===================  ======================================  ===========================
kind                 job ID                                  script
===================  ======================================  ===========================
ratio rule           ``B-<m>-ratio-rule``                    ``pipeline_ratio_rule.py``
ratio sweep          ``S-<flip>-<source>-<variant>``         ``pipeline_compress.py``
mild and strong      ``S-<flip>-<source>-<variant>-ms``      ``pipeline_compress.py``
designs, regions     ``G-<flip>-<source>``                   ``pipeline_compress.py``
recovery (B)         ``B-rec-<source>-<variant>-<ratio>``    ``pipeline_compress.py``
order pipeline (C)   ``C-<pipe>-<unit>-<variant>-<ratio>[-rec][-<u>]``  ``pipeline_order.py``
projection (D)       ``D-<unit>-projection``                 ``pipeline_projection.py``
efficiency (L)       ``L-<m>-<arch>``                        ``pipeline_latency.py``
===================  ======================================  ===========================

Sweep and design jobs have block-free IDs (``S-``, ``G-``): block D shares the
jobs of the block B original models (class-confusion 10%, seeds 0 to 2) and of their
retraining models. Both blocks build those jobs with the same function and the same
settings, so the command is the same and ``QueueStore.add`` skips the second copy.
A shared job does what both blocks need: full evaluation at every point (block B)
and the compressed-retraining reference at mild and strong (block D).

Evaluation of a point:

* full parts: ``test, forget, control, agreement``. ``agree_f1_raw`` is the agreement
  with the plain retraining model (``--ref``). At mild and strong, with ``--cref``,
  ``agree_f1`` is the agreement with the compressed retraining model of the same
  setting (blocks C and D).
* other points: ``--other-parts`` (``forget``, or ``test,forget`` for the
  compressed retraining models of the design sweep).

Mild and strong are read at run time from ``configs/experiments/ratios.yaml``, never
here. Every job that reads them depends on the ratio-rule job of its model.

This module imports only ``nmu.queue.store`` and ``nmu.pipelines.ids``.
"""

from __future__ import annotations

from collections import Counter

from nmu.pipelines import ids
from nmu.queue.store import Job

PY = ["pixi", "run", "python"]
FULL = ("test", "forget", "control", "agreement")
_GROUPS: dict[tuple[str, str], str] = {}  # (block, job id) -> group, filled by the generators


def group_of(block: str, job_id: str) -> str:
    """The group of a job of block B, C, D or L (after its generator has run)."""
    try:
        return _GROUPS[(block, job_id)]
    except KeyError:
        raise ValueError(f"{job_id!r} is not a known job of block {block}.") from None


def _check_unique(block: str, jobs: list[Job]) -> list[Job]:
    counts = Counter(j.id for j in jobs)
    duplicates = sorted(i for i, n in counts.items() if n > 1)
    if duplicates:
        raise ValueError(f"Block {block} lists the same job twice: {duplicates[:5]}")
    return jobs


def _job(block, group, job_id, script, args, deps, hours, priority) -> Job:
    cmd = [*PY, f"scripts/{script}", *[str(a) for a in args]]
    job = Job(id=job_id, block=block, cmd=cmd, deps=list(dict.fromkeys(deps)),
              est_hours=round(float(hours), 4), priority=int(priority))  # fmt: skip
    _GROUPS[(block, job_id)] = group
    return job


# ---------------------------------------------------------------------------
# Reading a point job's command (also used by the tests and the report)
# ---------------------------------------------------------------------------


def flag(cmd: list[str], name: str, default=None):
    return cmd[cmd.index(name) + 1] if name in cmd else default


def point_list(cmd: list[str]) -> list[tuple[str | None, str | None]]:
    """The (p, setting) points of a ``pipeline_compress.py`` command.

    ``p`` is a number as text, ``mild``, ``strong`` or ``None`` (quantization).
    ``setting`` is ``None`` (plain), a design ``G1:5`` or a region name.
    """
    method = flag(cmd, "--method")
    points = [None] if method in ids.QUANT else flag(cmd, "--points").split(",")
    settings = flag(cmd, "--settings")
    settings = [None] if settings is None else settings.split(",")
    return [(p, s) for p in points for s in settings]


def needs_ratios(cmd: list[str]) -> bool:
    """True when a point command reads mild or strong at run time."""
    pts = flag(cmd, "--points") or ""
    return (
        any(p in ids.SYMBOLIC for p in pts.split(","))
        or flag(cmd, "--full-at") == "ms"
        or flag(cmd, "--keep") == "ms"
        or "--cref" in cmd
    )


# ---------------------------------------------------------------------------
# Shared builders
# ---------------------------------------------------------------------------


class Study:
    """Settings shared by the generators, read from one block YAML file."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.block = cfg["block"]
        self.epochs = int(cfg.get("train_epochs", 100))
        self.models = list(cfg["models"])
        self.ratios = [float(r) for r in cfg.get("ratios", [])]
        self.h = cfg["est_hours"]
        self.prio = cfg["priority"]

    def t(self, model: str, view: str) -> str:
        return ids.train_id(model, view, self.epochs)

    def retrain(self, model: str, flip: str) -> str:
        return self.t(model, ids.retain_view(flip))

    def ratio_text(self) -> str:
        return ",".join(f"{r:g}" for r in self.ratios)

    def flips(self, section: dict) -> list[str]:
        types = section.get("flip_types") or [section["flip_type"]]
        rates = section.get("rates") or [section["rate"]]
        return [ids.flip_id(t, r, s) for t in types for r in rates for s in section["seeds"]]


def point_hours(h: dict, cmd: list[str]) -> float:
    """Estimated GPU-hours of a ``pipeline_compress.py`` job, from the YAML unit costs.

    ``mild`` and ``strong`` count as two different points of the ratio sweep.
    """
    method = flag(cmd, "--method")
    full_at, other = flag(cmd, "--full-at", "none"), flag(cmd, "--other-parts", "-")
    hours = 0.0
    for p, setting in point_list(cmd):
        ms = setting is None and p in ("mild", "strong")
        hours += h["quant"] if method in ids.QUANT else h["compress"]
        if flag(cmd, "--repair") == "calib":
            hours += h["calib"]
        if "--recover-view" in cmd:
            hours += h["recover"]
        if full_at == "all" or (full_at == "ms" and ms):
            hours += h["eval_full"]
            if "--cref" in cmd and ms:
                hours += h["eval_agree"]
        elif other == "forget":
            hours += h["eval_forget"]
        elif other == "test,forget":
            hours += h["eval_test_forget"]
    return hours


def point_job(
    study: Study,
    group: str,
    *,
    job_id: str,
    source: str,
    flip: str,
    variant: str,
    points: str | None,
    settings: list[str] | None = None,
    full_at: str,
    other_parts: str | None,
    ref: str | None,
    cref: str | None = None,
    keep: str = "none",
    recover_view: str | None = None,
    deps: list[str],
    priority: int,
) -> Job:
    """One ``pipeline_compress.py`` job. Same arguments give the same command in every block."""
    method, repair = ids.parse_variant(variant)
    args = ["--source", source, "--flip-id", flip, "--method", method, "--repair", repair]
    if method not in ids.QUANT:
        args += ["--points", points]
    if settings:
        args += ["--settings", ",".join(settings)]
    args += ["--full-at", full_at]
    if other_parts:
        args += ["--other-parts", other_parts]
    if ref is not None:
        args += ["--ref", ref]
    if cref is not None:
        args += ["--cref", cref]
    if keep != "none":
        args += ["--keep", keep]
    if recover_view is not None:
        args += ["--recover-view", recover_view]
    cmd = [*PY, "scripts/pipeline_compress.py", *args]
    deps = list(deps)
    if needs_ratios(cmd):
        deps.append(ids.ratio_rule_id(ids.model_of(source)))
    hours = _sweep_hours(study.h, cmd)
    return _job(study.block, group, job_id, "pipeline_compress.py", args, deps, hours, priority)


def _sweep_hours(h: dict, cmd: list[str]) -> float:
    """Like ``point_hours``, with two of the numeric ratios counted as mild and strong."""
    if flag(cmd, "--full-at") != "ms" or flag(cmd, "--method") in ids.QUANT:
        return point_hours(h, cmd)
    pts = flag(cmd, "--points").split(",")
    if all(p in ids.SYMBOLIC for p in pts) or len(pts) < 2:
        return point_hours(h, cmd)
    swapped = list(cmd)
    swapped[swapped.index("--points") + 1] = ",".join(["mild", "strong", *pts[2:]])
    return point_hours(h, swapped)


def sweep_job(study: Study, group: str, model: str, flip: str, source: str, variant: str,
              *, full_at: str, cref: bool, source_deps: list[str], priority: int) -> Job:  # fmt: skip
    """The ratio sweep of one source model and one variant (``S-`` job).

    ``full_at``: ``all`` (block B) or ``ms`` (block D). ``cref``: add the compressed
    retraining reference at mild and strong (blocks C and D). Plan methods keep their
    mild and strong models, which blocks B (recovery), C and D read.
    """
    method, _ = ids.parse_variant(variant)
    retrain = study.retrain(model, flip)
    deps = [*source_deps, retrain]
    if cref and source != retrain:
        deps.append(f"S-{flip}-{retrain}-{variant}")
    return point_job(
        study, group, job_id=f"S-{flip}-{source}-{variant}", source=source, flip=flip,
        variant=variant, points=study.ratio_text(), full_at=full_at,
        other_parts=None if full_at == "all" else "forget", ref=retrain,
        cref=retrain if cref else None, keep="none" if method in ids.QUANT else "ms",
        deps=deps, priority=priority,
    )  # fmt: skip


def design_settings(cfg_designs: dict, regions: list[str]) -> list[str]:
    out = [f"{kind}:{int(g)}" for kind in ("G1", "G2") for g in cfg_designs.get(kind, [])]
    return out + list(regions)


def design_job(study: Study, group: str, model: str, flip: str, source: str, settings: list[str],
               *, full_at: str, other_parts: str | None, source_deps: list[str],
               priority: int) -> Job:  # fmt: skip
    """Fold-AR group-size designs and regions at the strong ratio (``G-`` job)."""
    retrain = study.retrain(model, flip)
    ref = retrain if full_at != "none" else None
    deps = [*source_deps, *([retrain] if ref else [])]
    return point_job(
        study, group, job_id=f"G-{flip}-{source}", source=source, flip=flip, variant="fold-ar",
        points="strong", settings=settings, full_at=full_at, other_parts=other_parts, ref=ref,
        deps=deps, priority=priority,
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Block B
# ---------------------------------------------------------------------------


def block_B(cfg: dict) -> list[Job]:
    """Block B (RQ1 compression, spec 10.2): ratio rule, sweeps, ref, ablations, recovery."""
    s = Study(cfg)
    prio = s.prio
    jobs: list[Job] = []
    rule = cfg["ratio_rule"]
    for m in s.models:
        flip = rule["flip"]
        args = ["--model", m, "--flip-id", flip, "--variant", rule["variant"],
                "--ratios", s.ratio_text(), "--mild-drop", rule["mild_drop"],
                "--strong-drop", rule["strong_drop"]]  # fmt: skip
        jobs.append(_job(s.block, "ratio-rule", ids.ratio_rule_id(m), "pipeline_ratio_rule.py",
                         args, [s.retrain(m, flip)], s.h["ratio_rule"],
                         prio["ratio_rule"]))  # fmt: skip

    sweep = cfg["sweep"]
    cref_types = set(sweep.get("cref_flip_types", []))
    for m in s.models:
        for flip in s.flips(sweep):
            source = s.t(m, flip)
            cref = ids.parse_flip(flip)[0] in cref_types
            for variant in sweep["variants"]:
                jobs.append(sweep_job(s, "sweep", m, flip, source, variant, full_at="all",
                                      cref=cref, source_deps=[source],
                                      priority=prio["main"]))  # fmt: skip
    # The retraining models of the flips with the compressed-retraining reference: their
    # mild and strong models are that reference. Shared with block D (same jobs).
    for m in s.models:
        for flip in s.flips(sweep):
            if ids.parse_flip(flip)[0] not in cref_types:
                continue
            retrain = s.retrain(m, flip)
            for variant in sweep["variants"]:
                jobs.append(sweep_job(s, "ref", m, flip, retrain, variant, full_at="ms",
                                      cref=True, source_deps=[retrain],
                                      priority=prio["main"]))  # fmt: skip

    abl = cfg["ablation"]
    settings = design_settings(abl["designs"], abl["regions"])
    for m in s.models:
        for flip in s.flips(abl):
            source = s.t(m, flip)
            for variant in abl["variants"]:
                retrain = s.retrain(m, flip)
                jobs.append(point_job(
                    s, "ablation", job_id=f"S-{flip}-{source}-{variant}", source=source,
                    flip=flip, variant=variant, points=s.ratio_text(), full_at="all",
                    other_parts=None, ref=retrain, deps=[source, retrain],
                    priority=prio["main"],
                ))  # fmt: skip
            jobs.append(design_job(s, "ablation", m, flip, source, settings, full_at="all",
                                   other_parts=None, source_deps=[source],
                                   priority=prio["main"]))  # fmt: skip

    rec = cfg["recovery"]
    for m in s.models:
        for flip in s.flips(sweep):
            source, retrain = s.t(m, flip), s.retrain(m, flip)
            for variant in rec["variants"]:
                for ratio in rec["ratios"]:
                    jobs.append(point_job(
                        s, "recovery", job_id=f"B-rec-{source}-{variant}-{ratio}",
                        source=source, flip=flip, variant=variant, points=ratio,
                        full_at="all", other_parts=None, ref=retrain, recover_view=flip,
                        deps=[source, retrain, f"S-{flip}-{source}-{variant}"],
                        priority=prio["main"],
                    ))  # fmt: skip
    return _check_unique(s.block, jobs)


# ---------------------------------------------------------------------------
# Block C
# ---------------------------------------------------------------------------


def c_job_id(pipe: str, unit: str, variant: str, ratio: str, recover: bool,
             method: str | None) -> str:  # fmt: skip
    out = f"C-{pipe}-{unit}-{variant}-{ratio}" + ("-rec" if recover else "")
    return out + (f"-{method}" if method else "")


def _c_job(s: Study, unit: str, pipe: str, method: str, repair: str, ratio: str,
           recover: bool, unlearn: str | None, deps: list[str], hours: float) -> Job:  # fmt: skip
    variant = ids.variant_of(method, repair)
    args = ["--unit", unit, "--pipeline", pipe, "--method", method, "--repair", repair,
            "--ratio", ratio]  # fmt: skip
    if recover:
        args.append("--recover")
    if unlearn:
        args += ["--unlearn", unlearn]
    job_id = c_job_id(pipe, unit, variant, ratio, recover, unlearn)
    return _job(s.block, pipe, job_id, "pipeline_order.py", args, deps, hours, s.prio["main"])


def block_C(cfg: dict) -> list[Job]:
    """Block C (RQ2 order, spec 9.7): R→M, U→M, M→U and O→M per unit and setting."""
    s = Study(cfg)
    h = s.h
    jobs: list[Job] = []
    for m in s.models:
        for flip in s.flips(cfg["units"]):
            unit = ids.unit_id(m, flip)
            orig, retrain = s.t(m, flip), s.retrain(m, flip)
            flip_type = ids.parse_flip(flip)[0]
            common = [retrain, ids.ratio_rule_id(m)]
            for setting in cfg["settings"]:
                variant = setting["variant"]
                method, repair = ids.parse_variant(variant)
                for ratio in setting["ratios"]:
                    for recover in setting["recover"]:
                        rm = c_job_id("RM", unit, variant, ratio, recover, None)
                        om = c_job_id("OM", unit, variant, ratio, recover, None)
                        base = h["compress"] + (h["calib"] if repair == "calib" else 0.0)
                        base += h["recover"] if recover else 0.0
                        full = h["eval_full"] + h["eval_agree"]
                        key = (unit, method, repair, ratio, recover)
                        jobs.append(_c_job(s, unit, "RM", *key[1:], None, common,
                                           base + h["eval_full"]))  # fmt: skip
                        jobs.append(_c_job(s, unit, "OM", *key[1:], None, [orig, rm, *common],
                                           base + full))  # fmt: skip
                        for u in cfg["methods"]:
                            deps = [ids.unlearned_id(m, flip, u), rm, *common]
                            jobs.append(_c_job(s, unit, "UM", *key[1:], u, deps, base + full))
                        for u in cfg["methods"]:
                            deps = [orig, om, rm, ids.tune_job_id(m, flip_type, u), *common]
                            jobs.append(_c_job(s, unit, "MU", *key[1:], u, deps,
                                               h["unlearn"] + full))  # fmt: skip
    return _check_unique(s.block, jobs)


# ---------------------------------------------------------------------------
# Block D
# ---------------------------------------------------------------------------


def block_D(cfg: dict) -> list[Job]:
    """Block D (RQ3 relapse, spec 9.8): sweeps, designs and regions, rates, projection."""
    s = Study(cfg)
    prio = s.prio["main"]
    shared = {int(x) for x in cfg["shared_with_B"]["seeds"]}
    settings = design_settings(cfg["designs"], cfg["regions"])
    jobs: list[Job] = []

    def sources(m: str, flip: str) -> list[tuple[str, str, list[str]]]:
        """(kind, model ID, its producing jobs) of the 6 models of a unit."""
        out = [("unlearned", ids.unlearned_id(m, flip, u), [ids.unlearned_id(m, flip, u)])
               for u in cfg["methods"]]  # fmt: skip
        out.append(("retrain", s.retrain(m, flip), [s.retrain(m, flip)]))
        out.append(("original", s.t(m, flip), [s.t(m, flip)]))
        return out

    for m in s.models:
        for flip in s.flips(cfg["units"]):
            in_b = ids.parse_flip(flip)[2] in shared
            for kind, source, made_by in sources(m, flip):
                full_at = "all" if (in_b and kind == "original") else "ms"
                for variant in cfg["variants"]:
                    jobs.append(sweep_job(s, "sweep", m, flip, source, variant, full_at=full_at,
                                          cref=True, source_deps=made_by,
                                          priority=prio))  # fmt: skip
            for kind, source, made_by in sources(m, flip):
                if in_b and kind == "original":
                    full_at, other = "all", None
                else:
                    full_at, other = "none", ("test,forget" if kind == "retrain" else "forget")
                jobs.append(design_job(s, "designs", m, flip, source, settings, full_at=full_at,
                                       other_parts=other, source_deps=made_by,
                                       priority=prio))  # fmt: skip

    rates = cfg["rates"]
    for m in s.models:
        for flip in s.flips(rates):
            retrain = s.retrain(m, flip)
            for kind, source, made_by in sources(m, flip):
                variant = rates["variant"]
                deps = [*made_by, retrain]
                if source != retrain:
                    deps.append(f"S-{flip}-{retrain}-{variant}-ms")
                jobs.append(point_job(
                    s, "rates", job_id=f"S-{flip}-{source}-{variant}-ms", source=source,
                    flip=flip, variant=variant, points="mild,strong", full_at="all",
                    other_parts=None, ref=retrain, cref=retrain, keep="ms", deps=deps,
                    priority=prio,
                ))  # fmt: skip

    proj = cfg["projection"]
    for m in s.models:
        for flip in s.flips(cfg["units"]):
            unit = ids.unit_id(m, flip)
            args = ["--unit", unit, "--ratios", s.ratio_text(), "--repair", proj["repair"]]
            deps = [s.t(m, flip), *(ids.unlearned_id(m, flip, u) for u in cfg["methods"])]
            jobs.append(_job(s.block, "projection", f"D-{unit}-projection",
                             "pipeline_projection.py", args, deps, s.h["projection"],
                             prio))  # fmt: skip
    return _check_unique(s.block, jobs)


# ---------------------------------------------------------------------------
# Block L
# ---------------------------------------------------------------------------


def block_L(cfg: dict) -> list[Job]:
    """Block L (efficiency): one job per distinct architecture, Fold-AR on one original."""
    s = Study(cfg)
    prio, h = s.prio["main"], s.h
    variant, flip = cfg["variant"], cfg["flip"]
    method, repair = ids.parse_variant(variant)
    busy = ["--retries", cfg["busy_retries"], "--wait", cfg["busy_wait_s"]]
    jobs: list[Job] = []
    for m in s.models:
        source = s.t(m, flip)
        plan = ["--method", method, "--repair", repair]
        specs = [("unmerged", ["--method", "none"], [], "latency")]
        specs += [(f"{variant}-{ids.p_tag(r)}", [*plan, "--p", f"{r:g}"], [], "latency")
                  for r in s.ratios]  # fmt: skip
        for setting in design_settings(cfg["designs"], cfg["regions"]):
            where = ["--design", setting] if setting.startswith("G") else ["--region", setting]
            specs.append((f"{variant}-{setting.replace(':', 'g')}-strong",
                          [*plan, "--p", "strong", *where], [ids.ratio_rule_id(m)], "latency"))  # fmt: skip
        specs += [(q, ["--method", q], [], "efficiency") for q in cfg["quant"]]
        for tag, extra, deps, group in specs:
            args = ["--source", source, "--flip-id", flip, *extra, *busy]
            jobs.append(_job(s.block, group, f"L-{m}-{tag}", "pipeline_latency.py", args,
                             [source, *deps], h[group], prio))  # fmt: skip
    return _check_unique(s.block, jobs)
