"""Pipeline steps of blocks B, C, D and L on the M04 smoke YOLOv8n (spec 9.7, 9.8, 13).

Every test builds a temporary data root. Its ``datasets`` and ``weights`` link to the
real ones. Its block T runs are the smoke model, and its block A models are the smoke
model with a small change. Ratios go to a temporary ``ratios.yaml``, tuned unlearning
settings to a temporary folder: nothing is written to ``configs/``. Small settings: 8
images per view, batch 8, 1 recovery epoch (the GPU runs the block A queue).
"""

import copy
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch
import yaml

from nmu import paths
from nmu.pipelines import ids

REPO = paths.repo_root()
EXP = REPO / "configs" / "experiments"
M = "yolov8n"
FLIP = "confusion_r10_s0"
UNIT = f"{M}-{FLIP}"
ORIG, RETRAIN = ids.train_id(M, FLIP), ids.train_id(M, "retain_r10_s0")
METHODS = ("ft", "neggrad_plus", "scrub", "ssd")
TEST_HP = {"ssd": {"n_general": 32}, "ft": {"epochs": 1}, "scrub": {"epochs": 1},
           "neggrad_plus": {"epochs": 1}}

pytestmark = [pytest.mark.slow]


def smoke() -> Path:
    path = paths.runs_dir() / "smoke" / "smoke-yolov8n" / "weights" / "last.pt"
    if not path.is_file():
        pytest.skip("M04 smoke run missing: pixi run python scripts/train.py --smoke")
    return path


def load_script(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class World:
    """A temporary data root with block T runs, block A models, ratios and tuned settings."""

    def __init__(self, tmp: Path, monkeypatch=None, mild=0.1, strong=0.2):
        sys.path.insert(0, str(Path(__file__).parent))
        import unlearn_case as case

        self.smoke = smoke()
        self.case = case.build_views()
        real = paths.data_root()
        self.root = tmp / "data"
        self.root.mkdir()
        for name in ("datasets", "weights"):
            (self.root / name).symlink_to(real / name)
        self.ratios = tmp / "ratios.yaml"
        self.config_dir = tmp / "configs-unlearn"
        self.env = {"NM_DATA_ROOT": str(self.root), "NMU_RATIOS_FILE": str(self.ratios)}
        if monkeypatch is not None:
            for key, value in self.env.items():
                monkeypatch.setenv(key, value)
        for run in (ORIG, RETRAIN):
            folder = self.root / "runs" / "T" / run
            (folder / "weights").mkdir(parents=True)
            (folder / "weights" / "last.pt").symlink_to(self.smoke)
            (folder / "DONE").write_text("ok\n")
        self._a_models()
        self._tuned()
        if mild is not None:
            self.write_ratios(mild, strong)

    def _a_models(self):
        from nmu.eval import run
        from nmu.unlearn.jobs import save_model

        base = run.as_module(self.smoke).float()
        for k, u in enumerate(METHODS):
            net = copy.deepcopy(base)
            gen = torch.Generator().manual_seed(k)
            with torch.no_grad():
                for p in net.parameters():
                    if p.ndim == 4:
                        p.add_(1e-3 * torch.randn(p.shape, generator=gen) * p.abs().mean())
            folder = self.root / "checkpoints" / "A" / ids.unlearned_id(M, FLIP, u)
            save_model(net, folder / "model.pt")
            (folder / "DONE").write_text("ok\n")

    def _tuned(self):
        from nmu.unlearn import grid_hparams, tune

        for u in METHODS:
            path = tune.config_path(M, "confusion", self.config_dir)
            tune.write_section(path, M, "confusion", u, {"selected": "c0",
                                                         "hparams": grid_hparams(u, 0)})  # fmt: skip

    def write_ratios(self, mild, strong):
        text = yaml.safe_dump({M: {"mild": mild, "strong": strong}})
        self.ratios.write_text(text)

    def data_json(self) -> str:
        c = self.case
        return json.dumps({"retain_view": c.retain_view, "forget_view": c.forget_view,
                           "train_view": c.train_view, "imgsz": c.imgsz})  # fmt: skip

    def hooks(self, unlearn: str | None = None):
        from nmu.pipelines.steps import Hooks

        return Hooks(limit=8, batch=8, calib_n=8, recover_epochs=1, recover_batch=8, workers=2,
                     unlearn_batch=8, config_dir=self.config_dir,
                     data=json.loads(self.data_json()),
                     hparams=TEST_HP.get(unlearn))  # fmt: skip

    def k(self, kid: str) -> Path:
        return self.root / "checkpoints" / "K" / kid


@pytest.fixture
def keep_settings():
    """Jobs in a temporary data root rewrite .ultralytics/settings.json: put it back."""
    settings = REPO / ".ultralytics" / "settings.json"
    saved = settings.read_bytes() if settings.is_file() else None
    configs = sorted(p.name for p in (REPO / "configs" / "unlearn").iterdir())
    ratios = (EXP / "ratios.yaml").read_bytes() if (EXP / "ratios.yaml").is_file() else None
    yield
    if saved is not None:
        settings.write_bytes(saved)
    assert sorted(p.name for p in (REPO / "configs" / "unlearn").iterdir()) == configs
    now = (EXP / "ratios.yaml").read_bytes() if (EXP / "ratios.yaml").is_file() else None
    assert now == ratios, "a test wrote configs/experiments/ratios.yaml"


class Calls:
    """Count calls of a function and pass them on."""

    def __init__(self, fn):
        self.fn, self.n, self.args = fn, 0, []

    def __call__(self, *args, **kwargs):
        self.n += 1
        self.args.append((args, kwargs))
        return self.fn(*args, **kwargs)


def count(monkeypatch, module, name) -> Calls:
    calls = Calls(getattr(module, name))
    monkeypatch.setattr(module, name, calls)
    return calls


def n_params(path: Path) -> int:
    from nmu.compress import io

    return sum(p.numel() for p in io.load_model(path).parameters())


# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_order_pipelines_run(tmp_path, monkeypatch, keep_settings):
    """R→M, O→M, U→M (SSD) and M→U (all four methods) with recovery, end to end. M→U
    unlearns a model with merged (narrower) layers: SSD's Fisher pass, SCRUB's teacher
    copy, NegGrad+ and FT's Ultralytics trainer all handle it, and YOLO() loads it."""
    from ultralytics import YOLO

    from nmu.pipelines import steps

    w = World(tmp_path, monkeypatch)
    out = {}
    runs = [("RM", None), ("OM", None), ("UM", "ssd"), *(("MU", u) for u in METHODS)]
    for pipe, u in runs:
        out[(pipe, u)] = steps.order_pipeline(UNIT, pipe, "fold", "mild", True, repair="ar",
                                              unlearn=u, hooks=w.hooks(u))  # fmt: skip
    rec = "retain_r10_s0"
    rm = ids.k_id(RETRAIN, "fold", "ar", 0.1, rec=rec)
    om = ids.k_id(ORIG, "fold", "ar", 0.1, rec=rec)
    want = {("RM", None): rm, ("OM", None): om,
            ("UM", "ssd"): ids.k_id(ids.unlearned_id(M, FLIP, "ssd"), "fold", "ar", 0.1, rec=rec),
            **{("MU", u): ids.mu_id(u, om) for u in METHODS}}  # fmt: skip
    from nmu.eval import run

    orig_params = sum(p.numel() for p in run.as_module(w.smoke).parameters())
    for key, result in out.items():
        assert result["id"] == want[key], key
        kind = "U" if key[0] == "MU" else "K"
        folder = w.root / "checkpoints" / kind / result["id"]
        assert (folder / "DONE").is_file() and (folder / "model.pt").is_file(), key
        ev = folder / f"eval-{FLIP}"
        assert (ev / "DONE").is_file() and (ev / "metrics.json").is_file(), key
        metrics = json.loads((ev / "metrics.json").read_text())
        assert metrics["refs"] == {"agree_f1_raw": RETRAIN, "agree_f1": rm}, key
        for name in ("agree_f1", "agree_f1_raw", "test_map", "forget_blp", "mem_auc"):
            assert name in metrics, (key, name)
        model = YOLO(folder / "model.pt")  # loads with the compressed widths
        assert sum(p.numel() for p in model.model.parameters()) < orig_params, key
    rm_metrics = json.loads((w.k(rm) / f"eval-{FLIP}" / "metrics.json").read_text())
    assert rm_metrics["agree_f1"] == 1.0
    # M→U unlearned the compressed O→M model, which stayed as it was.
    for u in METHODS:
        record = json.loads((w.root / "checkpoints" / "U" / ids.mu_id(u, om) / "pipeline.json")
                            .read_text())  # fmt: skip
        assert record["compressed"] == om
        unlearned = w.root / "checkpoints" / "U" / ids.mu_id(u, om) / "model.pt"
        assert n_params(unlearned) == n_params(w.k(om) / "model.pt")
        assert json.loads((unlearned.parent / "unlearn.json").read_text())["setting"].startswith(
            "selected:")
    # Recovery used the retain view (block C), seen in the recovery run's config.
    run_log = w.root / "runs" / "K" / om / "run_log.json"
    assert "retain_r10_s0-first8.yaml" in run_log.read_text()


@pytest.mark.gpu
def test_reuse(tmp_path, monkeypatch, keep_settings):
    """A second U→M or M→U call computes nothing again: no compression, no
    unlearning, no evaluation."""
    import nmu.compress as nc
    import nmu.eval as ne
    import nmu.unlearn as nu
    from nmu.compress import recover as rc
    from nmu.pipelines import steps

    w = World(tmp_path, monkeypatch)
    for pipe, u in (("RM", None), ("UM", "ssd"), ("MU", "ssd")):
        steps.order_pipeline(UNIT, pipe, "fold", "strong", False, unlearn=u, hooks=w.hooks(u))
    counters = [count(monkeypatch, nc, "compress"), count(monkeypatch, nu, "unlearn"),
                count(monkeypatch, ne, "evaluate"), count(monkeypatch, rc, "recover")]  # fmt: skip
    for pipe, u in (("UM", "ssd"), ("MU", "ssd"), ("RM", None)):
        steps.order_pipeline(UNIT, pipe, "fold", "strong", False, unlearn=u, hooks=w.hooks(u))
    assert [c.n for c in counters] == [0, 0, 0, 0]
    # Block D's sweep of the same unlearned model reuses the U→M point at strong.
    steps.sweep(ids.unlearned_id(M, FLIP, "ssd"), FLIP, "fold", "ar", points=["0.2"],
                full_at="ms", other_parts=["forget"], ref=RETRAIN, cref=RETRAIN, keep="ms",
                hooks=w.hooks())  # fmt: skip
    assert [c.n for c in counters] == [0, 0, 0, 0]


def test_atomic_save(tmp_path, monkeypatch, keep_settings):
    """A job killed while saving leaves nothing that counts as finished."""
    import nmu.eval as ne
    from nmu.pipelines import steps

    w = World(tmp_path, monkeypatch)
    pt = steps.Point(ORIG, "fold", "ar", 0.1)
    folder = w.k(pt.id)
    real_save = torch.save

    def killed(obj, f, *a, **kw):
        Path(f).write_bytes(b"half a checkpoint")
        raise KeyboardInterrupt("killed during save")

    monkeypatch.setattr(torch, "save", killed)
    with pytest.raises(KeyboardInterrupt):
        steps.compress_point(ORIG, "fold", "ar", 0.1, flip_id=FLIP, keep=True, hooks=w.hooks())
    monkeypatch.setattr(torch, "save", real_save)
    assert not (folder / "DONE").exists() and not (folder / "model.pt").exists()
    assert not steps.point_done(pt)
    with pytest.raises(RuntimeError, match="not finished"):
        steps.resolve(pt.id)

    # Killed after the model file was renamed but before DONE: still not finished, and the
    # next run starts the folder again.
    (folder / "model.pt").write_bytes(b"stale")
    assert not steps.point_done(pt)
    steps.compress_point(ORIG, "fold", "ar", 0.1, flip_id=FLIP, keep=True, hooks=w.hooks())
    assert (folder / "DONE").is_file()
    assert n_params(steps.resolve(pt.id)) > 0
    assert not list(folder.glob("*.tmp"))

    # An evaluation killed before DONE is done again, never reused.
    def broken(metrics, path):
        Path(path).write_text("{")
        raise KeyboardInterrupt("killed while writing metrics")

    real_metrics = ne.save_metrics
    monkeypatch.setattr(ne, "save_metrics", broken)
    with pytest.raises(KeyboardInterrupt):
        steps.compress_point(ORIG, "fold", "ar", 0.1, flip_id=FLIP, parts=["forget"],
                             keep=True, hooks=w.hooks())  # fmt: skip
    monkeypatch.setattr(ne, "save_metrics", real_metrics)
    ev = folder / f"eval-{FLIP}"
    assert not (ev / "DONE").exists()
    out = steps.compress_point(ORIG, "fold", "ar", 0.1, flip_id=FLIP, parts=["forget"],
                               keep=True, hooks=w.hooks())  # fmt: skip
    assert (ev / "DONE").is_file() and "forget_blp" in out["metrics"]


def test_recovery_data(tmp_path, monkeypatch, keep_settings):
    """Block B recovers on the model's own training view, block C on the retain view.
    The real job commands are run; recovery and evaluation are replaced by recorders."""
    from nmu.compress import recover as rc
    from nmu.pipelines import bcdl, steps

    World(tmp_path, monkeypatch)
    views = []

    def fake_recover(model, view, run_id, seed, epochs=5, block=None, **kw):
        views.append((view, run_id, seed))
        return model

    monkeypatch.setattr(rc, "recover", fake_recover)
    monkeypatch.setattr(steps, "evaluate_model", lambda *a, **k: {})
    b = {j.id: j for j in bcdl.block_B(yaml.safe_load((EXP / "B.yaml").read_text()))}
    job = b[f"B-rec-{ORIG}-fold-ar-mild"]
    assert load_script("pipeline_compress").main(job.cmd[4:]) == 0
    assert views == [(FLIP, ids.k_id(ORIG, "fold", "ar", 0.1, rec=FLIP), 0)]

    views.clear()
    c = {j.id: j for j in bcdl.block_C(yaml.safe_load((EXP / "C.yaml").read_text()))}
    job = c[f"C-UM-{UNIT}-fold-ar-mild-rec-ssd"]
    assert load_script("pipeline_order").main(job.cmd[4:]) == 0
    src = ids.unlearned_id(M, FLIP, "ssd")
    assert views == [("retain_r10_s0", ids.k_id(src, "fold", "ar", 0.1, rec="retain_r10_s0"), 0)]


def test_ratio_rule(tmp_path, monkeypatch, keep_settings):
    """Hand-made validation numbers give the right mild and strong, including the case
    where no ratio qualifies. The R→M models are block C's (same IDs)."""
    from nmu.pipelines import ratios, steps

    w = World(tmp_path, monkeypatch, mild=None)
    table = {"yolov8n": {0.1: 0.598, 0.2: 0.591, 0.3: 0.580, 0.5: 0.552, 0.7: 0.47},
             "yolo11n": {0.1: 0.55, 0.2: 0.52, 0.3: 0.50, 0.5: 0.45, 0.7: 0.30}}  # fmt: skip
    seen = []

    def fake_point(source, method, repair, p, **kw):
        seen.append((source, method, repair, p, kw["recover_view"], kw["keep"], kw["eval_name"]))
        model = ids.model_of(source)
        kid = ids.k_id(source, method, repair, p, rec=kw["recover_view"])
        return {"id": kid, "metrics": {"val_map": table[model][p]}}

    monkeypatch.setattr(steps, "compress_point", fake_point)
    monkeypatch.setattr(steps, "evaluate_model", lambda *a, **k: {"val_map": 0.600})
    out = steps.ratio_rule("yolov8n", hooks=w.hooks())
    assert (out["mild"], out["strong"]) == (0.2, 0.5)  # drops 0.9 and 4.8 points
    assert out["drop_points"][0.3] == pytest.approx(2.0)
    rec = "retain_r10_s0"
    assert seen[0] == (RETRAIN, "fold", "ar", 0.1, rec, True, "eval-val")
    assert out["models"][0.2] == ids.k_id(RETRAIN, "fold", "ar", 0.2, rec=rec)
    # the same ID as block C's R→M with recovery at mild (seed 0)
    order_calls = []
    monkeypatch.setattr(steps, "compress_point", lambda *a, **k: order_calls.append(
        ids.k_id(a[0], a[1], a[2], a[3], rec=k["recover_view"])) or {"id": None})  # fmt: skip
    steps.order_pipeline(UNIT, "RM", "fold", "mild", True)
    assert order_calls == [out["models"][0.2]]

    monkeypatch.setattr(steps, "compress_point", fake_point)
    out11 = steps.ratio_rule("yolo11n", hooks=w.hooks())
    assert (out11["mild"], out11["strong"]) == (0.1, 0.1)  # none qualifies
    data = yaml.safe_load(w.ratios.read_text())
    assert set(data) == {"yolov8n", "yolo11n"} and data["yolov8n"]["strong"] == 0.5
    assert ratios.mild_strong("yolov8n") == (0.2, 0.5)

    # A decided entry is kept: no new work. Another rule is an error.
    seen.clear()
    assert steps.ratio_rule("yolov8n", hooks=w.hooks())["mild"] == 0.2 and seen == []
    with pytest.raises(ValueError, match="another rule"):
        steps.ratio_rule("yolov8n", mild_drop=2.0, hooks=w.hooks())


@pytest.mark.gpu
def test_sweep_skips_done(tmp_path, monkeypatch, keep_settings):
    import nmu.compress as nc
    import nmu.eval as ne
    from nmu.pipelines import steps

    w = World(tmp_path, monkeypatch)
    args = {"full_at": "ms", "other_parts": ["forget"], "ref": RETRAIN, "keep": "ms",
            "hooks": w.hooks()}
    steps.sweep(ORIG, FLIP, "fold", "ar", points=["0.3", "0.5"], **args)
    comp, ev = count(monkeypatch, nc, "compress"), count(monkeypatch, ne, "evaluate")
    out = steps.sweep(ORIG, FLIP, "fold", "ar", points=["0.1", "0.2", "0.3", "0.5"], **args)
    assert comp.n == 2 and [a[1].get("parts") or a[0][3] for a in ev.args] == [
        list(steps.FULL), list(steps.FULL)]  # 0.1 and 0.2 are mild and strong
    assert [o["id"] for o in out] == [ids.k_id(ORIG, "fold", "ar", p) for p in (.1, .2, .3, .5)]
    for p, kept in ((0.1, True), (0.2, True), (0.3, False), (0.5, False)):
        folder = w.k(ids.k_id(ORIG, "fold", "ar", p))
        assert (folder / "DONE").is_file() and (folder / "report.json").is_file()
        assert (folder / "model.pt").is_file() == kept, p
        metrics = json.loads((folder / f"eval-{FLIP}" / "metrics.json").read_text())
        assert ("test_map" in metrics) == kept
    # A third run does nothing.
    steps.sweep(ORIG, FLIP, "fold", "ar", points=["0.1", "0.2", "0.3", "0.5"], **args)
    assert comp.n == 2 and ev.n == 2


def test_projection_job(tmp_path, monkeypatch, keep_settings):
    from nmu.compress import analysis
    from nmu.pipelines import steps

    World(tmp_path, monkeypatch)
    out = steps.projection(UNIT, points=[0.3], methods=["ssd", "ft"])
    import pandas as pd

    df = pd.read_csv(out)
    assert list(df.columns) == ["unit", "method", "p", *analysis.COLUMNS]
    assert set(df["method"]) == {"ssd", "ft"} and set(df["p"]) == {0.3} and len(df) > 20
    assert (df["unit"] == UNIT).all()
    assert out == tmp_path / "data" / "checkpoints" / "D" / "projection" / f"{UNIT}.csv"
    assert out.with_name(f"{UNIT}.DONE").is_file()
    monkeypatch.setattr(analysis, "projection_report", None)  # a rerun must not call it
    assert steps.projection(UNIT, points=[0.3], methods=["ssd", "ft"]) == out


# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_job_commands_run(tmp_path, keep_settings):
    """One job of each kind, with its real command plus small test settings, runs
    through a temporary queue with the real runner and ends with exit code 0. A second
    pass finishes every job at once."""
    from nmu.pipelines import bcdl
    from nmu.queue.store import Job
    from queue_helpers import Env

    w = World(tmp_path, None, mild=None)
    (tmp_path / "q").mkdir()
    env = Env(tmp_path / "q")
    env.root.rmdir()
    env.root = w.root
    env.env.update(w.env)
    pixi = shutil.which("pixi") or str(Path.home() / ".pixi" / "bin" / "pixi")
    if not Path(pixi).is_file():
        pytest.skip("pixi not found")
    env.env["PATH"] = f"{Path(pixi).parent}{os.pathsep}{env.env.get('PATH', '')}"

    def table(block):
        return {j.id: j for j in getattr(bcdl, f"block_{block}")(
            yaml.safe_load((EXP / f"{block}.yaml").read_text()))}  # fmt: skip

    b, c, d, lat = table("B"), table("C"), table("D"), table("L")
    small = ["--limit", "8", "--batch", "8", "--calib-n", "8", "--recover-epochs", "1",
             "--recover-batch", "8", "--workers", "2", "--ratios-file", str(w.ratios)]  # fmt: skip
    unl = ["--config-dir", str(w.config_dir), "--data", w.data_json(), "--unlearn-batch", "8",
           "--hparams", json.dumps(TEST_HP["ssd"])]  # fmt: skip
    pts = ["--points", "0.1,0.2"]
    chosen = [
        (b[f"B-{M}-ratio-rule"], [*small, "--ratios", "0.1,0.2"]),
        (b[f"S-{FLIP}-{RETRAIN}-fold-ar"], [*small, *pts]),
        (b[f"S-{FLIP}-{ORIG}-fold-ar"], [*small, *pts]),
        (b[f"B-rec-{ORIG}-fold-ar-mild"], small),
        (d[f"G-{FLIP}-{ids.unlearned_id(M, FLIP, 'ssd')}"], [*small, "--settings", "G1:5,head"]),
        (c[f"C-RM-{UNIT}-fold-ar-mild"], small),
        (c[f"C-OM-{UNIT}-fold-ar-mild"], small),
        (c[f"C-MU-{UNIT}-fold-ar-mild-ssd"], [*small, *unl]),
        (d[f"D-{UNIT}-projection"], ["--ratios", "0.3", "--methods", "ssd"]),
        (lat[f"L-{M}-fold-ar-p10"], ["--lat-runs", "12", "--allow-busy",
                                     "--ratios-file", str(w.ratios)]),
        (lat[f"L-{M}-int8"], ["--ratios-file", str(w.ratios)]),
    ]
    outside = {ORIG, RETRAIN, *(ids.unlearned_id(M, FLIP, u) for u in METHODS),
               ids.tune_job_id(M, "confusion", "ssd")}  # fmt: skip
    inside = {j.id for j, _ in chosen}
    env.qdir.mkdir()
    store = env.store()
    try:
        store.add([Job(id=i, block="X", cmd=["true"], priority=1) for i in sorted(outside)])
        for i in outside:
            store.mark(i, "done")
        jobs = []
        for job, more in chosen:
            assert set(job.deps) <= outside | inside, (job.id, set(job.deps) - outside - inside)
            job.cmd = [*job.cmd, *more]
            jobs.append(job)
        store.add(list(reversed(jobs)))  # dependencies, not the order, must hold them back

        proc = env.start_runner("--exit-when-idle")
        out, _ = proc.communicate(timeout=3600)
        rows = {r["id"]: r for r in store.list()}
        logs = ""
        for job_id in inside:
            if rows[job_id]["status"] != "done":
                log = w.root / (rows[job_id]["log_path"] or f"logs/jobs/{job_id}.log")
                logs += f"\n--- {job_id}\n" + (log.read_text()[-3000:] if log.is_file() else "")
        assert all(rows[j]["status"] == "done" for j in inside), out[-2000:] + logs
        assert proc.returncode == 0

        rule_end = rows[f"B-{M}-ratio-rule"]["finished"]
        for job in jobs:
            if f"B-{M}-ratio-rule" in job.deps:
                assert rows[job.id]["started"] >= rule_end, job.id
        decided = yaml.safe_load(w.ratios.read_text())[M]
        assert {decided["mild"], decided["strong"]} <= {0.1, 0.2}
        mild = decided["mild"]
        om = ids.k_id(ORIG, "fold", "ar", mild)
        for folder in (w.k(om), w.root / "checkpoints" / "U" / ids.mu_id("ssd", om),
                       w.k(ids.k_id(ORIG, "fold", "ar", mild, rec=FLIP))):  # fmt: skip
            assert (folder / "DONE").is_file() and (folder / f"eval-{FLIP}" / "DONE").is_file()
        assert (w.root / "checkpoints" / "D" / "projection" / f"{UNIT}.DONE").is_file()
        lat_dir = w.root / "checkpoints" / "L"
        assert (lat_dir / ids.k_id(ORIG, "fold", "ar", 0.1) / "DONE").is_file()
        assert (lat_dir / f"K-{ORIG}-int8" / "DONE").is_file()

        # A second pass: every job exits at once with code 0.
        for job_id in inside:
            store.mark(job_id, "waiting", attempts=0)
        proc = env.start_runner("--exit-when-idle")
        out, _ = proc.communicate(timeout=1200)
        rows = {r["id"]: r for r in store.list()}
        assert all(rows[j]["status"] == "done" for j in inside), out[-2000:]
        for job_id in inside:
            assert rows[job_id]["finished"] - rows[job_id]["started"] < 60, job_id
    finally:
        env.cleanup()
