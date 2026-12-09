"""scripts/pipeline_eval.py, and one job of each block A group run by the real queue runner."""

import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from nmu import paths

REPO = paths.repo_root()
A_CONFIG = REPO / "configs" / "experiments" / "A.yaml"
ORIG, RETAIN, CLEAN = (
    "T-yolov8n-confusion_r10_s0-e100",
    "T-yolov8n-retain_r10_s0-e100",
    "T-yolov8n-clean_s0-e100",
)
FLIP = "confusion_r10_s0"
SMALL = ["--limit", "8", "--batch", "8"]  # block T trains on the same GPU


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def smoke_model() -> Path:
    path = paths.runs_dir() / "smoke" / "smoke-yolov8n" / "weights" / "last.pt"
    if not path.is_file():
        pytest.skip("M04 smoke run missing: pixi run python scripts/train.py --smoke")
    return path


def fake_run(runs_root: Path, run_id: str, weights: Path | None, done: bool = True) -> Path:
    """A finished block T run folder whose last.pt is the given model (a symlink)."""
    folder = runs_root / "T" / run_id
    (folder / "weights").mkdir(parents=True, exist_ok=True)
    if weights is not None:
        (folder / "weights" / "last.pt").symlink_to(weights)
    else:
        (folder / "weights" / "last.pt").write_bytes(b"not a model")
    if done:
        (folder / "DONE").write_text("ok\n")
    return folder


def a_jobs():
    from nmu.pipelines.blocks import block_A

    return {j.id: j for j in block_A(yaml.safe_load(A_CONFIG.read_text()))}


class Counter:
    """Wraps nmu.eval.evaluate and counts the calls."""

    def __init__(self, fn=None, fail=False):
        self.fn, self.fail, self.calls = fn, fail, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.fail:
            out = Path(kwargs["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            (out / "boxes.npz").write_bytes(b"half written")
            raise RuntimeError("killed in the middle of the evaluation")
        return self.fn(*args, **kwargs)


# --- fast tests (no GPU) ------------------------------------------------------------


def test_scripts_exist():
    for job in a_jobs().values():
        assert (REPO / job.cmd[3]).is_file(), job.cmd[3]


def test_eval_commands_parse():
    from nmu.pipelines.blocks import group_of

    parser = load_script("pipeline_eval").build_parser()
    for job in a_jobs().values():
        if group_of(job.id).startswith("eval"):
            args = parser.parse_args(job.cmd[4:])
            assert args.limit is None and args.runs_root is None


def test_eval_folder_names(tmp_path):
    script = load_script("pipeline_eval")
    assert script.eval_folder(ORIG, FLIP, tmp_path) == tmp_path / "T" / ORIG / f"eval-{FLIP}"
    assert script.eval_folder(CLEAN, None, tmp_path) == tmp_path / "T" / CLEAN / "eval-clean"


def test_eval_refuses_bad_input(tmp_path, monkeypatch):
    import nmu.eval as ne

    script = load_script("pipeline_eval")
    counter = Counter(fail=True)
    monkeypatch.setattr(ne, "evaluate", counter)
    fake_run(tmp_path, ORIG, None)
    fake_run(tmp_path, "T-yolov8n-confusion_r10_s1-e100", None, done=False)
    root = ["--runs-root", str(tmp_path)]
    cases = [
        ["--run-id", "/tmp/model.pt", "--parts", "test"],  # a path, not a run ID
        ["--run-id", "T-yolov8n-confusion_r10_s1-e100", "--parts", "test"],  # no DONE
        ["--run-id", "T-yolov8n-confusion_r20_s2-e100", "--parts", "test"],  # no run
        ["--run-id", ORIG, "--parts", "test,forget"],  # forget needs a flip set
        ["--run-id", ORIG, "--flip-id", FLIP, "--parts", "agreement"],  # needs --ref-run
        ["--run-id", ORIG, "--flip-id", "confusion_r10", "--parts", "test"],  # bad flip ID
    ]
    for args in cases:
        assert script.main(args + root) != 0, args
    assert counter.calls == 0


def test_eval_settings_mismatch_is_an_error(tmp_path, monkeypatch):
    """A finished folder with other settings is never silently reused or overwritten."""
    import nmu.eval as ne

    script = load_script("pipeline_eval")
    counter = Counter(fail=True)
    monkeypatch.setattr(ne, "evaluate", counter)
    fake_run(tmp_path, CLEAN, None)
    folder = script.eval_folder(CLEAN, None, tmp_path)
    folder.mkdir(parents=True)
    record = {"run_id": CLEAN, "flip_id": None, "ref_run": None, "parts": ["test"],
              "eval_limit": 8, "test_map": 0.5}  # fmt: skip
    (folder / "metrics.json").write_text(json.dumps(record))
    (folder / "DONE").write_text("ok\n")
    assert script.main(["--run-id", CLEAN, "--parts", "test", "--runs-root", str(tmp_path)]) == 1
    assert counter.calls == 0
    assert json.loads((folder / "metrics.json").read_text()) == record
    # The same settings: done, exits at once with code 0.
    args = ["--run-id", CLEAN, "--parts", "test", "--limit", "8", "--runs-root", str(tmp_path)]
    assert script.main(args) == 0 and counter.calls == 0


# --- GPU tests on the smoke model ---------------------------------------------------


@pytest.mark.slow
@pytest.mark.gpu
def test_eval_done_and_skip(tmp_path, monkeypatch, capsys):
    import nmu.eval as ne

    smoke = smoke_model()
    script = load_script("pipeline_eval")
    counter = Counter(ne.evaluate)
    monkeypatch.setattr(ne, "evaluate", counter)
    fake_run(tmp_path, ORIG, smoke)
    fake_run(tmp_path, RETAIN, smoke)
    args = ["--run-id", ORIG, "--flip-id", FLIP, "--ref-run", RETAIN,
            "--parts", "test,forget,control,agreement", "--runs-root", str(tmp_path), *SMALL]  # fmt: skip
    assert script.main(args) == 0
    assert counter.calls == 1
    folder = tmp_path / "T" / ORIG / f"eval-{FLIP}"
    for name in ("metrics.json", "test_stats.npz", "boxes.npz", "DONE"):
        assert (folder / name).is_file(), name
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["run_id"] == ORIG and metrics["flip_id"] == FLIP
    assert metrics["ref_run"] == RETAIN and metrics["eval_limit"] == 8
    assert metrics["parts"] == ["test", "forget", "control", "agreement"]
    for key in ("test_map", "forget_blp", "mem_auc", "agree_f1"):
        assert key in metrics and not math.isnan(metrics[key]), key
    assert metrics["agree_f1"] == pytest.approx(1.0)  # same weights as the reference
    assert str(tmp_path) not in (folder / "metrics.json").read_text()
    stamp = (folder / "DONE").stat().st_mtime_ns

    # Run again: exits at once with code 0, evaluate is not called.
    capsys.readouterr()
    assert script.main(args) == 0
    assert counter.calls == 1
    assert "already done" in capsys.readouterr().out
    assert (folder / "DONE").stat().st_mtime_ns == stamp


@pytest.mark.slow
@pytest.mark.gpu
def test_eval_killed(tmp_path, monkeypatch):
    """metrics.json without DONE (a job killed halfway) is redone, not skipped."""
    import nmu.eval as ne

    smoke = smoke_model()
    script = load_script("pipeline_eval")
    real = ne.evaluate
    fake_run(tmp_path, CLEAN, smoke)
    folder = script.eval_folder(CLEAN, None, tmp_path)
    args = ["--run-id", CLEAN, "--parts", "test", "--runs-root", str(tmp_path), *SMALL]

    # A first attempt dies inside the evaluation: no DONE is written.
    dying = Counter(fail=True)
    monkeypatch.setattr(ne, "evaluate", dying)
    with pytest.raises(RuntimeError):
        script.main(args)
    assert dying.calls == 1 and not (folder / "DONE").exists()

    # Leave a stale metrics.json, as a job killed after writing it but before DONE.
    (folder / "metrics.json").write_text(json.dumps({"run_id": CLEAN, "test_map": -1.0}))
    counter = Counter(real)
    monkeypatch.setattr(ne, "evaluate", counter)
    assert script.main(args) == 0
    assert counter.calls == 1
    metrics = json.loads((folder / "metrics.json").read_text())
    assert 0 <= metrics["test_map"] <= 1 and metrics["parts"] == ["test"]
    for name in ("test_stats.npz", "boxes.npz", "DONE"):
        assert (folder / name).is_file(), name
    assert script.main(args) == 0 and counter.calls == 1


@pytest.mark.slow
@pytest.mark.gpu
def test_job_commands_run(tmp_path):
    """One job of each block A group, with its real command plus small test settings,
    runs through a temporary queue with the real runner and ends with exit code 0.

    The temporary data root links to the real datasets and weights. Its block T runs
    are the smoke YOLOv8n. Tuned settings go to a temporary config folder, never to
    configs/unlearn/ in the repository.
    """
    sys.path.insert(0, str(Path(__file__).parent))
    import unlearn_case as case
    from nmu.queue.store import Job
    from queue_helpers import Env

    smoke = smoke_model()
    data = case.build_views()
    real_root = paths.data_root()
    settings = REPO / ".ultralytics" / "settings.json"
    saved = settings.read_bytes() if settings.is_file() else None
    configs_before = sorted(p.name for p in (REPO / "configs" / "unlearn").iterdir())

    env = Env(tmp_path)
    for name in ("datasets", "weights"):
        (env.root / name).symlink_to(real_root / name)
    runs_root = env.root / "runs"
    for run_id in (ORIG, RETAIN, CLEAN):
        fake_run(runs_root, run_id, smoke)
    pixi = shutil.which("pixi") or str(Path.home() / ".pixi" / "bin" / "pixi")
    if not Path(pixi).is_file():
        pytest.skip("pixi not found")
    env.env["PATH"] = f"{Path(pixi).parent}{os.pathsep}{env.env.get('PATH', '')}"

    config_dir = tmp_path / "configs-unlearn"
    data_json = json.dumps({"retain_view": data.retain_view, "forget_view": data.forget_view,
                            "train_view": data.train_view, "imgsz": data.imgsz})  # fmt: skip
    hooks = ["--config-dir", str(config_dir), "--data", data_json, "--batch", "8",
             "--workers", "2", "--eval-batch", "8"]  # fmt: skip
    extra = {
        f"A-yolov8n-{FLIP}-eval-orig": SMALL,
        f"A-yolov8n-{FLIP}-eval-retrain": SMALL,
        "A-yolov8n-clean_s0-eval": SMALL,
        "A-yolov8n-confusion-tune-ft": [
            *hooks,
            "--val-view",
            case.VAL,
            "--hparams",
            '{"epochs": 1}',
        ],
        f"A-yolov8n-{FLIP}-ft-sel": [*hooks, "--limit", "8"],
        f"A-yolov8n-{FLIP}-ft-ep1": [*hooks, "--limit", "8"],
    }
    table = a_jobs()
    env.qdir.mkdir()
    store = env.store()
    try:
        store.add([Job(id=t, block="T", cmd=["true"], priority=1) for t in (ORIG, RETAIN, CLEAN)])
        for t in (ORIG, RETAIN, CLEAN):
            store.mark(t, "done")
        chosen = []
        for job_id, more in extra.items():
            job = table[job_id]
            assert set(job.deps) <= {ORIG, RETAIN, CLEAN, "A-yolov8n-confusion-tune-ft"}
            job.cmd = [*job.cmd, *more]
            chosen.append(job)
        # Add the unlearning jobs first: the dependency, not the order, must hold them back.
        store.add(sorted(chosen, key=lambda j: "tune" in j.id))

        proc = env.start_runner("--exit-when-idle")
        out, _ = proc.communicate(timeout=1800)
        rows = {r["id"]: r for r in store.list()}
        logs = ""
        for job_id in extra:
            if rows[job_id]["status"] != "done":
                log = env.root / (rows[job_id]["log_path"] or f"logs/jobs/{job_id}.log")
                logs += f"\n--- {job_id}\n" + (log.read_text()[-3000:] if log.is_file() else "")
        assert all(rows[j]["status"] == "done" for j in extra), out[-2000:] + logs
        assert proc.returncode == 0

        # The tuning job ran before the unlearning jobs that read its setting.
        tune_end = rows["A-yolov8n-confusion-tune-ft"]["finished"]
        for job_id in (f"A-yolov8n-{FLIP}-ft-sel", f"A-yolov8n-{FLIP}-ft-ep1"):
            assert rows[job_id]["started"] >= tune_end
        assert (config_dir / "yolov8n-confusion.yaml").is_file()

        # Every output exists with DONE.
        for run_id, sub in (
            (ORIG, f"eval-{FLIP}"),
            (RETAIN, f"eval-{FLIP}"),
            (CLEAN, "eval-clean"),
        ):
            assert (runs_root / "T" / run_id / sub / "DONE").is_file(), (run_id, sub)
        for run_id in (f"A-yolov8n-{FLIP}-ft-sel", f"A-yolov8n-{FLIP}-ft-ep1"):
            folder = env.root / "checkpoints" / "A" / run_id
            assert (folder / "DONE").is_file()
            metrics = json.loads((folder / "metrics.json").read_text())
            assert metrics["setting"].startswith("selected:") and metrics["hparams"]["epochs"] == 1
            assert metrics["ref"] == RETAIN
        ablation = json.loads(
            (
                env.root / "checkpoints" / "A" / f"A-yolov8n-{FLIP}-ft-ep1" / "metrics.json"
            ).read_text()
        )
        assert ablation["setting"].endswith("+override")

        # A second pass over the same jobs: every job exits at once with code 0.
        for job_id in extra:
            store.mark(job_id, "waiting", attempts=0)
        proc = env.start_runner("--exit-when-idle")
        out, _ = proc.communicate(timeout=600)
        rows = {r["id"]: r for r in store.list()}
        assert all(rows[j]["status"] == "done" for j in extra), out[-2000:]
        for job_id in extra:
            assert rows[job_id]["finished"] - rows[job_id]["started"] < 60, job_id
    finally:
        env.cleanup()
        if saved is not None:
            settings.write_bytes(saved)
    assert sorted(p.name for p in (REPO / "configs" / "unlearn").iterdir()) == configs_before
