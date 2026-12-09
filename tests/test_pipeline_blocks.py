"""Block A job generator: counts, IDs, dependencies, pairing, priorities, safe commands."""

import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter

import pytest
import yaml

from nmu import flips, paths
from nmu.queue import runner
from nmu.queue.blocks import BLOCKS, block_T, load_block

REPO = paths.repo_root()
CONFIG = REPO / "configs" / "experiments" / "A.yaml"
T_CONFIG = REPO / "configs" / "experiments" / "T.yaml"
MODELS = ["yolov8n", "yolo11n"]
METHODS = ["ft", "neggrad_plus", "scrub", "ssd"]
GROUPS = {"eval-orig": 40, "eval-retrain": 40, "eval-clean": 6, "tune": 16, "run": 160,
          "ablation": 24}  # fmt: skip


def cfg():
    return yaml.safe_load(CONFIG.read_text())


def jobs():
    from nmu.pipelines.blocks import block_A

    return block_A(cfg())


def by_id():
    return {j.id: j for j in jobs()}


def flag(job, name):
    return job.cmd[job.cmd.index(name) + 1]


def has(job, name):
    return name in job.cmd


def group(job):
    from nmu.pipelines.blocks import group_of

    return group_of(job.id)


def retain_of(model, flip):
    _, rate, seed = flips.parse_flip_id(flip)
    return f"T-{model}-retain_r{round(rate * 100):02d}_s{seed}-e100"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- counts and IDs -----------------------------------------------------------------


def test_counts_per_group():
    all_jobs = jobs()
    assert len(all_jobs) == 286
    assert Counter(group(j) for j in all_jobs) == GROUPS
    assert all(j.block == "A" for j in all_jobs)


def test_unique_ids():
    ids = [j.id for j in jobs()]
    assert len(set(ids)) == len(ids) == 286


def test_flip_sets_are_the_study_sets():
    runs = [j for j in jobs() if group(j) == "run"]
    flips_used = {flag(j, "--flip-id") for j in runs}
    assert flips_used == set(flips.study_flip_ids())
    assert len(flips_used) == 20


def test_id_patterns():
    expect = set()
    for m in MODELS:
        for f in flips.study_flip_ids():
            expect |= {f"A-{m}-{f}-eval-orig", f"A-{m}-{f}-eval-retrain"}
            expect |= {f"A-{m}-{f}-{meth}-sel" for meth in METHODS}
        expect |= {f"A-{m}-clean_s{s}-eval" for s in (0, 1, 2)}
        expect |= {f"A-{m}-{t}-tune-{meth}" for t in ("confusion", "uniform") for meth in METHODS}
        expect |= {f"A-{m}-confusion_r10_s{s}-ft-ep{e}" for s in (0, 1, 2) for e in (1, 2, 5, 10)}
    assert set(by_id()) == expect


# --- dependencies -------------------------------------------------------------------


def test_every_dependency_is_a_block_A_or_T_job():
    a_ids = set(by_id())
    t_ids = {j.id for j in block_T(yaml.safe_load(T_CONFIG.read_text()))}
    for job in jobs():
        assert job.deps, job.id
        for dep in job.deps:
            assert dep in a_ids or dep in t_ids, (job.id, dep)
        assert job.id not in job.deps


def test_dependencies_per_group():
    for job in jobs():
        g = group(job)
        m = job.id.split("-")[1]
        if g == "eval-orig":
            run = flag(job, "--run-id")
            assert set(job.deps) == {run, flag(job, "--ref-run")}
        elif g in ("eval-retrain", "eval-clean"):
            assert job.deps == [flag(job, "--run-id")]
        elif g == "tune":
            flip = flag(job, "--flip-id")
            assert set(job.deps) == {f"T-{m}-{flip}-e100", retain_of(m, flip)}
        else:  # run and ablation: the tuning job of the method, both training jobs
            flip, method = flag(job, "--flip-id"), flag(job, "--method")
            flip_type = flips.parse_flip_id(flip)[0]
            assert set(job.deps) == {
                f"A-{m}-{flip_type}-tune-{method}",
                f"T-{m}-{flip}-e100",
                retain_of(m, flip),
            }


def test_selected_runs_wait_for_their_tuning_job():
    """An unlearning run must never start before the tuned setting it reads exists."""
    table = by_id()
    for job in jobs():
        if has(job, "--selected"):
            tune = [d for d in job.deps if "-tune-" in d]
            assert len(tune) == 1, job.id
            t = table[tune[0]]
            assert flag(t, "--method") == flag(job, "--method")
            assert t.id.split("-")[1] == job.id.split("-")[1]  # same model
            assert flips.parse_flip_id(flag(t, "--flip-id"))[0] == flips.parse_flip_id(
                flag(job, "--flip-id"))[0]  # fmt: skip


def test_no_dependency_cycle():
    """Every A dependency is a tuning job, and tuning jobs depend on block T only."""
    table = by_id()
    for job in jobs():
        for dep in job.deps:
            if dep in table:
                assert group(table[dep]) == "tune"
                assert all(d.startswith("T-") for d in table[dep].deps)


# --- commands -----------------------------------------------------------------------


def test_reference_pairing():
    """Originals use the retraining model of the same model, rate and seed."""
    for job in jobs():
        g = group(job)
        m = job.id.split("-")[1]
        if g == "eval-orig":
            flip = flag(job, "--flip-id")
            assert flag(job, "--run-id") == f"T-{m}-{flip}-e100"
            assert flag(job, "--ref-run") == retain_of(m, flip)
        elif g == "eval-retrain":
            flip = flag(job, "--flip-id")
            assert flag(job, "--run-id") == retain_of(m, flip)
            assert not has(job, "--ref-run")
        elif g == "eval-clean":
            assert re.fullmatch(rf"T-{m}-clean_s[012]-e100", flag(job, "--run-id"))
            assert not has(job, "--flip-id") and not has(job, "--ref-run")
        elif g in ("run", "ablation"):
            flip = flag(job, "--flip-id")
            assert flag(job, "--model") == f"T-{m}-{flip}-e100"
            assert flag(job, "--ref") == retain_of(m, flip)
        else:
            flip = flag(job, "--flip-id")
            assert flag(job, "--model") == f"T-{m}-{flip}-e100"
            assert re.fullmatch(r"(confusion|uniform)_r10_s0", flip)


def test_eval_commands():
    for job in jobs():
        g = group(job)
        if not g.startswith("eval"):
            continue
        assert job.cmd[:4] == ["pixi", "run", "python", "scripts/pipeline_eval.py"]
        parts = {"eval-orig": "test,forget,control,agreement", "eval-retrain": "test,forget,control",
                 "eval-clean": "test"}[g]  # fmt: skip
        assert flag(job, "--parts") == parts
    ids = by_id()
    for m in MODELS:
        for f in flips.study_flip_ids():
            assert flag(ids[f"A-{m}-{f}-eval-retrain"], "--flip-id") == f


def test_tune_commands():
    for job in jobs():
        if group(job) != "tune":
            continue
        assert job.cmd[:4] == ["pixi", "run", "python", "scripts/unlearn_tune.py"]
        m, flip_type, method = re.fullmatch(r"A-(\w+?)-(\w+)-tune-(\w+)", job.id).groups()
        assert flag(job, "--flip-id") == f"{flip_type}_r10_s0"
        assert flag(job, "--model") == f"T-{m}-{flip_type}_r10_s0-e100"
        assert flag(job, "--method") == method
        assert not has(job, "--config-dir") and not has(job, "--hparams")


def test_run_and_ablation_commands():
    parser = load_script("unlearn").build_parser()
    for job in jobs():
        g = group(job)
        if g not in ("run", "ablation"):
            continue
        assert job.cmd[:4] == ["pixi", "run", "python", "scripts/unlearn.py"]
        args = parser.parse_args(job.cmd[4:])
        assert args.selected and args.grid_index is None
        assert args.run_id == job.id
        assert args.seed == flips.parse_flip_id(args.flip_id)[2]
        assert args.config_dir is None and args.out_root is None and args.limit is None
        if g == "run":
            assert job.id == f"A-{job.id.split('-')[1]}-{args.flip_id}-{args.method}-sel"
            assert args.hparams is None
        else:
            epochs = int(re.search(r"-ft-ep(\d+)$", job.id).group(1))
            assert args.method == "ft" and args.flip_id.startswith("confusion_r10_s")
            assert json.loads(args.hparams) == {"epochs": epochs}


def test_priorities():
    for job in jobs():
        g = group(job)
        if g in ("eval-orig", "eval-retrain", "eval-clean", "tune"):
            assert job.priority == 6, job.id
        elif g == "run":
            want = 7 if "-confusion_r10_s0-" in job.id else 8
            assert job.priority == want, job.id
        else:
            assert job.priority == 9, job.id
    t_jobs = block_T(yaml.safe_load(T_CONFIG.read_text()))
    assert max(j.priority for j in t_jobs) < min(j.priority for j in jobs())
    assert Counter(j.priority for j in jobs()) == {6: 102, 7: 8, 8: 152, 9: 24}


def test_est_hours_come_from_the_yaml():
    est = cfg()["est_hours"]
    want = {"eval-orig": est["eval"], "eval-retrain": est["eval"], "eval-clean": est["eval"],
            "tune": est["tune"], "run": est["run"], "ablation": est["ablation"]}  # fmt: skip
    for job in jobs():
        assert job.est_hours == want[group(job)]


def _allowed_braces(job):
    """``{views_dir}`` anywhere, and the JSON object that follows ``--hparams``."""
    ok = set()
    if "--hparams" in job.cmd:
        value = flag(job, "--hparams")
        assert isinstance(json.loads(value), dict)
        ok.add(job.cmd.index("--hparams") + 1)
    return ok


def test_no_forbidden_text_in_commands():
    """The running runner fills in only {views_dir}: no path, no other placeholder."""
    root = str(paths.data_root())
    for job in jobs():
        allowed = _allowed_braces(job)
        for k, part in enumerate(job.cmd):
            assert root not in part, (job.id, part)
            for bad in ("/home", "/run", "/media", "/mnt", "~", "$", str(REPO)):
                assert bad not in part, (job.id, part)
            assert not part.startswith("/"), (job.id, part)
            rest = part.replace("{views_dir}", "")
            if k not in allowed:
                assert "{" not in rest and "}" not in rest, (job.id, part)
        # The runner's own expansion leaves every block A command unchanged.
        assert runner.expand(job.cmd) == job.cmd


# --- registry and the command line --------------------------------------------------


def test_registry_and_load_block():
    assert "A" in BLOCKS and "T" in BLOCKS
    loaded = load_block(CONFIG)
    assert [j.id for j in loaded] == [j.id for j in jobs()]


@pytest.mark.parametrize(
    "code",
    [
        "import nmu.pipelines.blocks",
        "import nmu.queue.blocks as b; assert len(b.load_block(b.Path('configs/experiments/A.yaml'))) == 286",
        "from nmu.pipelines.blocks import block_A; import nmu.queue.blocks",
    ],
)
def test_no_circular_import(code):
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True,
                            text=True, timeout=120, check=False)  # fmt: skip
    assert result.returncode == 0, result.stderr


def test_dry_run_adds_nothing(tmp_path):
    from queue_helpers import Env

    env = Env(tmp_path)
    try:
        result = env.cli("add", str(CONFIG), "--dry-run")
        assert result.returncode == 0, result.stderr
        out = result.stdout
        assert "286 jobs" in out
        total = round(sum(j.est_hours for j in jobs()), 2)
        assert f"{total:.2f} GPU-hours" in out
        for name, count in GROUPS.items():
            assert re.search(rf"{re.escape(name)}\s+{count} jobs", out), name
        assert "Nothing was added" in out
        assert env.store().list() == []
        assert not env.state.exists()

        # The real add then adds them all.
        result = env.cli("add", str(CONFIG))
        assert result.returncode == 0, result.stderr
        assert len(env.store().list()) == 286
        # A dry run now reports them as already in the queue and changes nothing.
        before = env.store().list()
        result = env.cli("add", str(CONFIG), "--dry-run")
        assert result.returncode == 0 and "286 already in the queue" in result.stdout
        assert env.store().list() == before
    finally:
        env.cleanup()


def test_dry_run_on_block_T(tmp_path):
    from queue_helpers import Env

    env = Env(tmp_path)
    result = env.cli("add", str(T_CONFIG), "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "68 jobs" in result.stdout and "Nothing was added" in result.stdout
    assert env.store().list() == []
