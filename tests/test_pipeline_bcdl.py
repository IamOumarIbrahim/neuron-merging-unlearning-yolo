"""Blocks B, C, D and L: job and point counts, IDs, dependencies, shared jobs, safe
commands, priorities, block A unchanged, and the dry run."""

import hashlib
import importlib.util
import json
import re
from collections import Counter

import pytest
import yaml

from nmu import paths
from nmu.pipelines import bcdl, ids
from nmu.queue import runner
from nmu.queue.blocks import BLOCKS, load_block

REPO = paths.repo_root()
EXP = REPO / "configs" / "experiments"
MODELS = ["yolov8n", "yolo11n"]
METHODS = ["ft", "neggrad_plus", "scrub", "ssd"]
GROUPS = {
    "B": {"ratio-rule": 2, "sweep": 72, "ref": 36, "ablation": 24, "recovery": 72},
    "C": {"RM": 50, "OM": 50, "UM": 200, "MU": 200},
    "D": {"sweep": 360, "designs": 60, "rates": 72, "projection": 10},
    "L": {"latency": 38, "efficiency": 4},
}
POINTS = {
    "B": {"sweep": 264, "ref": 132, "ablation": 168, "recovery": 72},
    "D": {"sweep": 1320, "designs": 780, "rates": 144},
}
PRIORITY = {"B": 11, "C": 12, "D": 13, "L": 14}
# sha256 of block A's jobs (id, block, cmd, deps, hours, priority) at commit bca71b4.
BLOCK_A_SHA = "60d30d3aa1f4a057786904cbef37e0ed044acef0e11d29ccfe0b77b5f2de6945"


def cfg(block):
    return yaml.safe_load((EXP / f"{block}.yaml").read_text())


_CACHE: dict = {}


def jobs(block):
    if block not in _CACHE:
        _CACHE[block] = load_block(EXP / f"{block}.yaml")
    return _CACHE[block]


def by_id(block):
    return {j.id: j for j in jobs(block)}


def flag(job, name, default=None):
    return bcdl.flag(job.cmd, name, default)


def script(job):
    return job.cmd[3]


def n_points(job):
    if script(job) == "scripts/pipeline_compress.py":
        return len(bcdl.point_list(job.cmd))
    return 0


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def t_ids():
    return {j.id for j in load_block(EXP / "T.yaml")}


def a_ids():
    return {j.id for j in load_block(EXP / "A.yaml")}


# --- counts and IDs -----------------------------------------------------------------


@pytest.mark.parametrize("block", ["B", "C", "D", "L"])
def test_counts_per_group(block):
    found = Counter(bcdl.group_of(block, j.id) for j in jobs(block))
    assert found == GROUPS[block]
    assert all(j.block == block for j in jobs(block))


@pytest.mark.parametrize("block", ["B", "D"])
def test_points_per_group(block):
    points = Counter()
    for j in jobs(block):
        points[bcdl.group_of(block, j.id)] += n_points(j)
    for group, want in POINTS[block].items():
        assert points[group] == want, group


def test_ratio_rule_points():
    rule = [j for j in jobs("B") if bcdl.group_of("B", j.id) == "ratio-rule"]
    assert sorted(j.id for j in rule) == [f"B-{m}-ratio-rule" for m in sorted(MODELS)]
    for j in rule:
        assert flag(j, "--ratios") == "0.1,0.2,0.3,0.5,0.7"
        assert flag(j, "--flip-id") == "confusion_r10_s0" and flag(j, "--variant") == "fold-ar"
        assert flag(j, "--mild-drop") == "1.0" and flag(j, "--strong-drop") == "5.0"


@pytest.mark.parametrize("block", ["B", "C", "D", "L"])
def test_unique_ids(block):
    found = [j.id for j in jobs(block)]
    assert len(found) == len(set(found))


def test_k_id_format():
    src = "T-yolov8n-confusion_r10_s0-e100"
    want = "K-T-yolov8n-confusion_r10_s0-e100-fold-ar-p30-rec-confusion_r10_s0"
    assert ids.k_id(src, "fold", "ar", 0.3, rec="confusion_r10_s0") == want
    assert ids.k_id(src, "int8", "none", None) == f"K-{src}-int8"
    assert ids.k_id(src, "fold", "ar", 0.05, design={"type": "G1", "g": 5}) == (
        f"K-{src}-fold-ar-p05-G1g5"
    )
    assert ids.k_id(src, "fold", "ar", 0.5, region="neck") == f"K-{src}-fold-ar-p50-neck"
    assert ids.model_of(want) == "yolov8n"
    assert ids.model_of(ids.mu_id("neggrad_plus", want)) == "yolov8n"
    with pytest.raises(ValueError):
        ids.k_id(src, "int8", "none", None, region="neck")
    with pytest.raises(ValueError):
        ids.p_tag(0.333)


# --- dependencies -------------------------------------------------------------------


def known_outside():
    rule = {ids.ratio_rule_id(m) for m in MODELS}
    return t_ids() | a_ids() | rule


@pytest.mark.parametrize("block", ["B", "C", "D", "L"])
def test_every_dependency_exists(block):
    allowed = known_outside() | set(by_id(block))
    for j in jobs(block):
        missing = [d for d in j.deps if d not in allowed]
        assert not missing, (j.id, missing)
        assert j.id not in j.deps


def test_no_dependency_cycle():
    graph = {}
    for block in ("B", "C", "D", "L"):
        for j in jobs(block):
            graph.setdefault(j.id, set()).update(j.deps)
    state = {}

    def visit(node):
        if state.get(node) == 1:
            raise AssertionError(f"cycle at {node}")
        if state.get(node) == 2 or node not in graph:
            return
        state[node] = 1
        for dep in graph[node]:
            visit(dep)
        state[node] = 2

    for node in graph:
        visit(node)


@pytest.mark.parametrize("block", ["B", "C", "D", "L"])
def test_jobs_wait_for_the_ratio_rule(block):
    """Every job that reads mild or strong waits for the ratio rule of its model."""
    for j in jobs(block):
        name = script(j)
        if name == "scripts/pipeline_compress.py":
            reads = bcdl.needs_ratios(j.cmd)
            model = ids.model_of(flag(j, "--source"))
        elif name == "scripts/pipeline_order.py":
            reads, model = True, ids.parse_unit(flag(j, "--unit"))[0]
        elif name == "scripts/pipeline_latency.py":
            reads = flag(j, "--p") in ("mild", "strong")
            model = ids.model_of(flag(j, "--source"))
        else:
            continue
        if reads:
            assert ids.ratio_rule_id(model) in j.deps, j.id


@pytest.mark.parametrize("block", ["B", "C", "D", "L"])
def test_jobs_wait_for_the_models_they_read(block):
    """The source model, the references and the block A unlearned models."""
    for j in jobs(block):
        name = script(j)
        if name in ("scripts/pipeline_compress.py", "scripts/pipeline_latency.py"):
            src = flag(j, "--source")
            assert src in j.deps, j.id
            for key in ("--ref", "--cref"):
                if flag(j, key):
                    assert flag(j, key) in j.deps, (j.id, key)
        if name == "scripts/pipeline_order.py":
            model, flip = ids.parse_unit(flag(j, "--unit"))
            pipe, u = flag(j, "--pipeline"), flag(j, "--unlearn")
            retrain = ids.train_id(model, ids.retain_view(flip))
            assert retrain in j.deps
            if pipe == "UM":
                assert ids.unlearned_id(model, flip, u) in j.deps
            if pipe in ("OM", "MU"):
                assert ids.train_id(model, flip) in j.deps
            if pipe == "MU":
                assert ids.tune_job_id(model, "confusion", u) in j.deps
        if name == "scripts/pipeline_projection.py":
            model, flip = ids.parse_unit(flag(j, "--unit"))
            want = {ids.train_id(model, flip), *(ids.unlearned_id(model, flip, u) for u in METHODS)}
            assert want <= set(j.deps)
        if name == "scripts/pipeline_ratio_rule.py":
            assert ids.train_id(flag(j, "--model"), "retain_r10_s0") in j.deps


def test_c_pipelines_wait_for_their_references():
    """O→M, U→M and M→U wait for R→M of the same setting (the compressed retraining
    reference), and M→U for O→M (the compressed original it unlearns)."""
    table = by_id("C")
    for j in jobs("C"):
        pipe = flag(j, "--pipeline")
        if pipe == "RM":
            continue
        rm = re.sub(r"^C-(UM|MU|OM)-", "C-RM-", j.id)
        rm = re.sub(r"-(ft|neggrad_plus|scrub|ssd)$", "", rm)
        assert rm in table and rm in j.deps, j.id
        if pipe == "MU":
            om = re.sub(r"-(ft|neggrad_plus|scrub|ssd)$", "", j.id.replace("C-MU-", "C-OM-"))
            assert om in table and om in j.deps, j.id


def test_every_unlearned_point_has_its_retraining_point():
    """Relapse needs C(θ_r) at every setting where an unlearned model is compressed."""
    for block in ("B", "D"):
        table = by_id(block)
        for j in jobs(block):
            if script(j) != "scripts/pipeline_compress.py":
                continue
            src = flag(j, "--source")
            if not src.startswith("A-"):
                continue
            model, flip = ids.parse_unit(src[2:].rsplit("-", 2)[0])
            retrain = ids.train_id(model, ids.retain_view(flip))
            twin = j.id.replace(src, retrain)
            assert twin in table, (j.id, twin)
            assert bcdl.point_list(table[twin].cmd) == bcdl.point_list(j.cmd)
            if flag(j, "--cref"):
                assert flag(j, "--cref") == retrain and twin in j.deps


def test_c_has_every_pipeline_of_every_setting():
    seen = Counter()
    for j in jobs("C"):
        key = (flag(j, "--unit"), flag(j, "--method"), flag(j, "--ratio"), "--recover" in j.cmd)
        seen[key] += 1
    assert len(seen) == 10 * 5 and set(seen.values()) == {10}
    nm = {k for k in seen if k[1] == "nm_silu"}
    assert nm and all(k[2] == "strong" and k[3] for k in nm)
    for j in jobs("C"):
        if flag(j, "--method") == "nm_silu":
            assert flag(j, "--repair") == "calib"


# --- recovery data ------------------------------------------------------------------


def test_block_B_recovery_uses_the_training_view():
    rec = [j for j in jobs("B") if bcdl.group_of("B", j.id) == "recovery"]
    assert len(rec) == 72
    for j in rec:
        src, flip = flag(j, "--source"), flag(j, "--flip-id")
        assert src == ids.train_id(ids.model_of(src), flip)
        assert flag(j, "--recover-view") == flip  # bad labels included (RQ1)
        assert flag(j, "--points") in ("mild", "strong")
    assert not any("--recover-view" in j.cmd for b in "CDL" for j in jobs(b))


# --- shared jobs --------------------------------------------------------------------


def test_shared_ids_have_the_same_command():
    blocks = ["T", "A", "B", "C", "D", "L"]
    seen: dict[str, tuple[str, list[str]]] = {}
    shared = Counter()
    for block in blocks:
        for j in load_block(EXP / f"{block}.yaml"):
            if j.id in seen:
                other, cmd = seen[j.id]
                assert cmd == j.cmd, (j.id, other, block)
                shared[(other, block)] += 1
            else:
                seen[j.id] = (block, j.cmd)
    assert shared == {("B", "D"): 36 + 36 + 6}


def test_shared_jobs_do_what_both_blocks_need():
    """The B and D copies: full evaluation everywhere (B) and the compressed retraining
    reference at mild and strong (D)."""
    b, d = by_id("B"), by_id("D")
    for job_id in set(b) & set(d):
        j = b[job_id]
        src = flag(j, "--source")
        if job_id.startswith("S-") and "retain" not in src:
            assert flag(j, "--full-at") == "all" and flag(j, "--cref") is not None
        if "retain" in src:
            assert flag(j, "--full-at") == "ms" and flag(j, "--cref") == src


# --- commands -----------------------------------------------------------------------


@pytest.mark.parametrize("block", ["B", "C", "D", "L"])
def test_no_forbidden_text_in_commands(block):
    """The running runner fills in only {views_dir}: no path, no other placeholder."""
    root = str(paths.data_root())
    for j in jobs(block):
        assert j.cmd[:3] == ["pixi", "run", "python"]
        for part in j.cmd:
            assert root not in part, (j.id, part)
            for bad in ("/home", "/run", "/media", "/mnt", "~", "$", "{", "}", str(REPO)):
                assert bad not in part, (j.id, part)
            assert not part.startswith("/"), (j.id, part)
        assert runner.expand(j.cmd) == j.cmd


@pytest.mark.parametrize("block", ["B", "C", "D", "L"])
def test_commands_parse(block):
    parsers = {}
    for j in jobs(block):
        name = script(j).removeprefix("scripts/").removesuffix(".py")
        if name not in parsers:
            parsers[name] = load_script(name).build_parser()
        parsers[name].parse_args(j.cmd[4:])  # exits on a bad argument


def test_models_in_commands_are_ids():
    pattern = re.compile(r"(T|A|K|U)-[A-Za-z0-9_.-]+")
    for block in ("B", "C", "D", "L"):
        for j in jobs(block):
            for key in ("--source", "--ref", "--cref"):
                if flag(j, key):
                    assert pattern.fullmatch(flag(j, key)), (j.id, key)


# --- priorities and hours -----------------------------------------------------------


@pytest.mark.parametrize("block", ["B", "C", "D", "L"])
def test_priorities(block):
    for j in jobs(block):
        want = 10 if j.id.endswith("-ratio-rule") else PRIORITY[block]
        assert j.priority == want, j.id
        assert j.priority > 9  # after block A


@pytest.mark.parametrize("block", ["B", "C", "D", "L"])
def test_hours_are_positive(block):
    assert all(j.est_hours > 0 for j in jobs(block))


# --- block A, the registry and the dry run ------------------------------------------


def test_block_A_unchanged():
    blob = json.dumps([[j.id, j.block, j.cmd, j.deps, j.est_hours, j.priority]
                       for j in load_block(EXP / "A.yaml")])  # fmt: skip
    assert hashlib.sha256(blob.encode()).hexdigest() == BLOCK_A_SHA


def test_registry():
    assert set(BLOCKS) == {"T", "A", "B", "C", "D", "L"}
    from nmu.pipelines.blocks import block_B, block_C, block_D, block_L

    assert [j.id for j in block_B(cfg("B"))] == [j.id for j in jobs("B")]
    assert len(block_C(cfg("C"))) == 500
    assert len(block_D(cfg("D"))) == 502
    assert len(block_L(cfg("L"))) == 42


@pytest.mark.parametrize(
    "code",
    [
        "import nmu.pipelines.bcdl",
        "import nmu.queue.blocks as b; assert len(b.load_block(b.Path('configs/experiments/D.yaml'))) == 502",
        "from nmu.pipelines.blocks import block_C; import nmu.queue.blocks",
        "import nmu.pipelines.steps",
    ],
)
def test_no_circular_import(code):
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True,
                            text=True, timeout=120, check=False)  # fmt: skip
    assert result.returncode == 0, result.stderr


def test_generators_import_nothing_heavy():
    import subprocess
    import sys

    code = ("import sys, nmu.queue.blocks as b; [b.load_block(b.Path(f'configs/experiments/{x}.yaml'))"
            " for x in 'BCDL']; print(sorted(m for m in ('torch', 'ultralytics') if m in sys.modules))")  # fmt: skip
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True,
                            text=True, timeout=120, check=False)  # fmt: skip
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize("block", ["B", "C", "D", "L"])
def test_dry_run_adds_nothing(tmp_path, block):
    from queue_helpers import Env

    env = Env(tmp_path)
    try:
        path = str(EXP / f"{block}.yaml")
        result = env.cli("add", path, "--dry-run")
        assert result.returncode == 0, result.stderr
        out = result.stdout
        total = round(sum(j.est_hours for j in jobs(block)), 2)
        assert f"Block {block}: {len(jobs(block))} jobs, {total:.2f} GPU-hours" in out
        for name, count in GROUPS[block].items():
            assert re.search(rf"{re.escape(name)}\s+{count} jobs", out), name
        assert "Nothing was added" in out
        assert env.store().list() == []
        assert not env.state.exists()
    finally:
        env.cleanup()


def test_dry_run_after_B_counts_the_shared_D_jobs(tmp_path):
    from queue_helpers import Env

    env = Env(tmp_path)
    try:
        assert env.cli("add", str(EXP / "B.yaml")).returncode == 0
        before = env.store().list()
        result = env.cli("add", str(EXP / "D.yaml"), "--dry-run")
        assert result.returncode == 0, result.stderr
        assert "Would add 424 jobs (78 already in the queue)" in result.stdout
        assert env.store().list() == before
    finally:
        env.cleanup()


# --- the ratio rule (pure) ----------------------------------------------------------


def test_decide_rule():
    from nmu.pipelines.ratios import decide

    base = 0.600
    maps = {0.1: 0.598, 0.2: 0.592, 0.3: 0.585, 0.5: 0.560, 0.7: 0.500}
    mild, strong, drops = decide(base, maps, 1.0, 5.0)
    assert (mild, strong) == (0.2, 0.5)
    assert drops[0.5] == pytest.approx(4.0)
    # exactly on the limit counts
    mild, strong, _ = decide(0.6, {0.1: 0.59, 0.2: 0.55, 0.3: 0.4}, 1.0, 5.0)
    assert (mild, strong) == (0.1, 0.2)
    # none qualifies: 0.1 for both
    assert decide(0.6, {0.1: 0.5, 0.2: 0.4}, 1.0, 5.0)[:2] == (0.1, 0.1)
    # only strong qualifies: mild falls back to 0.1, strong keeps its value
    assert decide(0.6, {0.1: 0.58, 0.3: 0.57, 0.5: 0.50}, 1.0, 5.0)[:2] == (0.1, 0.3)
    # largest p, not the first: a non-monotone curve
    assert decide(0.6, {0.1: 0.55, 0.2: 0.595, 0.3: 0.50}, 1.0, 5.0)[:2] == (0.2, 0.2)


# --- run-time sharing and the latency retry (no GPU: the heavy calls are replaced) ----


def _ratios_file(tmp_path, monkeypatch, mild=0.3, strong=0.5):
    from nmu.pipelines import ratios

    file = tmp_path / "ratios.yaml"
    monkeypatch.setenv(ratios.ENV, str(file))
    for m in MODELS:
        ratios.write_entry(m, {"mild": mild, "strong": strong})
    return file


def _capture(monkeypatch):
    from nmu.pipelines import steps

    calls = []

    def fake(source, method, repair, p, **kw):
        kw = {"design": None, "region": "all", "recover_view": None, "refs": None,
              "keep": False, "eval_name": None, **kw}  # fmt: skip
        kw.pop("hooks", None)
        kw["parts"] = list(kw.get("parts", ()))
        calls.append({"source": source, "method": method, "repair": repair, "p": p, **kw})
        return {"id": ids.k_id(source, method, repair, p, design=kw.get("design"),
                               region=kw.get("region", "all"), rec=kw.get("recover_view")),
                "metrics": {}}  # fmt: skip

    monkeypatch.setattr(steps, "compress_point", fake)
    return calls


def _run_point_job(job, file):
    module = load_script("pipeline_compress")
    assert module.main([*job.cmd[4:], "--ratios-file", str(file)]) == 0


def test_c_and_d_compute_the_same_points(tmp_path, monkeypatch):
    """U→M and O→M without recovery are block D sweep points: same K ID, same parts,
    same references, both saved. Block D runs after block C and reuses them."""
    from nmu.pipelines import steps

    file = _ratios_file(tmp_path, monkeypatch)
    calls = _capture(monkeypatch)
    unit, flip = "yolov8n-confusion_r10_s3", "confusion_r10_s3"
    d = by_id("D")
    for u in ("ssd", None):
        calls.clear()
        source = ids.unlearned_id("yolov8n", flip, u) if u else ids.train_id("yolov8n", flip)
        _run_point_job(d[f"S-{flip}-{source}-fold-ar"], file)
        d_calls = {c["p"]: c for c in calls}
        for ratio, p in (("mild", 0.3), ("strong", 0.5)):
            calls.clear()
            steps.order_pipeline(unit, "UM" if u else "OM", "fold", ratio, False, unlearn=u)
            (c_call,) = calls
            assert c_call == d_calls[p], (u, ratio)
        assert d_calls[0.1]["parts"] == ["forget"] and not d_calls[0.1]["keep"]


def test_shared_b_job_at_mild_matches_c(tmp_path, monkeypatch):
    from nmu.pipelines import steps

    file = _ratios_file(tmp_path, monkeypatch)
    calls = _capture(monkeypatch)
    flip = "confusion_r10_s1"
    source = ids.train_id("yolo11n", flip)
    _run_point_job(by_id("B")[f"S-{flip}-{source}-fold-ar"], file)
    b_calls = {c["p"]: c for c in calls}
    assert all(c["parts"] == list(steps.FULL) for c in calls)  # block B: every point full
    calls.clear()
    steps.order_pipeline("yolo11n-" + flip, "OM", "fold", "strong", False)
    assert calls[0] == b_calls[0.5]
    assert set(b_calls[0.5]["refs"]) == {"agree_f1_raw", "agree_f1"}
    assert set(b_calls[0.1]["refs"]) == {"agree_f1_raw"}


def test_recovery_points_name_their_view(tmp_path, monkeypatch):
    """Block B recovers on the training view, block C on the retain view."""
    from nmu.pipelines import steps

    file = _ratios_file(tmp_path, monkeypatch)
    calls = _capture(monkeypatch)
    job = by_id("B")["B-rec-T-yolov8n-uniform_r10_s2-e100-nm_silu-calib-strong"]
    _run_point_job(job, file)
    assert calls[0]["recover_view"] == "uniform_r10_s2" and calls[0]["keep"] is False
    calls.clear()
    steps.order_pipeline("yolov8n-confusion_r10_s2", "UM", "fold", "mild", True, unlearn="ft")
    assert calls[0]["recover_view"] == "retain_r10_s2" and calls[0]["keep"] is True


def test_latency_waits_while_the_gpu_is_busy(tmp_path, monkeypatch):
    import nmu.eval as ne
    from nmu.pipelines import steps

    monkeypatch.setenv("NM_DATA_ROOT", str(tmp_path))
    run = tmp_path / "runs" / "T" / "T-yolov8n-confusion_r10_s0-e100"
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "last.pt").write_bytes(b"x")
    (run / "DONE").write_text("ok\n")
    busy = iter([True, True, False])
    seen = []
    monkeypatch.setattr(ne, "efficiency", lambda model: {"params": 1})
    monkeypatch.setattr(ne, "latency", lambda model, device, **kw: (
        {"lat_gpu_busy": next(busy), "lat_gpu_other_pct": 50.0} if device == "gpu"
        else {"lat_cpu_ms": 1.0}))  # fmt: skip
    out = steps.latency("T-yolov8n-confusion_r10_s0-e100", "none", flip_id="confusion_r10_s0",
                        retries=10, wait_s=60, sleep=seen.append)  # fmt: skip
    assert seen == [60, 60] and out["lat_gpu_attempts"] == 3 and out["lat_cpu_ms"] == 1.0
    assert (tmp_path / "checkpoints" / "L" / "T-yolov8n-confusion_r10_s0-e100" / "DONE").is_file()

    monkeypatch.setattr(steps, "_compress", lambda pt, flip, hooks: ("net", {}))
    monkeypatch.setattr(ne, "latency", lambda model, device, **kw: (
        {"lat_gpu_busy": True, "lat_gpu_other_pct": 90.0}))  # fmt: skip
    seen.clear()
    out = steps.latency("T-yolov8n-confusion_r10_s0-e100", "int8", flip_id="confusion_r10_s0",
                        sleep=seen.append)  # fmt: skip
    assert "lat_gpu_busy" not in out and seen == []  # simulated INT8: efficiency only
    with pytest.raises(RuntimeError, match="stayed busy"):
        steps.latency("T-yolov8n-confusion_r10_s0-e100", "fold", repair="ar", p=0.3,
                      flip_id="confusion_r10_s0", retries=2, wait_s=1, sleep=seen.append)  # fmt: skip
    assert seen == [1, 1]
    folder = tmp_path / "checkpoints" / "L" / "K-T-yolov8n-confusion_r10_s0-e100-fold-ar-p30"
    assert not (folder / "DONE").exists() and not (folder / "metrics.json").exists()
