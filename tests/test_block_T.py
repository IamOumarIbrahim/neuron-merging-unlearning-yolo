import re
from collections import Counter

import yaml

from nmu import paths
from nmu.queue.blocks import block_T, load_block

CONFIG = paths.repo_root() / "configs" / "experiments" / "T.yaml"
MODELS = ["yolov8n", "yolo11n"]


def cfg():
    return yaml.safe_load(CONFIG.read_text())


def flag(job, name):
    return job.cmd[job.cmd.index(name) + 1]


def test_block_T():
    jobs = block_T(cfg())
    assert len(jobs) == 68
    ids = [j.id for j in jobs]
    assert len(set(ids)) == 68
    for model in MODELS:
        assert f"T-{model}-clean_s0-e100" in ids
        assert f"T-{model}-clean_s1-e100" in ids
        assert f"T-{model}-clean_s2-e100" in ids

    first = {j.id for j in jobs if j.priority == 1}
    assert first == {
        f"T-{m}-{view}-e100" for m in MODELS for view in ("confusion_r10_s0", "retain_r10_s0")
    }


def test_counts_per_group():
    jobs = block_T(cfg())
    kinds = Counter(re.match(r"T-[a-z0-9]+-([a-z]+)_", j.id).group(1) for j in jobs)
    assert kinds == {"clean": 6, "retain": 22, "confusion": 22, "uniform": 18}
    assert Counter(j.priority for j in jobs) == {1: 4, 2: 16, 3: 6, 4: 36, 5: 6}
    hours = cfg()["est_hours"]  # the measured value lives in T.yaml (1.9 since E1)
    assert all(j.est_hours == hours and j.block == "T" and j.deps == [] for j in jobs)


def test_priority_rules():
    by_id = {j.id: j.priority for j in block_T(cfg())}
    for m in MODELS:
        for s in (1, 2, 3, 4):
            assert by_id[f"T-{m}-confusion_r10_s{s}-e100"] == 2
            assert by_id[f"T-{m}-retain_r10_s{s}-e100"] == 2
        for s in (0, 1, 2):
            assert by_id[f"T-{m}-uniform_r10_s{s}-e100"] == 3
            for rate in ("05", "20"):
                assert by_id[f"T-{m}-confusion_r{rate}_s{s}-e100"] == 4
                assert by_id[f"T-{m}-uniform_r{rate}_s{s}-e100"] == 4
                assert by_id[f"T-{m}-retain_r{rate}_s{s}-e100"] == 4
            assert by_id[f"T-{m}-clean_s{s}-e100"] == 5


def test_commands():
    for job in block_T(cfg()):
        assert job.cmd[:4] == ["pixi", "run", "python", "scripts/train.py"]
        model, view, epochs = re.fullmatch(r"T-(\w+)-(.+)-e(\d+)", job.id).groups()
        assert flag(job, "--run-id") == job.id
        assert flag(job, "--model") == model
        assert flag(job, "--epochs") == epochs == "100"
        assert flag(job, "--block") == "T"
        seed = re.search(r"_s(\d+)$", view).group(1)
        assert flag(job, "--seed") == seed
        data_view = "clean" if view.startswith("clean_s") else view
        assert flag(job, "--data") == f"{{views_dir}}/{data_view}.yaml"


def test_no_absolute_paths_in_commands():
    for job in block_T(cfg()):
        for part in job.cmd:
            assert not part.startswith("/"), part
            assert str(paths.repo_root()) not in part


def test_epochs_is_one_field():
    changed = cfg()
    changed["epochs"] = 50
    jobs = block_T(changed)
    assert len(jobs) == 68
    assert all(j.id.endswith("-e50") and flag(j, "--epochs") == "50" for j in jobs)


def test_load_block_reads_the_yaml():
    assert len(load_block(CONFIG)) == 68
